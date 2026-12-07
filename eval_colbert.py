#!/usr/bin/env python3
"""多向量晚期交互（MaxSim）对照：bge-m3 的 token 级向量做 ColBERT 式打分，
与单向量稠密打分在同一批候选（稠密 top 50）上重排，比较块级指标。
token 向量取模型最后一层隐状态并逐 token 归一化；得分 = 对每个查询 token
取其与文档 token 的最大余弦，再求和。

用法：python eval_colbert.py --out runs/colbert-maxsim.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eval_chunking2 import chunk_section_title, load_docs, norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--topn", type=int, default=50)
    ap.add_argument("--out", default="runs/colbert-maxsim.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    chunks, chunk_doc, embed_texts = [], [], []
    for did, text in docs.items():
        for c, s, e, emb in chunk_section_title(text):
            chunks.append(c)
            chunk_doc.append(did)
            embed_texts.append(emb)
    golds = []
    for e in evals:
        ans = norm(e["answer"])
        golds.append({i for i, (c, d) in enumerate(zip(chunks, chunk_doc))
                      if d in e["gold"] and ans in norm(c)})

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval()

    def token_vecs(texts, batch=16):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                part = texts[i:i + batch]
                enc = tok(part, padding=True, truncation=True, max_length=512,
                          return_tensors="pt")
                h = model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).bool()
                for j in range(len(part)):
                    v = h[j][mask[j].squeeze(-1)]
                    v = v / v.norm(dim=-1, keepdim=True)
                    out.append(v.numpy())
        return out

    def pooled(texts):
        vs = token_vecs(texts)
        return np.array([v[0] for v in vs])  # bge-m3 用 CLS 池化

    q_tok = token_vecs([e["q"] for e in evals])
    c_tok = token_vecs(embed_texts)
    q_pool = np.array([v[0] for v in q_tok])
    c_pool = np.array([v[0] for v in c_tok])
    # 归一化池化向量（CLS 输出再归一化，与 sentence-transformers 口径一致）
    q_pool = q_pool / np.linalg.norm(q_pool, axis=1, keepdims=True)
    c_pool = c_pool / np.linalg.norm(c_pool, axis=1, keepdims=True)

    def metr(flags, total):
        out = {f"R@{k}": sum(flags[:k]) / total for k in (1, 5, 10)}
        out["MRR"] = next((1.0 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
        return out

    rows = {"dense": [], "maxsim": []}
    for qi, e in enumerate(evals):
        if not golds[qi]:
            continue
        order = np.argsort(-(c_pool @ q_pool[qi]))
        top = [int(i) for i in order[:args.topn]]
        rows["dense"].append({"type": e["type"],
                              "m": metr([1 if i in golds[qi] else 0 for i in top], len(golds[qi]))})
        scored = []
        for i in top:
            sim = q_tok[qi] @ c_tok[i].T
            scored.append((float(sim.max(axis=1).sum()), i))
        re_order = [i for _, i in sorted(scored, key=lambda x: -x[0])]
        rows["maxsim"].append({"type": e["type"],
                               "m": metr([1 if i in golds[qi] else 0 for i in re_order], len(golds[qi]))})

    results = {}
    for stage in ("dense", "maxsim"):
        agg = {}
        for scope in ("all", "fact", "fault", "version"):
            rr = [r["m"] for r in rows[stage] if scope == "all" or r["type"] == scope]
            agg[scope] = {k: round(float(np.mean([x[k] for x in rr])), 4)
                          for k in ("R@1", "R@5", "R@10", "MRR")}
        results[stage] = agg
        print(f"[{stage}] chunkR@5={agg['all']['R@5']} chunkR@1={agg['all']['R@1']}", flush=True)
    results["note"] = {"topn": args.topn, "chunks": len(chunks),
                       "tokens_per_chunk_mean": round(float(np.mean([len(v) for v in c_tok])), 1)}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

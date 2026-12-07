#!/usr/bin/env python3
"""切分与重排的交互：按节切分与按节加标题前置两种块，同一稠密召回（top 20）
与同一重排模型（bge-reranker-v2-m3），比较重排前后的块级指标。
回答的问题：归属信息缺失造成的召回损失，重排能补回多少。

用法：python eval_rerank_interaction.py --out runs/rerank-interaction.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from eval_chunking2 import chunk_section, chunk_section_title, load_docs, metrics, norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--embed", default="BAAI/bge-m3")
    ap.add_argument("--rerank", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--topn", type=int, default=20)
    ap.add_argument("--out", default="runs/rerank-interaction.json")
    args = ap.parse_args()

    from sentence_transformers import CrossEncoder, SentenceTransformer

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    embed = SentenceTransformer(args.embed)
    reranker = CrossEncoder(args.rerank)
    q_emb = embed.encode([e["q"] for e in evals], normalize_embeddings=True, show_progress_bar=False)

    results = {}
    for name in ("section", "section_title"):
        chunks, chunk_doc, embed_texts = [], [], []
        for did, text in docs.items():
            if name == "section":
                for c, s, e in chunk_section(text):
                    chunks.append(c)
                    chunk_doc.append(did)
                    embed_texts.append(c)
            else:
                for c, s, e, emb in chunk_section_title(text):
                    chunks.append(c)
                    chunk_doc.append(did)
                    embed_texts.append(emb)
        golds = []
        for e in evals:
            ans = norm(e["answer"])
            golds.append({i for i, (c, d) in enumerate(zip(chunks, chunk_doc))
                          if d in e["gold"] and ans in norm(c)})
        c_emb = embed.encode(embed_texts, normalize_embeddings=True, batch_size=32,
                             show_progress_bar=False)
        rows = {"dense": [], "reranked": []}
        for qi, e in enumerate(evals):
            order = np.argsort(-(c_emb @ q_emb[qi]))
            top = [int(i) for i in order[:args.topn]]
            flags = [1 if i in golds[qi] else 0 for i in top]
            m = metrics(flags + [0] * 0) if any(flags) else None
            # 块级指标在 topN 截断下计算：金标不在 topN 内记为未召回
            total_gold = len(golds[qi])
            if total_gold == 0:
                continue
            def metr(fl):
                out = {f"R@{k}": sum(fl[:k]) / total_gold for k in (1, 5, 10)}
                out["MRR"] = next((1.0 / (i + 1) for i, f in enumerate(fl) if f), 0.0)
                return out
            rows["dense"].append({"type": e["type"], "m": metr(flags)})
            pairs = [(e["q"], chunks[i]) for i in top]
            scores = reranker.predict(pairs, show_progress_bar=False)
            re_order = [top[j] for j in np.argsort(-np.asarray(scores))]
            rflags = [1 if i in golds[qi] else 0 for i in re_order]
            rows["reranked"].append({"type": e["type"], "m": metr(rflags)})
        entry = {}
        for stage in ("dense", "reranked"):
            agg = {}
            for scope in ("all", "fact", "fault", "version"):
                rr = [r["m"] for r in rows[stage] if scope == "all" or r["type"] == scope]
                agg[scope] = {k: round(float(np.mean([x[k] for x in rr])), 4)
                              for k in ("R@1", "R@5", "R@10", "MRR")}
            entry[stage] = agg
        results[name] = entry
        print(f"[{name}] dense chunkR@5={entry['dense']['all']['R@5']} "
              f"reranked chunkR@5={entry['reranked']['all']['R@5']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

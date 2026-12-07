#!/usr/bin/env python3
"""嵌入模型对照：同一切分（fixed400_o80）下三模型文档级与块级指标、
单条与批量延迟、进程内存；bge-large-zh-v1.5 指令前缀消融；长文本截断实验。

截断实验构造：取 20 条 fact/version 问题，把其金标文档的答案段落分别放在
长文本的开头与末尾，长文本由同型号其他文档拼接至约 6000 字符；检索集合为
这 20 条长文本，比较答案段落位于开头与末尾时金标长文本的排名。
bge-large-zh-v1.5 的最大序列长度为 512 token，bge-m3 为 8192 token。

用法：OMP_NUM_THREADS=6 python eval_models.py --out runs/models-compare.json
"""
import argparse
import json
import re
import resource
import time
from pathlib import Path

import numpy as np

PREFIX = "为这个句子生成表示以用于检索相关文章："


def norm(s):
    return re.sub(r"\s+", "", s)


def chunk_fixed(text, size=400, overlap=80):
    out, i = [], 0
    step = max(1, size - overlap)
    while i < len(text):
        out.append(text[i:i + size])
        if i + size >= len(text):
            break
        i += step
    return out


def metrics_from_flags(flags):
    total = sum(flags)
    if total == 0:
        return None
    out = {f"R@{k}": sum(flags[:k]) / total for k in (1, 5, 10)}
    out["MRR"] = next((1.0 / (i + 1) for i, f in enumerate(flags) if f), 0.0)
    return out


def agg(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("R@1", "R@5", "R@10", "MRR")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/models-compare.json")
    ap.add_argument("--models", default="BAAI/bge-m3,BAAI/bge-large-zh-v1.5,BAAI/bge-small-zh-v1.5")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted(Path(args.corpus).rglob("*.md"))}
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    # 同一切分：按节切分加标题前置（第 3 章定版策略），嵌入文本带标题、存储文本为原块
    from eval_chunking2 import chunk_section_title
    chunks, chunk_doc, embed_texts = [], [], []
    for did, text in docs.items():
        for c, s, e_, emb in chunk_section_title(text):
            chunks.append(c)
            chunk_doc.append(did)
            embed_texts.append(emb)
    gold_sets = []
    for e in evals:
        ans = norm(e["answer"])
        gold_sets.append({i for i, (c, d) in enumerate(zip(chunks, chunk_doc))
                          if d in e["gold"] and ans in norm(c)})

    # 截断实验材料：20 条问题，金标节文本与同型号填充文本
    trunc_items = []
    for e in [x for x in evals if x["type"] in ("fact", "version")][:20]:
        did = e["gold"][0]
        text = docs[did]
        m = re.search(r"HY-[A-Z]\d+", text)
        model_no = m.group(0)
        sec = max(re.split(r"\n(?=## )", text), key=lambda s: norm(e["answer"]) in norm(s)
                  if norm(e["answer"]) in norm(s) else -1)
        if norm(e["answer"]) not in norm(sec):
            sec = text
        filler = ""
        for did2, t2 in docs.items():
            if did2 != did and model_no in t2:
                filler += t2 + "\n\n"
            if len(filler) > 6500:
                break
        trunc_items.append({"qid": e["qid"], "q": e["q"],
                            "head": (sec + "\n\n" + filler)[:6000],
                            "tail": (filler + "\n\n" + sec)[:6000] if len(filler + sec) <= 6000
                                    else (filler[:6000 - len(sec)] + "\n\n" + sec)})

    results = {}
    for model_name in args.models.split(","):
        model = SentenceTransformer(model_name)
        dim = model.get_sentence_embedding_dimension()
        max_seq = model.max_seq_length
        # 批量与单条延迟
        t0 = time.perf_counter()
        c_emb = model.encode(embed_texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        batch_time = time.perf_counter() - t0
        qs = [e["q"] for e in evals]
        t0 = time.perf_counter()
        for q in qs[:30]:
            model.encode([q], normalize_embeddings=True, show_progress_bar=False)
        single_lat = (time.perf_counter() - t0) / 30
        t0 = time.perf_counter()
        q_emb = model.encode(qs, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        q_batch_time = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

        def evaluate(qe, prefix_note=""):
            per_q = []
            for qi, e in enumerate(evals):
                order = np.argsort(-(c_emb @ qe[qi]))
                cf = [1 if int(i) in gold_sets[qi] else 0 for i in order]
                best = {}
                for i in order:
                    d = chunk_doc[int(i)]
                    if d not in best:
                        best[d] = len(best)
                df = [1 if d in e["gold"] else 0 for d in sorted(best, key=lambda d: best[d])]
                cm, dm = metrics_from_flags(cf), metrics_from_flags(df)
                if cm and dm:
                    per_q.append({"type": e["type"], "chunk": cm, "doc": dm})
            out = {}
            for level in ("chunk", "doc"):
                out[level] = {"all": agg([q[level] for q in per_q])}
                for scope in ("fact", "fault", "version"):
                    rows = [q[level] for q in per_q if q["type"] == scope]
                    out[level][scope] = agg(rows)
            return out

        entry = {"dim": dim, "max_seq_length": max_seq,
                 "corpus_encode_s": round(batch_time, 2), "chunks": len(chunks),
                 "chunk_encode_ms_each": round(batch_time / len(chunks) * 1000, 2),
                 "query_single_ms": round(single_lat * 1000, 1),
                 "query_batch32_total_s": round(q_batch_time, 2),
                 "rss_mb": round(rss_mb, 0),
                 "metrics": evaluate(q_emb)}
        # 前缀消融（仅 bge-large-zh-v1.5 的官方查询指令）
        if "large-zh" in model_name:
            q_pref = model.encode([PREFIX + q for q in qs], normalize_embeddings=True,
                                  batch_size=32, show_progress_bar=False)
            entry["metrics_prefix_query"] = evaluate(q_pref)
        # 截断实验
        head_emb = model.encode([t["head"] for t in trunc_items], normalize_embeddings=True,
                                batch_size=8, show_progress_bar=False)
        tail_emb = model.encode([t["tail"] for t in trunc_items], normalize_embeddings=True,
                                batch_size=8, show_progress_bar=False)
        tq = model.encode([t["q"] for t in trunc_items], normalize_embeddings=True,
                          show_progress_bar=False)
        trunc = {}
        for label, emb in (("fact_at_head", head_emb), ("fact_at_tail", tail_emb)):
            ranks = []
            for i in range(len(trunc_items)):
                order = np.argsort(-(emb @ tq[i]))
                ranks.append(int(np.where(order == i)[0][0]) + 1)
            trunc[label] = {"R@1": round(float(np.mean([r == 1 for r in ranks])), 4),
                            "R@5": round(float(np.mean([r <= 5 for r in ranks])), 4),
                            "mean_rank": round(float(np.mean(ranks)), 2)}
        entry["truncation"] = trunc
        results[model_name] = entry
        print(f"[{model_name}] dim={dim} max_seq={max_seq} docR@5={entry['metrics']['doc']['all']['R@5']} "
              f"chunkR@5={entry['metrics']['chunk']['all']['R@5']} trunc={trunc}", flush=True)
        del model

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

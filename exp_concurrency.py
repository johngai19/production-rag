#!/usr/bin/env python3
"""第 15 章并发实验：单进程服务形态下并发查询的延迟变化。

环境：本地工作站 CPU，OMP_NUM_THREADS=6，bge-m3 与 bge-reranker-v2-m3。
8 条查询分别以并发 1、2、4 提交，每条走嵌入、稠密检索、重排 20 候选，
记录每条端到端耗时与各并发档的中位数、P95 与总吞吐。
结果写入 runs/concurrency-ch15.json。
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np

BASE = Path(__file__).parent
OUT = BASE / "runs"


def load_docs():
    docs = {}
    for p in sorted((BASE / "corpus").rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    return docs


def chunk_section(text):
    return [p for p in re.split(r"\n(?=## )", text) if p.strip()]


def rank_docs(scores, chunk_doc):
    best = {}
    for s, d in zip(scores, chunk_doc):
        if d not in best or s > best[d]:
            best[d] = float(s)
    return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]


def stats(v):
    a = np.array(v) * 1000
    return {"median_ms": round(float(np.median(a)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2)}


def main():
    import torch
    torch.set_num_threads(6)
    from sentence_transformers import CrossEncoder, SentenceTransformer
    docs = load_docs()
    evals = [json.loads(x) for x in (BASE / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks, chunk_doc = [], []
    for did, text in docs.items():
        for c in chunk_section(text):
            chunks.append(c)
            chunk_doc.append(did)
    model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    c_emb = model.encode(chunks, batch_size=64, normalize_embeddings=True,
                         show_progress_bar=False).astype(np.float32)
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")
    qs = evals[:8]

    def one_query(e):
        t0 = time.perf_counter()
        qe1 = model.encode([e["q"]], normalize_embeddings=True, show_progress_bar=False)
        ranked = rank_docs(c_emb @ qe1[0], chunk_doc)
        top_chunks, seen = [], set()
        for d in ranked[:20]:
            for c, cd in zip(chunks, chunk_doc):
                if cd == d and c not in seen:
                    top_chunks.append(c)
                    seen.add(c)
                    break
        reranker.predict([(e["q"], c) for c in top_chunks], show_progress_bar=False)
        return time.perf_counter() - t0

    result = {"env": {"threads": 6, "model": "BAAI/bge-m3", "chunks": len(chunks),
                      "queries_per_level": len(qs)}, "levels": {}}
    for conc in (1, 2, 4):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            lat = list(ex.map(one_query, qs))
        wall = time.perf_counter() - t0
        result["levels"][str(conc)] = {"per_query": stats(lat),
                                       "wall_seconds": round(wall, 2),
                                       "throughput_qps": round(len(qs) / wall, 3)}
        print("conc done", conc, result["levels"][str(conc)], flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "concurrency-ch15.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

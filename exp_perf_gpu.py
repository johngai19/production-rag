#!/usr/bin/env python3
"""第 15 章 GPU 对照实验：与 exp_perf.py 相同的延迟拆解方法，在 GPU 上重测。

环境：ai-server RTX 3060 12 GB，bge-m3 与 bge-reranker-v2-m3，section 切分，
评估集前 12 条查询逐段计时；另测 GPU 批量嵌入吞吐三档。
结果写入 runs/perf-ch15-gpu.json。
"""
import json
import re
import time
from pathlib import Path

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
    from sentence_transformers import CrossEncoder, SentenceTransformer
    assert torch.cuda.is_available()
    docs = load_docs()
    evals = [json.loads(x) for x in (BASE / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks, chunk_doc = [], []
    for did, text in docs.items():
        for c in chunk_section(text):
            chunks.append(c)
            chunk_doc.append(did)
    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    result = {"env": {"device": torch.cuda.get_device_name(0), "model": "BAAI/bge-m3",
                      "chunks": len(chunks), "queries": 12}}

    thr = {}
    for bs, n in ((32, 256), (128, 256), (256, 256)):
        sample = chunks[:n]
        model.encode(sample[:bs], normalize_embeddings=True, show_progress_bar=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.encode(sample, batch_size=bs, normalize_embeddings=True, show_progress_bar=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        thr[str(bs)] = {"n_chunks": n, "seconds": round(dt, 3),
                        "chunks_per_sec": round(n / dt, 2)}
        print("bs done", bs, thr[str(bs)], flush=True)
    result["batch_throughput_gpu"] = thr

    c_emb = model.encode(chunks, batch_size=64, normalize_embeddings=True,
                         show_progress_bar=False).astype(np.float32)

    from rank_bm25 import BM25Okapi

    def tokenize(s):
        return re.findall(r"[a-zA-Z0-9]+|[一-鿿]", s.lower())

    bm25 = BM25Okapi([tokenize(c) for c in chunks])
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cuda")
    # 预热重排
    reranker.predict([("预热问题", chunks[0])], show_progress_bar=False)
    torch.cuda.synchronize()
    qs = evals[:12]
    seg = {"embed": [], "dense_search": [], "bm25": [], "rerank20": []}
    for e in qs:
        t0 = time.perf_counter()
        qe1 = model.encode([e["q"]], normalize_embeddings=True, show_progress_bar=False)
        torch.cuda.synchronize()
        seg["embed"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        ranked = rank_docs(c_emb @ qe1[0], chunk_doc)
        seg["dense_search"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        bm25.get_scores(tokenize(e["q"]))
        seg["bm25"].append(time.perf_counter() - t0)
        top_chunks, seen = [], set()
        for d in ranked[:20]:
            for c, cd in zip(chunks, chunk_doc):
                if cd == d and c not in seen:
                    top_chunks.append(c)
                    seen.add(c)
                    break
        t0 = time.perf_counter()
        reranker.predict([(e["q"], c) for c in top_chunks], show_progress_bar=False)
        torch.cuda.synchronize()
        seg["rerank20"].append(time.perf_counter() - t0)
    result["latency_segments_12q"] = {k: stats(v) for k, v in seg.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / "perf-ch15-gpu.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""第 15 章量化全谱对照：fp32、fp16、int8、二值、乘积量化五档的召回与体量。

与 exp_perf.py 相同的语料、切分与指标口径（120 条评估问题，文档级名次）。
嵌入在 GPU 上计算，量化与检索在 CPU 上完成；延迟项测单查询检索耗时
（1056 块全量打分，中位数）。结果写入 runs/quant-spectrum-ch15.json。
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


def metrics(ranked, gold):
    gs = set(gold)
    out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = len(gs & set(ranked[:kk])) / len(gs)
    out["MRR"] = next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gs), 0.0)
    return out


def agg(per_q):
    return {k: round(float(np.mean([r[k] for r in per_q])), 4) for k in ("R@1", "R@5", "R@10", "MRR")}


def quant_int8(x):
    lo, hi = x.min(axis=0), x.max(axis=0)
    scale = (hi - lo) / 255.0
    scale[scale == 0] = 1.0
    q = np.round((x - lo) / scale).astype(np.uint8)
    return q.astype(np.float32) * scale + lo


def pq_train(x, m=64, ks=256, iters=25, seed=20261207):
    """乘积量化：m 个子段，每段 ks 个码字，numpy 实现 k-means。"""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    sub = d // m
    codebooks = []
    codes = np.empty((n, m), dtype=np.uint8)
    for j in range(m):
        seg = x[:, j * sub:(j + 1) * sub]
        cent = seg[rng.choice(n, ks, replace=False)].copy()
        for _ in range(iters):
            dist = ((seg[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
            lab = dist.argmin(1)
            for k in range(ks):
                if (lab == k).any():
                    cent[k] = seg[lab == k].mean(0)
        codes[:, j] = lab
        codebooks.append(cent)
    return codes, codebooks, sub


def pq_reconstruct(codes, codebooks, sub):
    parts = [codebooks[j][codes[:, j]] for j in range(len(codebooks))]
    return np.concatenate(parts, axis=1).astype(np.float32)


def main():
    from sentence_transformers import SentenceTransformer
    docs = load_docs()
    evals = [json.loads(x) for x in (BASE / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks, chunk_doc = [], []
    for did, text in docs.items():
        for c in chunk_section(text):
            chunks.append(c)
            chunk_doc.append(did)
    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    c_emb = model.encode(chunks, batch_size=64, normalize_embeddings=True,
                         show_progress_bar=False).astype(np.float32)
    q_emb = model.encode([e["q"] for e in evals], batch_size=64, normalize_embeddings=True,
                         show_progress_bar=False).astype(np.float32)
    n, d = c_emb.shape

    variants = {
        "fp32": (c_emb, q_emb, int(c_emb.nbytes)),
        "fp16": (c_emb.astype(np.float16).astype(np.float32),
                 q_emb.astype(np.float16).astype(np.float32), int(c_emb.astype(np.float16).nbytes)),
        "int8": (quant_int8(c_emb), quant_int8(q_emb), int(n * d)),
        "binary": ((c_emb > 0).astype(np.float32) * 2 - 1,
                   (q_emb > 0).astype(np.float32) * 2 - 1, int(n * d // 8)),
    }
    codes, codebooks, sub = pq_train(c_emb)
    pq_emb = pq_reconstruct(codes, codebooks, sub)
    variants["pq64"] = (pq_emb, q_emb, int(n * 64))

    result = {"env": {"model": "BAAI/bge-m3", "chunks": n, "dim": int(d), "queries": len(evals)},
              "variants": {}}
    for name, (ce, qe, nbytes) in variants.items():
        ce_n = ce / np.linalg.norm(ce, axis=1, keepdims=True)
        qe_n = qe / np.linalg.norm(qe, axis=1, keepdims=True)
        per_q = [metrics(rank_docs(ce_n @ qe_n[i], chunk_doc), e["gold"]) for i, e in enumerate(evals)]
        ts = []
        for i in range(len(evals)):
            t0 = time.perf_counter()
            rank_docs(ce_n @ qe_n[i], chunk_doc)
            ts.append(time.perf_counter() - t0)
        result["variants"][name] = {**agg(per_q), "index_bytes": nbytes,
                                    "search_median_ms": round(float(np.median(ts)) * 1000, 2)}
        print(name, result["variants"][name], flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "quant-spectrum-ch15.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

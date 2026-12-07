#!/usr/bin/env python3
"""HNSW 参数扫描（hnswlib，Chroma 使用的同款索引库）。

与 bench_hnsw_sweep.py 相同的向量口径（TF-IDF + SVD 512 维），
按 (M, ef_construction) 建索引，ef 在查询期逐档测量，
共 4 个索引 × 5 档 ef。召回口径为与精确检索的 Recall@10 重合。
"""
import json, time
from pathlib import Path
import numpy as np
import hnswlib
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

rows = [json.loads(x) for x in Path("corpus-10k.jsonl").read_text(encoding="utf-8").splitlines()]
evals = [json.loads(x) for x in Path("eval.jsonl").read_text(encoding="utf-8").splitlines()]
vec = TfidfVectorizer(token_pattern=r"[a-zA-Z0-9]+|[一-鿿]", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X = vec.fit_transform([r["text"] for r in rows])
svd = TruncatedSVD(n_components=512, random_state=20261206)
emb = svd.fit_transform(X).astype(np.float32)
qemb = svd.transform(vec.transform([e["q"] for e in evals[:60]])).astype(np.float32)
for a in (emb, qemb):
    a /= (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
sims = emb @ qemb.T
exact = [set(np.argsort(-sims[:, i], kind="stable")[:10].tolist()) for i in range(60)]
out = []
for (m_par, efc) in [(8, 64), (16, 100), (32, 200), (64, 200)]:
    idx = hnswlib.Index(space="cosine", dim=512)
    t0 = time.perf_counter()
    idx.init_index(max_elements=len(rows), ef_construction=efc, M=m_par, random_seed=20261206)
    idx.add_items(emb, np.arange(len(rows)), num_threads=4)
    build = time.perf_counter() - t0
    for ef in (16, 32, 64, 128, 256):
        idx.set_ef(ef)
        times, rec = [], []
        for qi in range(60):
            t0 = time.perf_counter(); labels, _ = idx.knn_query(qemb[qi], k=10); times.append((time.perf_counter() - t0) * 1000)
            rec.append(len(set(labels[0].tolist()) & exact[qi]) / 10)
        row = {"M": m_par, "ef_construction": efc, "ef": ef, "build_s": round(build, 2),
               "recall_vs_exact": round(float(np.mean(rec)), 4),
               "p50_ms": round(float(np.percentile(times, 50)), 3),
               "p95_ms": round(float(np.percentile(times, 95)), 3)}
        out.append(row); print(row, flush=True)
Path("runs/hnswlib-sweep.json").write_text(json.dumps({"n_docs": len(rows), "dim": 512, "vector_source": "tfidf-svd-512", "engine": "hnswlib", "sweep": out}, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote runs/hnswlib-sweep.json")

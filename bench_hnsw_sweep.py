#!/usr/bin/env python3
"""第 5 章 HNSW 参数扫描（Qdrant 本地模式）。

ef 是查询期参数，同一索引上可变，不需要为每个 ef 重建索引；
本脚本只按 (M, ef_construct) 建 4 个索引，每个索引上测 5 个 ef，
共 20 个测量点。向量与 bench_vector_dbs.py 的 --tfidf 口径一致
（TF-IDF + SVD 512 维，同一随机种子），召回口径为与精确检索的
Recall@10 重合，延迟为 60 条评估查询的 p50/p95。

用法：python bench_hnsw_sweep.py --data corpus-10k.jsonl --eval eval.jsonl \
        --out runs/hnsw-sweep-qdrant.json
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

TOPK = 10
N_Q = 60


def lat(xs):
    return {"p50_ms": round(float(np.percentile(xs, 50)), 2),
            "p95_ms": round(float(np.percentile(xs, 95)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="corpus-10k.jsonl")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/hnsw-sweep-qdrant.json")
    ap.add_argument("--workdir", default="benchdb-hnsw")
    args = ap.parse_args()

    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines()]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    ids = [r["id"] for r in rows]

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(token_pattern=r"[a-zA-Z0-9]+|[一-鿿]",
                          ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform([r["text"] for r in rows])
    svd = TruncatedSVD(n_components=512, random_state=20261206)
    emb = svd.fit_transform(X).astype(np.float32)
    qemb = svd.transform(vec.transform([e["q"] for e in evals])).astype(np.float32)
    for arr in (emb, qemb):
        arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
    print(f"vectors {emb.shape}", flush=True)

    sims = emb @ qemb[:N_Q].T
    exact = []
    for qi in range(N_Q):
        exact.append([int(i) for i in np.argsort(-sims[:, qi], kind="stable")[:TOPK]])

    from qdrant_client import QdrantClient, models
    workdir = Path(args.workdir)
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    qc = QdrantClient(path=str(workdir / "qdrant"))
    out_rows = []
    B = 2000
    for (m_par, efc) in [(8, 64), (16, 100), (32, 200), (64, 200)]:
        name = f"h{m_par}_{efc}"
        t0 = time.perf_counter()
        qc.create_collection(name, vectors_config=models.VectorParams(
            size=emb.shape[1], distance=models.Distance.COSINE,
            hnsw_config=models.HnswConfigDiff(m=m_par, ef_construct=efc)))
        for i in range(0, len(rows), B):
            qc.upsert(name, points=[models.PointStruct(
                id=j, vector=emb[j].tolist()) for j in range(i, min(i + B, len(rows)))])
        build_s = time.perf_counter() - t0
        for ef in (16, 32, 64, 128, 256):
            times, rec = [], []
            for qi in range(N_Q):
                t0 = time.perf_counter()
                r = qc.query_points(name, query=qemb[qi].tolist(), limit=TOPK,
                                    search_params=models.SearchParams(hnsw_ef=ef),
                                    with_payload=False)
                times.append((time.perf_counter() - t0) * 1000)
                got = [p.id for p in r.points]
                rec.append(len(set(got) & set(exact[qi])) / TOPK)
            row = {"M": m_par, "ef_construct": efc, "ef": ef,
                   "build_s": round(build_s, 2),
                   "recall_vs_exact": round(float(np.mean(rec)), 4), **lat(times)}
            out_rows.append(row)
            print(row, flush=True)
        qc.delete_collection(name)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"n_docs": len(rows), "dim": int(emb.shape[1]),
         "vector_source": "tfidf-svd-512", "sweep": out_rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

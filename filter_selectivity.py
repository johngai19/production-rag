#!/usr/bin/env python3
"""第 5 章 E06 后半：过滤选择率退化曲线（10,080 篇，TF-IDF+SVD 512 维）。

三个选择率档位由元数据组合构造：约 52%（version 属于 {V2.1, V3.0}）、
约 12%（kind 为手册且 version 为 V3.0）、约 1.3%（product 等于出现最
多的型号）。每档比较四种执行方式，指标为相对子集内精确检索的
Recall@10 与查询 p50/p95：

- pgvector 过滤 HNSW（ef_search=64，条件写在 WHERE 里）
- LanceDB prefilter（先按列条件取子集再检索）
- hnswlib 后置过滤（无过滤取回深度 D=100/1000 两档再在应用层过滤，
  返回不足 10 条时按实际条数计召回）
- 子集内精确计算（numpy 全量打分限于子集，召回恒为 1，用作成本参照）

pgvector 连接走环境变量 PGRAG_DSN（表 kb_chunks 由 bench_pgvector.py
建好后复用；本脚本只读）。LanceDB 与 hnswlib 在本脚本内建索引。
用法：python filter_selectivity.py --data corpus-10k.jsonl \
        --eval eval.jsonl --out runs/filter-selectivity.json
"""
import argparse
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q))


def lat_stats(xs):
    return {"p50_ms": round(pct(xs, 50), 2), "p95_ms": round(pct(xs, 95), 2),
            "mean_ms": round(float(np.mean(xs)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="corpus-10k.jsonl")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/filter-selectivity.json")
    ap.add_argument("--workdir", default="benchdb-sel")
    args = ap.parse_args()

    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines()]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()][:60]
    ids = [r["id"] for r in rows]
    metas = [r["meta"] for r in rows]
    id2idx = {d: i for i, d in enumerate(ids)}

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
    sims = emb @ qemb.T

    top_product = Counter(m["product"] for m in metas).most_common(1)[0][0]
    subsets = {
        "sel_52pct": ("version IN ('V2.1','V3.0')",
                      lambda m: m["version"] in ("V2.1", "V3.0"),
                      "version IN ('V2.1', 'V3.0')"),
        "sel_12pct": ("kind = '手册' AND version = 'V3.0'",
                      lambda m: m["kind"] == "手册" and m["version"] == "V3.0",
                      "kind = '手册' AND version = 'V3.0'"),
        "sel_1pct": (f"product = '{top_product}'",
                     lambda m: m["product"] == top_product,
                     f"product = '{top_product}'"),
    }

    # hnswlib 全库索引（后置过滤用）
    import hnswlib
    hidx = hnswlib.Index(space="cosine", dim=512)
    hidx.init_index(max_elements=len(rows), ef_construction=100, M=16)
    hidx.add_items(emb, np.arange(len(rows)))
    hidx.set_ef(256)

    # LanceDB
    import lancedb
    wd = Path(args.workdir)
    if wd.exists():
        shutil.rmtree(wd)
    db = lancedb.connect(str(wd))
    tbl = db.create_table("rag", data=[
        {"id": r["id"], "vector": emb[i], "product": m["product"],
         "version": m["version"], "kind": m["kind"], "region": m["region"],
         "year": m["year"]} for i, (r, m) in enumerate(zip(rows, metas))])
    tbl.create_index(metric="cosine", num_partitions=64, num_sub_vectors=64)

    # pgvector
    import psycopg2
    from pgvector.psycopg2 import register_vector
    dsn = os.environ.get("PGRAG_DSN", "host=127.0.0.1 port=55433 user=postgres dbname=rag")
    conn = psycopg2.connect(dsn)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()
    cur.execute("SET hnsw.ef_search = 64")

    result = {"n_docs": len(rows), "dim": 512, "n_queries": len(evals), "subsets": {}}
    for name, (sql_where, fn, lance_where) in subsets.items():
        sub_idx = [i for i, m in enumerate(metas) if fn(m)]
        sub_set = set(sub_idx)
        exact = []
        for qi in range(len(evals)):
            order = np.argsort(-sims[sub_idx, qi], kind="stable")[:10]
            exact.append([ids[sub_idx[i]] for i in order])

        def recall(got_list):
            return round(float(np.mean(
                [len(set(g) & set(e)) / 10.0 for g, e in zip(got_list, exact)])), 4)

        entry = {"subset_docs": len(sub_idx),
                 "selectivity": round(len(sub_idx) / len(rows), 4)}

        # 子集内精确计算
        times, got = [], []
        for qi in range(len(evals)):
            t0 = time.perf_counter()
            order = np.argsort(-sims[sub_idx, qi], kind="stable")[:10]
            times.append((time.perf_counter() - t0) * 1000)
            got.append([ids[sub_idx[i]] for i in order])
        entry["exact_in_subset"] = {"latency": lat_stats(times), "recall": recall(got)}

        # pgvector 过滤 HNSW
        times, got = [], []
        for qi in range(len(evals)):
            t0 = time.perf_counter()
            cur.execute(f"""SELECT id FROM kb_chunks WHERE {sql_where}
                            ORDER BY embedding <=> %s LIMIT 10""", (qemb[qi],))
            got.append([r[0] for r in cur.fetchall()])
            times.append((time.perf_counter() - t0) * 1000)
        entry["pgvector_filtered_hnsw"] = {"latency": lat_stats(times), "recall": recall(got)}

        # LanceDB prefilter
        times, got = [], []
        for qi in range(len(evals)):
            t0 = time.perf_counter()
            res = tbl.search(qemb[qi]).where(lance_where, prefilter=True).limit(10).to_list()
            times.append((time.perf_counter() - t0) * 1000)
            got.append([r["id"] for r in res])
        entry["lancedb_prefilter"] = {"latency": lat_stats(times), "recall": recall(got)}

        # hnswlib 后置过滤，两档取回深度
        for depth in (100, 1000):
            times, got = [], []
            for qi in range(len(evals)):
                t0 = time.perf_counter()
                labels, _ = hidx.knn_query(qemb[qi], k=depth)
                kept = [ids[i] for i in labels[0] if i in sub_set][:10]
                times.append((time.perf_counter() - t0) * 1000)
                got.append(kept)
            entry[f"postfilter_depth_{depth}"] = {
                "latency": lat_stats(times), "recall": recall(got),
                "mean_returned": round(float(np.mean([len(g) for g in got])), 2)}

        result["subsets"][name] = entry
        print(name, json.dumps(entry, ensure_ascii=False), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

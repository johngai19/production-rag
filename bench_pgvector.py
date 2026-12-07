#!/usr/bin/env python3
"""第 5 章 pgvector 一路实测：与 vector-dbs-10k 相同口径。

语料 corpus-10k.jsonl（10,080 篇）、TF-IDF+SVD 512 维向量（与三家对照
同一向量来源）、评估集前 60 条查询。测量项：批量写入耗时、HNSW 建
索引耗时、无过滤与带过滤（product 子集 1.3%）查询的 p50/p95 与相对
精确检索的召回、ef_search 四档扫描、四类过滤条件的计数对照、写入
更新语义（重复主键、ON CONFLICT 覆盖、删除）、REINDEX 耗时、以及
pg_dump 备份与恢复后的计数与召回复核。

连接参数走环境变量 PGRAG_DSN，默认
host=127.0.0.1 port=55433 user=postgres dbname=rag。
用法：python bench_pgvector.py --data corpus-10k.jsonl --eval eval.jsonl \
        --out runs/pgvector-10k.json
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q))


def lat_stats(times_ms):
    return {"p50_ms": round(pct(times_ms, 50), 2), "p95_ms": round(pct(times_ms, 95), 2),
            "mean_ms": round(float(np.mean(times_ms)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="corpus-10k.jsonl")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/pgvector-10k.json")
    ap.add_argument("--pg-bin", default=os.environ.get("PG_BIN", ""))
    args = ap.parse_args()

    import psycopg2
    from psycopg2.extras import execute_values
    from pgvector.psycopg2 import register_vector

    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines()]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()][:60]
    ids = [r["id"] for r in rows]
    metas = [r["meta"] for r in rows]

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

    # 精确检索参照（numpy 全量）
    sims = emb @ qemb.T
    exact_top10 = []
    for qi in range(len(evals)):
        order = np.argsort(-sims[:, qi], kind="stable")[:10]
        exact_top10.append([ids[i] for i in order])
    filter_product = metas[[i for i, m in enumerate(metas)
                            if m["product"] == sorted({m["product"] for m in metas})[1]][0]]["product"] \
        if False else None
    # 过滤子集取出现次数最多的型号之一（与三家对照同口径：128 篇、1.3%）
    from collections import Counter
    filter_product = Counter(m["product"] for m in metas).most_common(1)[0][0]
    subset_idx = [i for i, m in enumerate(metas) if m["product"] == filter_product]
    subset_exact = []
    for qi in range(len(evals)):
        sub_sims = sims[subset_idx, qi]
        order = np.argsort(-sub_sims, kind="stable")[:10]
        subset_exact.append([ids[subset_idx[i]] for i in order])

    dsn = os.environ.get("PGRAG_DSN", "host=127.0.0.1 port=55433 user=postgres dbname=rag")
    conn = psycopg2.connect(dsn)
    conn.autocommit = True
    register_vector(conn)
    cur = conn.cursor()
    cur.execute("SELECT version()")
    pg_version = cur.fetchone()[0]
    cur.execute("DROP TABLE IF EXISTS kb_chunks")
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    cur.execute("""CREATE TABLE kb_chunks (
        id text PRIMARY KEY, product text, version text, kind text,
        region text, year int, content text, embedding vector(512))""")
    cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
    ext_version = cur.fetchone()[0]

    t0 = time.time()
    data = [(r["id"], m["product"], m["version"], m["kind"], m["region"], m["year"],
             r["text"], emb[i]) for i, (r, m) in enumerate(zip(rows, metas))]
    execute_values(cur, "INSERT INTO kb_chunks VALUES %s", data, page_size=2000)
    insert_s = round(time.time() - t0, 2)

    t0 = time.time()
    cur.execute("""CREATE INDEX kb_hnsw ON kb_chunks USING hnsw (embedding vector_cosine_ops)
                   WITH (m = 16, ef_construction = 100)""")
    index_s = round(time.time() - t0, 2)
    cur.execute("SELECT pg_size_pretty(pg_relation_size('kb_hnsw')), "
                "pg_size_pretty(pg_relation_size('kb_chunks'))")
    index_size, table_size = cur.fetchone()

    def run_queries(where_sql, params_fn, ef):
        cur.execute(f"SET hnsw.ef_search = {ef}")
        times, got = [], []
        for qi in range(len(evals)):
            q = qemb[qi]
            t0 = time.perf_counter()
            if where_sql:
                cur.execute(f"""SELECT id FROM kb_chunks WHERE {where_sql}
                                ORDER BY embedding <=> %s LIMIT 10""",
                            params_fn(q))
            else:
                cur.execute("SELECT id FROM kb_chunks ORDER BY embedding <=> %s LIMIT 10",
                            (q,))
            got.append([r[0] for r in cur.fetchall()])
            times.append((time.perf_counter() - t0) * 1000)
        return got, lat_stats(times)

    def recall(got, ref):
        return round(float(np.mean([len(set(g) & set(r)) / 10.0
                                    for g, r in zip(got, ref)])), 4)

    sweep = {}
    for ef in (16, 40, 64, 128, 256):
        got, st = run_queries(None, None, ef)
        sweep[str(ef)] = {"latency": st, "recall_vs_exact": recall(got, exact_top10)}
    got_f, st_f = run_queries("product = %s", lambda q: (filter_product, q), 64)
    filtered = {"product": filter_product, "subset_docs": len(subset_idx),
                "latency": st_f, "recall_vs_subset_exact": recall(got_f, subset_exact)}

    # 过滤计数对照（全库真值用元数据直接数）
    def truth(fn):
        return sum(1 for m in metas if fn(m))
    conds = {
        "eq": ("product = %s", (filter_product,), lambda m: m["product"] == filter_product),
        "range_year": ("year >= 2026", (), lambda m: m["year"] >= 2026),
        "and_combo": ("kind = '手册' AND version = 'V3.0'", (),
                      lambda m: m["kind"] == "手册" and m["version"] == "V3.0"),
        "in_set": ("version IN ('V2.1','V3.0')", (),
                   lambda m: m["version"] in ("V2.1", "V3.0")),
    }
    filter_counts = {}
    for name, (sql, params, fn) in conds.items():
        cur.execute(f"SELECT count(*) FROM kb_chunks WHERE {sql}", params)
        filter_counts[name] = {"pgvector": cur.fetchone()[0], "truth": truth(fn)}

    # 更新语义
    upd = {}
    probe = data[0]
    try:
        cur.execute("INSERT INTO kb_chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", probe)
        upd["insert_existing_id"] = "ok_no_error"
    except Exception as ex:
        conn.rollback() if not conn.autocommit else None
        upd["insert_existing_id"] = f"error: {ex.pgerror.strip().splitlines()[0] if ex.pgerror else ex}"
    new_meta = list(probe)
    cur.execute("""INSERT INTO kb_chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (id) DO UPDATE SET region = EXCLUDED.region""",
                probe[:4] + ("已更新区域",) + probe[5:])
    cur.execute("SELECT region FROM kb_chunks WHERE id = %s", (probe[0],))
    upd["on_conflict_upsert_visible"] = cur.fetchone()[0] == "已更新区域"
    cur.execute("DELETE FROM kb_chunks WHERE id = %s", (probe[0],))
    cur.execute("SELECT count(*) FROM kb_chunks WHERE id = %s", (probe[0],))
    upd["delete_gone"] = cur.fetchone()[0] == 0
    cur.execute("INSERT INTO kb_chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", probe)

    # REINDEX 耗时（索引重建的在线手段）
    t0 = time.time()
    cur.execute("REINDEX INDEX kb_hnsw")
    reindex_s = round(time.time() - t0, 2)

    result = {"n_docs": len(rows), "dim": 512, "vector_source": "tfidf-svd-512",
              "postgres": pg_version, "pgvector_extension": ext_version,
              "insert_s": insert_s, "hnsw_index_s": index_s,
              "index_size": index_size, "table_size": table_size,
              "ef_search_sweep": sweep, "filtered_query": filtered,
              "filter_counts": filter_counts, "update_behavior": upd,
              "reindex_s": reindex_s}

    # 备份与恢复：pg_dump 自定义格式导出，删表后恢复，复核计数与召回
    pg_bin = Path(args.pg_bin) if args.pg_bin else None
    if pg_bin and (pg_bin / "pg_dump").exists():
        env = dict(os.environ)
        dump = Path("runs/pgvector-dump.sql")
        parts = dict(kv.split("=", 1) for kv in dsn.split() if "=" in kv)
        cmd = [str(pg_bin / "pg_dump"), "-h", parts.get("host", "127.0.0.1"),
               "-p", parts.get("port", "55433"), "-U", parts.get("user", "postgres"),
               "-d", parts.get("dbname", "rag"), "-t", "kb_chunks", "-f", str(dump)]
        subprocess.run(cmd, check=True, env=env)
        dump_bytes = dump.stat().st_size
        t0 = time.time()
        cur.execute("DROP TABLE kb_chunks")
        subprocess.run([str(pg_bin / "psql"), "-h", parts.get("host", "127.0.0.1"),
                        "-p", parts.get("port", "55433"), "-U", parts.get("user", "postgres"),
                        "-d", parts.get("dbname", "rag"), "-f", str(dump)],
                       check=True, env=env, capture_output=True)
        restore_s = round(time.time() - t0, 2)
        conn2 = psycopg2.connect(dsn)
        conn2.autocommit = True
        register_vector(conn2)
        cur2 = conn2.cursor()
        cur2.execute("SELECT count(*) FROM kb_chunks")
        restored_n = cur2.fetchone()[0]
        cur2.execute("SET hnsw.ef_search = 64")
        got2 = []
        for qi in range(len(evals)):
            cur2.execute("SELECT id FROM kb_chunks ORDER BY embedding <=> %s LIMIT 10",
                         (qemb[qi],))
            got2.append([r[0] for r in cur2.fetchall()])
        result["backup_restore"] = {"dump_bytes": dump_bytes, "restore_s": restore_s,
                                    "restored_rows": restored_n,
                                    "recall_after_restore": recall(got2, exact_top10)}
        conn2.close()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    conn.close()


if __name__ == "__main__":
    main()

"""pgvector 过滤查询的执行计划核查（扩展语料 10,080 篇，读 eval_stores.py 留下的 kb_expanded 表）。

eval_filter_latency.py 记录的执行计划用的是只取 id 的简化语句，与 PgVectorStore.search 实际发出的语句
（还取 1 - 距离 与 meta 两列）形态不同，优化器的选择可能不同。本脚本对实际语句的形态，在五个条件
（四档选择率与无过滤）下各取 1 条查询向量，执行 EXPLAIN (ANALYZE, BUFFERS)，记录：
计划的顶层节点、是否用到 HNSW 索引、执行耗时、返回行数；简化语句（只取 id）的计划作对照。
ef_search=64，迭代扫描关闭，与 eval_filter_latency.py 的设置相同。
另对无过滤的实际语句按 eval_stores.py 的 ef_search 扫描档位（16、40、64、128、256）各看一次计划，
判断那组召回是否真的来自 HNSW。
最后对无过滤查询比较三种做法（60 条评估集查询，ef_search=64，各跑 3 轮取 p50）：优化器自选（默认）；
本会话关闭顺序扫描（enable_seqscan=off，强制走 HNSW）；把向量列改为 STORAGE PLAIN 的副本表
kb_plancheck_plain（向量存进表的主体，不进 TOAST），重建同参数 HNSW 后由优化器自选。记录计划、p50 与
相对子集精确检索的 Recall@10。副本表在结束时删除。

用法：python scripts/pg_plan_check.py --out runs/pg_plan_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_filter_latency import FILTERS, NO_FILTER, PG_DSN  # noqa: E402
from prag.stores.pgvector_store import PgVectorStore, to_sql_where  # noqa: E402


def plan(pg: PgVectorStore, sql: str, params: list, ef: int = 64) -> dict:
    with pg.conn.transaction():
        pg.conn.execute(f"SET LOCAL hnsw.ef_search = {int(ef)}")
        pg.conn.execute("SET LOCAL hnsw.iterative_scan = off")
        rows = [r[0] for r in pg.conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql, params).fetchone()]
    top = rows[0]["Plan"]

    def nodes(p):
        yield p
        for ch in p.get("Plans", []):
            yield from nodes(ch)

    ns = list(nodes(top))
    return {"nodes": [f'{n["Node Type"]}' + (f' using {n["Index Name"]}' if "Index Name" in n else "") for n in ns],
            "uses_hnsw": any(n.get("Index Name", "").endswith("_hnsw") for n in ns),
            "exec_ms": round(rows[0]["Execution Time"], 3), "rows": top.get("Actual Rows"),
            "total_cost": top.get("Total Cost")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/pg_plan_check.json")
    args = ap.parse_args()
    vecs = np.load(ROOT / "runs/expanded/vectors.npy")
    pg = PgVectorStore(PG_DSN, "kb_expanded", vecs.shape[1], ef_search=64)
    n = pg.conn.execute("SELECT count(*) FROM kb_expanded").fetchone()[0]
    store = pg.conn.execute("SELECT attstorage FROM pg_attribute WHERE attrelid='kb_expanded'::regclass "
                            "AND attname='embedding'").fetchone()[0]
    sizes = pg.conn.execute("SELECT pg_relation_size('kb_expanded'), pg_relation_size(reltoastrelid), "
                            "pg_relation_size('kb_expanded_hnsw') FROM pg_class WHERE relname='kb_expanded'").fetchone()
    q = vecs[0].astype(np.float32)          # 一条库内向量作查询；计划形态与具体向量无关
    res = {"rows": n, "embedding_storage": store,
           "bytes": {"heap": sizes[0], "toast": sizes[1], "hnsw_index": sizes[2]}, "conditions": {}}
    for name, flt in {**FILTERS, NO_FILTER: None}.items():
        where, params = to_sql_where(flt)
        full = (f"SELECT id, 1 - (embedding <=> %s) AS score, meta FROM kb_expanded {where} "
                f"ORDER BY embedding <=> %s LIMIT %s", [q, *params, q, 10])
        slim = (f"SELECT id FROM kb_expanded {where} ORDER BY embedding <=> %s LIMIT %s", [*params, q, 10])
        res["conditions"][name] = {"actual_query": plan(pg, *full), "id_only": plan(pg, *slim)}
        print(name, json.dumps(res["conditions"][name], ensure_ascii=False), flush=True)
    full = ("SELECT id, 1 - (embedding <=> %s) AS score, meta FROM kb_expanded ORDER BY embedding <=> %s LIMIT %s",
            [q, q, 10])
    res["ef_sweep_no_filter"] = {}
    for ef in (16, 40, 64, 128, 256):
        p = plan(pg, *full, ef=ef)
        res["ef_sweep_no_filter"][ef] = {"uses_hnsw": p["uses_hnsw"], "nodes": p["nodes"], "total_cost": p["total_cost"]}
        print("ef_search", ef, json.dumps(res["ef_sweep_no_filter"][ef], ensure_ascii=False), flush=True)
    # 三种做法的延迟与召回
    import statistics
    import time

    from prag.embedding.st import EmbedConfig, STEmbedder
    from prag.evalset import load_evalset

    qs = load_evalset(ROOT / "data/eval.jsonl")[:60]
    emb = STEmbedder(EmbedConfig("BAAI/bge-small-zh-v1.5"), cache_path=str(ROOT / "runs/emb_cache.sqlite"))
    qv = emb.encode_queries([x.q for x in qs]).astype(np.float32)
    ids_in = [r[0] for r in pg.conn.execute("SELECT id FROM kb_expanded ORDER BY id").fetchall()]
    metas = [json.loads(l) for l in open(ROOT / "runs/expanded/meta.jsonl", encoding="utf-8")]
    row_of = {m["doc_id"]: i for i, m in enumerate(metas)}
    keep = np.array([row_of[i] for i in ids_in])
    sub = vecs[keep]
    truth = [[ids_in[j] for j in np.argsort(-(sub @ v))[:10]] for v in qv]

    def bench(table: str, seqscan: bool) -> dict:
        lat, rec, used = [], [], set()
        for _ in range(3):
            for v, tr in zip(qv, truth):
                with pg.conn.transaction():
                    pg.conn.execute("SET LOCAL hnsw.ef_search = 64")
                    if not seqscan:
                        pg.conn.execute("SET LOCAL enable_seqscan = off")
                    t0 = time.perf_counter()
                    got = [r[0] for r in pg.conn.execute(
                        f"SELECT id, 1 - (embedding <=> %s) AS score, meta FROM {table} ORDER BY embedding <=> %s LIMIT 10",
                        [v, v]).fetchall()]
                    lat.append((time.perf_counter() - t0) * 1000)
                rec.append(len(set(tr) & set(got)) / 10)
        with pg.conn.transaction():
            pg.conn.execute("SET LOCAL hnsw.ef_search = 64")
            if not seqscan:
                pg.conn.execute("SET LOCAL enable_seqscan = off")
            txt = [r[0] for r in pg.conn.execute(
                f"EXPLAIN SELECT id, 1 - (embedding <=> %s) AS score, meta FROM {table} ORDER BY embedding <=> %s LIMIT 10",
                [qv[0], qv[0]]).fetchall()]
        return {"plan": [s.strip() for s in txt if "->" in s or s.startswith("Limit")][:3],
                "uses_hnsw": any("_hnsw" in s for s in txt), "p50_ms": round(statistics.median(lat), 3),
                "recall@10": round(statistics.mean(rec), 4), "n": len(lat)}

    res["no_filter_compare"] = {"默认（优化器自选）": bench("kb_expanded", True),
                                "关闭顺序扫描": bench("kb_expanded", False)}
    pg.conn.execute("DROP TABLE IF EXISTS kb_plancheck_plain")
    pg.conn.execute("CREATE TABLE kb_plancheck_plain (id text PRIMARY KEY, embedding vector(512), meta jsonb)")
    pg.conn.execute("ALTER TABLE kb_plancheck_plain ALTER COLUMN embedding SET STORAGE PLAIN")
    pg.conn.execute("INSERT INTO kb_plancheck_plain SELECT id, embedding, meta FROM kb_expanded")
    t0 = time.time()
    pg.conn.execute("CREATE INDEX kb_plancheck_plain_hnsw ON kb_plancheck_plain USING hnsw "
                    "(embedding vector_cosine_ops) WITH (m = 16, ef_construction = 100)")
    pg.conn.execute("ANALYZE kb_plancheck_plain")
    res["plain_copy"] = {"index_build_s": round(time.time() - t0, 1),
                         "bytes": dict(zip(("heap", "toast"), pg.conn.execute(
                             "SELECT pg_relation_size('kb_plancheck_plain'), coalesce(pg_relation_size(nullif(reltoastrelid, 0)), 0) "
                             "FROM pg_class WHERE relname='kb_plancheck_plain'").fetchone()))}
    res["no_filter_compare"]["STORAGE PLAIN 副本（优化器自选）"] = bench("kb_plancheck_plain", True)
    pg.conn.execute("DROP TABLE kb_plancheck_plain")
    for k, v in res["no_filter_compare"].items():
        print(k, json.dumps(v, ensure_ascii=False), flush=True)
    print(json.dumps({k: v for k, v in res.items() if k != "conditions"}, ensure_ascii=False), flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""过滤检索的延迟随选择率的变化（扩展语料 10,080 篇，向量与 scripts/eval_stores.py 相同）。

对每种执行方式，分别测「无过滤」与四档选择率条件下单条查询的延迟 p50 / p95：

- Qdrant 服务模式（ef=128，payload 字段建索引）三种配置：默认、建图、建图且过滤走图（见 main 内注释）；
- pgvector（HNSW，ef_search=64，迭代扫描关 / 开两种）；
- Chroma（嵌入式，HNSW ef=128，where 过滤）；
- LanceDB（IVF_PQ 默认参数，前置过滤）；
- 应用层后置过滤（FAISS HNSW ef=1024 取前 100 / 前 1,000，再按条件筛）；
- 子集内精确计算（numpy 内积；子集行号预先算好，作为成本参照）。

每个单元先预热一轮（60 条查询），再测 --rounds 轮；各轮内条件与方式的顺序按固定种子打乱，
让机器负载的波动分摊到所有单元。机器是共享的，测量期间每 2 秒采样一次 1 分钟负载均值，
结果连同每轮的 p50 一起写出，用于判断相对比较是否可信。

查询向量走 runs/emb_cache.sqlite 缓存（与 eval_stores.py 同一配置），缓存缺失时才加载
bge-small-zh-v1.5 补算。脚本使用独立的集合与表名（kb_filterlat），结束时删除。

用法：python scripts/eval_filter_latency.py --out runs/filter_latency.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # 单查询延迟：限制数学库线程，减少共享机器上的争用

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prag.stores import Filter  # noqa: E402

QDRANT_URL = "http://127.0.0.1:16333"
PG_DSN = "postgresql://postgres:prag@127.0.0.1:15432/prag"
NAME = "kb_filterlat"
FILTERS = {  # 与 scripts/eval_stores.py 相同的四档
    "product=HY-K55B": Filter(equals={"product": "HY-K55B"}),
    "kind=manual,version=V3.0": Filter(equals={"kind": "manual", "version": "V3.0"}),
    "region=华东": Filter(equals={"region": "华东"}),
    "year>=2026": Filter(gte={"year": 2026}),
}
NO_FILTER = "无过滤"


# ---------- 纯函数（tests/test_filter_latency.py 覆盖） ----------

def pct(xs: list[float], q: float) -> float:
    """最近秩分位数，与 eval_stores.py 的 p95 取法一致：sorted[int(q*(n-1))]。"""
    s = sorted(xs)
    return s[int(q * (len(s) - 1))]


def summarize(lat_s: list[float]) -> dict:
    """秒 → 毫秒的 p50 / p95 / 均值。"""
    ms = [x * 1000 for x in lat_s]
    return {"n": len(ms), "p50_ms": round(statistics.median(ms), 3), "p95_ms": round(pct(ms, 0.95), 3),
            "mean_ms": round(statistics.mean(ms), 3)}


def post_filter(ranked, keep, k: int = 10) -> list[int]:
    """应用层后置过滤：按名次顺序保留 keep(行号) 为真的行号，取前 k 个，不足不补。"""
    return [j for j in ranked if j >= 0 and keep(j)][:k]


def subset_exact(q: np.ndarray, sub_vecs: np.ndarray, sub_rows: np.ndarray, k: int = 10) -> list[int]:
    """子集内精确检索：对预先取出的子集矩阵做内积，返回全库行号。"""
    s = sub_vecs @ q
    kk = min(k, len(s))
    top = np.argpartition(-s, kk - 1)[:kk]
    return [int(sub_rows[i]) for i in top[np.argsort(-s[top])]]


def recall(truth: list, got: list, k: int = 10) -> float:
    t = truth[:k]
    return len(set(t) & set(got[:k])) / len(t) if t else 1.0


class LoadSampler:
    """后台线程按固定间隔记录 os.getloadavg() 的 1 分钟值。"""

    def __init__(self, interval: float = 2.0):
        self.interval, self.samples = interval, []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.samples.append(os.getloadavg()[0])
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def stats(self) -> dict:
        s = self.samples or [float("nan")]
        return {"n_samples": len(self.samples), "load1_mean": round(statistics.mean(s), 2),
                "load1_min": round(min(s), 2), "load1_max": round(max(s), 2)}


# ---------- 测量 ----------

def _wait_qdrant_green(qd, n: int, need_index: bool, timeout: float = 900) -> dict:
    """等集合 green 且已索引向量数连续三次采样不变；need_index 时还要求已索引数大于 0。

    向量体积低于 indexing_threshold 的小段不会建图，所以已索引数不一定等于 n。
    """
    t0, last, stable = time.time(), None, 0
    while True:
        info = qd.client.get_collection(qd.name)
        indexed = info.indexed_vectors_count or 0
        stable = stable + 1 if indexed == last else 0
        last = indexed
        if str(info.status).lower().endswith("green") and stable >= 3 and (indexed > 0 or not need_index):
            return {"status": str(info.status), "indexed_vectors_count": indexed,
                    "points_count": info.points_count, "segments_count": info.segments_count,
                    "indexing_threshold_kb": info.config.optimizer_config.indexing_threshold,
                    "full_scan_threshold_kb": info.config.hnsw_config.full_scan_threshold,
                    "wait_s": round(time.time() - t0, 1)}
        if time.time() - t0 > timeout:
            raise TimeoutError(f"qdrant collection {qd.name}: status {info.status}, indexed {indexed}/{n}")
        time.sleep(2)


def _pg_plan(pg, qvec, flt, iterative: bool) -> list[str]:
    from prag.stores.pgvector_store import to_sql_where

    where, params = to_sql_where(flt)
    v = np.asarray(qvec, dtype=np.float32)
    with pg.conn.transaction():
        pg.conn.execute(f"SET LOCAL hnsw.ef_search = {int(pg.ef_search)}")
        pg.conn.execute(f"SET LOCAL hnsw.iterative_scan = {'relaxed_order' if iterative else 'off'}")
        rows = pg.conn.execute(f"EXPLAIN SELECT id FROM {pg.table} {where} ORDER BY embedding <=> %s LIMIT %s",
                               [*params, v, 10]).fetchall()
    return [r[0] for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/filter_latency.json")
    ap.add_argument("--queries", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    t_start = time.time()
    res: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "cpu_count": os.cpu_count(),
                 "load_start": [round(x, 2) for x in os.getloadavg()]}

    base = ROOT / "runs/expanded"
    vecs = np.load(base / "vectors.npy")
    metas = [json.loads(l) for l in open(base / "meta.jsonl", encoding="utf-8")]
    for m in metas:
        m.pop("text", None)
    ids = [m["doc_id"] for m in metas]
    model = (base / "model.txt").read_text(encoding="utf-8").strip()
    if model != "bge-small-zh-v1.5":
        sys.exit(f"vectors are {model}; this script only re-encodes queries with bge-small-zh-v1.5")
    from prag.embedding.st import EmbedConfig, STEmbedder
    from prag.evalset import load_evalset

    qs = load_evalset(ROOT / "data/eval.jsonl")[: args.queries]
    emb = STEmbedder(EmbedConfig(f"BAAI/{model}"), cache_path=str(ROOT / "runs/emb_cache.sqlite"))
    qv = emb.encode_queries([q.q for q in qs]).astype(np.float32)
    res.update({"model": model, "n_docs": len(ids), "dim": int(vecs.shape[1]), "n_queries": len(qs),
                "query_vectors": "cache" if emb._model is None else "encoded"})

    masks = {k: np.array([f.matches(m) for m in metas]) for k, f in FILTERS.items()}
    masks[NO_FILTER] = np.ones(len(ids), dtype=bool)
    flts: dict[str, Filter | None] = {**FILTERS, NO_FILTER: None}
    res["selectivity"] = {k: round(float(masks[k].mean()), 4) for k in flts}
    sub = {k: (vecs[np.flatnonzero(mk)], np.flatnonzero(mk)) for k, mk in masks.items()}
    truth = {k: [[ids[j] for j in subset_exact(q, *sub[k])] for q in qv] for k in flts}

    import faiss

    faiss.omp_set_num_threads(1)
    hidx = faiss.IndexHNSWFlat(vecs.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    hidx.hnsw.efConstruction = 100
    hidx.add(vecs)
    hidx.hnsw.efSearch = 1024
    meta_by_id = dict(zip(ids, metas))

    work = ROOT / "runs/filterlat_work"
    shutil.rmtree(work, ignore_errors=True)
    from prag.stores.chroma_store import ChromaStore
    from prag.stores.lance_store import LanceStore
    from prag.stores.pgvector_store import PgVectorStore
    from prag.stores.qdrant_store import QdrantStore

    t = time.time()
    ch = ChromaStore(str(work / "chroma"), ef_search=128)
    ch.upsert(ids, vecs, metas)
    # Qdrant 三种配置：
    #   默认：与 eval_stores.py 相同。按 CPU 数切成多个段，每段向量体积低于 indexing_threshold（10,000 KB），
    #         段不建 HNSW，查询在各段内逐点计算；
    #   建图：indexing_threshold 降到 1,000 KB，各段建 HNSW；过滤时按 full_scan_threshold（默认 10,000 KB）
    #         判断，满足条件的点少于阈值就用 payload 索引取点后直接计算；
    #   建图且过滤走图：再把 full_scan_threshold 降到 10 KB，带过滤查询也在 HNSW 上边走边过滤。
    from qdrant_client import models as qm

    qdrant_cfgs = {"qdrant(默认配置)": None,
                   "qdrant(建图)": (1000, None),
                   "qdrant(建图,过滤走图)": (1000, 10)}
    qds = {}
    for i, (label, cfg) in enumerate(qdrant_cfgs.items()):
        st = QdrantStore(QDRANT_URL, f"{NAME}_{i}", vecs.shape[1], ef=128,
                         keyword_fields=("product", "kind", "version", "region"), integer_fields=("year",),
                         recreate=True)
        if cfg:
            st.client.update_collection(
                st.name, optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=cfg[0]),
                hnsw_config=qm.HnswConfigDiff(full_scan_threshold=cfg[1]) if cfg[1] else None)
        st.upsert(ids, vecs, metas)
        qds[label] = st
    pg = PgVectorStore(PG_DSN, NAME, vecs.shape[1], ef_search=64, recreate=True)
    for i in range(0, len(ids), 1000):
        pg.upsert(ids[i:i + 1000], vecs[i:i + 1000], metas[i:i + 1000])
    pg.build_index()
    la = LanceStore(str(work / "lance"))
    la.add(ids, vecs, metas)
    la.build_index(partitions=64, sub_vectors=64)
    res["qdrant_collections"] = {label: _wait_qdrant_green(st, len(ids), need_index=qdrant_cfgs[label] is not None)
                                 for label, st in qds.items()}
    res["build_s"] = round(time.time() - t, 1)
    print("stores ready", json.dumps(res["qdrant_collections"], ensure_ascii=False), flush=True)

    def _post(depth):
        def run(q, f=None):
            if f is None:  # 无过滤时不需要放大深度
                _, I = hidx.search(q[None, :], 10)
                return [ids[j] for j in I[0] if j >= 0]
            _, I = hidx.search(q[None, :], depth)
            return [ids[j] for j in post_filter(I[0], lambda j: f.matches(meta_by_id[ids[j]]))]
        return run

    def _exact(q, f=None, _key=None):
        return [ids[j] for j in subset_exact(q, *sub[_key])]

    runners = {
        **{label: (lambda q, f=None, key=None, st=st: [h.id for h in st.search(q, 10, f)]) for label, st in qds.items()},
        "pgvector(ef_search=64)": lambda q, f=None, key=None: [h.id for h in pg.search(q, 10, f)],
        "pgvector(ef_search=64,iterative)": lambda q, f=None, key=None: [h.id for h in pg.search(q, 10, f, iterative=True)],
        "chroma": lambda q, f=None, key=None: [h.id for h in ch.search(q, 10, f)],
        "lancedb(IVF_PQ 默认)": lambda q, f=None, key=None: [h.id for h in la.search(q, 10, f)],
        "后置过滤(深度100)": lambda q, f=None, key=None, r=_post(100): r(q, f),
        "后置过滤(深度1000)": lambda q, f=None, key=None, r=_post(1000): r(q, f),
        "子集精确计算": lambda q, f=None, key=None: _exact(q, f, key),
    }
    res["pg_plans"] = {f"{k}|{'iterative' if it else 'off'}": _pg_plan(pg, qv[0], flts[k], it)
                       for k in flts for it in (False, True)}
    res["versions"] = _versions()

    cells = [(m, c) for m in runners for c in flts]
    lat = {cell: [] for cell in cells}
    per_round = {cell: [] for cell in cells}
    quality = {}
    rng = random.Random(args.seed)
    with LoadSampler() as sampler:
        # 预热：每个单元完整跑一轮，同时记录召回与返回条数（核对执行路径与表 5-4 一致）
        for m, c in cells:
            rec, n_ret = [], []
            for i, q in enumerate(qv):
                got = runners[m](q, flts[c], key=c)
                rec.append(recall(truth[c][i], got))
                n_ret.append(len(got))
            quality[(m, c)] = {"recall@10": round(statistics.mean(rec), 4), "returned": round(statistics.mean(n_ret), 2)}
        print("warmup done", round(time.time() - t_start), "s; load", os.getloadavg(), flush=True)
        round_load = []
        for r in range(args.rounds):
            order = cells[:]
            rng.shuffle(order)
            round_load.append([round(x, 2) for x in os.getloadavg()])
            for m, c in order:
                f, run = flts[c], runners[m]
                cur = []
                for q in qv:
                    t0 = time.perf_counter()
                    run(q, f, key=c)
                    cur.append(time.perf_counter() - t0)
                lat[(m, c)] += cur
                per_round[(m, c)].append(round(statistics.median(cur) * 1000, 3))
            print(f"round {r + 1}/{args.rounds} done; load {os.getloadavg()}", flush=True)
    res["load_during"] = {**sampler.stats(), "per_round_start": round_load}

    table = {}
    for m in runners:
        row = {}
        for c in flts:
            row[c] = {**summarize(lat[(m, c)]), "round_p50_ms": per_round[(m, c)], **quality[(m, c)]}
        base_p50 = row[NO_FILTER]["p50_ms"]
        for c in flts:
            row[c]["p50_vs_nofilter"] = round(row[c]["p50_ms"] / base_p50, 2) if base_p50 else None
        table[m] = row
        print(m, json.dumps({c: (v["p50_ms"], v["p95_ms"], v["recall@10"], v["returned"]) for c, v in row.items()},
                            ensure_ascii=False), flush=True)
    res["latency"] = table
    res["load_end"] = [round(x, 2) for x in os.getloadavg()]
    res["elapsed_s"] = round(time.time() - t_start, 1)

    # 清理：只删本脚本建的集合、表与目录
    for st in qds.values():
        st.client.delete_collection(st.name)
    pg.conn.execute(f"DROP TABLE IF EXISTS {NAME}")
    shutil.rmtree(work, ignore_errors=True)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out, "elapsed", res["elapsed_s"], "s", flush=True)


def _versions() -> dict:
    import chromadb
    import faiss
    import httpx
    import lancedb

    v = {"chromadb": chromadb.__version__, "lancedb": lancedb.__version__, "faiss": faiss.__version__}
    try:
        v["qdrant_server"] = httpx.get(QDRANT_URL, timeout=5).json().get("version")
    except Exception as e:  # noqa: BLE001
        v["qdrant_server"] = f"unknown ({type(e).__name__})"
    import psycopg

    with psycopg.connect(PG_DSN) as c:
        v["pgvector_ext"] = c.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
        v["postgres"] = c.execute("SHOW server_version").fetchone()[0]
    return v


if __name__ == "__main__":
    main()

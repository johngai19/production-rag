"""向量索引与存储对照（扩展语料 10,080 篇，向量由 runs/expanded/model.txt 记录的模型生成）。

1. HNSW 参数扫描（FAISS）：M 与 ef 对 Recall@10 的影响；
2. IVF 与乘积量化（FAISS）：探测分区数与量化误差；
3. 四个系统（Chroma、Qdrant 服务、pgvector、LanceDB）在同一批向量上的召回；
4. 过滤选择率扫描：四档过滤条件下各执行方式的 Recall@10 与返回条数；
5. 写入语义：重复 id 写入、覆盖与删除后的计数。

Recall@10 的参照是同一批向量上的精确检索结果。延迟只报告同一台机器上的相对倍数。

用法：python scripts/eval_stores.py --out runs/stores.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.stores import ExactStore, Filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
QDRANT_URL = "http://127.0.0.1:16333"
PG_DSN = "postgresql://postgres:prag@127.0.0.1:15432/prag"
FILTERS = {
    "product=HY-K55B": Filter(equals={"product": "HY-K55B"}),
    "kind=manual,version=V3.0": Filter(equals={"kind": "manual", "version": "V3.0"}),
    "region=华东": Filter(equals={"region": "华东"}),
    "year>=2026": Filter(gte={"year": 2026}),
}


def recall(truth: list[str], got: list[str], k: int = 10) -> float:
    t = truth[:k]
    return len(set(t) & set(got[:k])) / len(t) if t else 1.0


def timed(fn, *a, **kw):
    t = time.perf_counter()
    r = fn(*a, **kw)
    return r, time.perf_counter() - t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/stores.json")
    ap.add_argument("--queries", type=int, default=60)
    args = ap.parse_args()
    base = ROOT / "runs/expanded"
    vecs = np.load(base / "vectors.npy")
    metas = [json.loads(l) for l in open(base / "meta.jsonl", encoding="utf-8")]
    for m in metas:
        m.pop("text", None)
    ids = [m["doc_id"] for m in metas]
    qs = load_evalset(ROOT / "data/eval.jsonl")[: args.queries]
    model = (base / "model.txt").read_text(encoding="utf-8").strip()
    if model == "bge-m3":
        qv = BgeM3Embedder().dense([q.q for q in qs])
    else:
        from prag.embedding.st import STEmbedder, EmbedConfig
        qv = STEmbedder(EmbedConfig(f"BAAI/{model}")).encode_queries([q.q for q in qs])
    exact = ExactStore(vecs.shape[1])
    exact.bulk_load(ids, vecs, metas)
    truth = [[h.id for h in exact.search(q, 10)] for q in qv]
    result: dict = {"model": model, "n_docs": len(ids), "dim": int(vecs.shape[1]), "n_queries": len(qs)}
    result["filter_counts"] = {k: exact.count(f) for k, f in FILTERS.items()}
    print("filter counts", result["filter_counts"], flush=True)

    # 1. HNSW 参数扫描
    import faiss

    faiss.omp_set_num_threads(4)
    hnsw = {}
    for m, efc in [(8, 64), (16, 100), (32, 200), (64, 200)]:
        idx = faiss.IndexHNSWFlat(vecs.shape[1], m, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = efc
        idx.add(vecs)
        row = {}
        for ef in (16, 32, 64, 128, 256):
            idx.hnsw.efSearch = ef
            _, I = idx.search(qv, 10)
            row[ef] = round(statistics.mean(recall(t, [ids[j] for j in I[i]]) for i, t in enumerate(truth)), 4)
        hnsw[f"M{m}/efc{efc}"] = row
        print("hnsw", m, efc, row, flush=True)
    result["hnsw"] = hnsw

    # 2. IVF 与 PQ
    ivf = {}
    quant = faiss.IndexFlatIP(vecs.shape[1])
    for name, index in [("IVF64-Flat", faiss.IndexIVFFlat(quant, vecs.shape[1], 64, faiss.METRIC_INNER_PRODUCT)),
                        ("IVF64-PQ64", faiss.IndexIVFPQ(faiss.IndexFlatIP(vecs.shape[1]), vecs.shape[1], 64, 64, 8,
                                                        faiss.METRIC_INNER_PRODUCT))]:
        index.train(vecs)
        index.add(vecs)
        row = {}
        for nprobe in (1, 4, 16, 64):
            index.nprobe = nprobe
            _, I = index.search(qv, 10)
            row[nprobe] = round(statistics.mean(recall(t, [ids[j] for j in I[i]]) for i, t in enumerate(truth)), 4)
        ivf[name] = row
        print("ivf", name, row, flush=True)
    result["ivf"] = ivf

    # 3. 四个系统
    systems = {}
    work = ROOT / "runs/store_work"
    shutil.rmtree(work, ignore_errors=True)
    from prag.stores.chroma_store import ChromaStore
    from prag.stores.lance_store import LanceStore
    from prag.stores.pgvector_store import PgVectorStore
    from prag.stores.qdrant_store import QdrantStore

    ch = ChromaStore(str(work / "chroma"), ef_search=128)
    _, t_build = timed(ch.upsert, ids, vecs, metas)
    qd = QdrantStore(QDRANT_URL, "kb_expanded", vecs.shape[1], ef=128, keyword_fields=("product", "kind", "version", "region"),
                     integer_fields=("year",), recreate=True)
    qd.upsert(ids, vecs, metas)
    pg = PgVectorStore(PG_DSN, "kb_expanded", vecs.shape[1], ef_search=64, recreate=True)
    for i in range(0, len(ids), 1000):
        pg.upsert(ids[i:i + 1000], vecs[i:i + 1000], metas[i:i + 1000])
    pg.build_index()
    la = LanceStore(str(work / "lance"))
    la.add(ids, vecs, metas)
    la.build_index(partitions=64, sub_vectors=64)
    runners = {
        "chroma": lambda q, f=None: ch.search(q, 10, f),
        "qdrant": lambda q, f=None: qd.search(q, 10, f),
        "pgvector(ef_search=64)": lambda q, f=None: pg.search(q, 10, f),
        "pgvector(ef_search=64,iterative)": lambda q, f=None: pg.search(q, 10, f, iterative=True),
        "lancedb(IVF_PQ 默认)": lambda q, f=None: la.search(q, 10, f),
        "lancedb(IVF_PQ, refine 10)": lambda q, f=None: la.search(q, 10, f, refine=10),
    }
    result["system_counts"] = {name: {k: st.count(f) for k, f in FILTERS.items()}
                               for name, st in [("chroma", ch), ("qdrant", qd), ("pgvector", pg), ("lancedb", la)]}
    print("system counts", result["system_counts"], flush=True)
    lat_base = None
    for name, run in runners.items():
        rec, lat = [], []
        for i, q in enumerate(qv):
            hits, t = timed(run, q)
            rec.append(recall(truth[i], [h.id for h in hits]))
            lat.append(t)
        p50 = statistics.median(lat)
        systems[name] = {"recall@10": round(statistics.mean(rec), 4), "p50_s": p50,
                         "p95_s": sorted(lat)[int(0.95 * (len(lat) - 1))]}
        print("system", name, systems[name], flush=True)
    result["systems"] = systems

    # pgvector ef_search 扫描
    pg_sweep = {}
    for ef in (16, 40, 64, 128, 256):
        pg.ef_search = ef
        rec = [recall(truth[i], [h.id for h in pg.search(q, 10)]) for i, q in enumerate(qv)]
        pg_sweep[ef] = round(statistics.mean(rec), 4)
    pg.ef_search = 64
    result["pgvector_ef_search"] = pg_sweep
    print("pg sweep", pg_sweep, flush=True)

    # 4. 过滤选择率扫描
    hidx = faiss.IndexHNSWFlat(vecs.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    hidx.hnsw.efConstruction = 100
    hidx.add(vecs)
    hidx.hnsw.efSearch = 1024
    meta_by_id = dict(zip(ids, metas))
    sel = {}
    for fname, flt in FILTERS.items():
        ftruth = [[h.id for h in exact.search(q, 10, flt)] for q in qv]
        row = {}
        for depth in (100, 1000):
            _, I = hidx.search(qv, depth)
            rec, n_ret = [], []
            for i in range(len(qv)):
                got = [ids[j] for j in I[i] if j >= 0 and flt.matches(meta_by_id[ids[j]])][:10]
                rec.append(recall(ftruth[i], got))
                n_ret.append(len(got))
            row[f"后置过滤(深度{depth})"] = {"recall@10": round(statistics.mean(rec), 4), "returned": round(statistics.mean(n_ret), 2)}
        for name in ("qdrant", "pgvector(ef_search=64)", "pgvector(ef_search=64,iterative)", "lancedb(IVF_PQ 默认)", "chroma"):
            rec, n_ret = [], []
            for i, q in enumerate(qv):
                got = [h.id for h in runners[name](q, flt)]
                rec.append(recall(ftruth[i], got))
                n_ret.append(len(got))
            row[name] = {"recall@10": round(statistics.mean(rec), 4), "returned": round(statistics.mean(n_ret), 2)}
        sel[fname] = {"selectivity": round(exact.count(flt) / len(ids), 4), **row}
        print("filter", fname, json.dumps(sel[fname], ensure_ascii=False), flush=True)
    result["selectivity"] = sel

    # 5. 写入语义
    sem = {}
    probe_id, v0, m0 = ids[0], vecs[0], dict(metas[0])
    m1 = {**m0, "region": "测试区"}
    ch.add([probe_id], v0[None, :], [m1])
    sem["chroma.add 已存在 id"] = ch.col.get(ids=[probe_id])["metadatas"][0]["region"]
    ch.upsert([probe_id], v0[None, :], [m1])
    sem["chroma.upsert 已存在 id"] = ch.col.get(ids=[probe_id])["metadatas"][0]["region"]
    qd.upsert([probe_id], v0[None, :], [m1])
    sem["qdrant.upsert 后计数"] = qd.count()
    before = la.count()
    la.add([probe_id], v0[None, :], [m1])
    sem["lancedb.add 已存在 id 后行数增加"] = la.count() - before
    la.delete([probe_id])
    la.add([probe_id], v0[None, :], [m0])
    sem["lancedb 删后重写行数"] = la.count()
    try:
        pg.insert([probe_id], v0[None, :], [m1])
        sem["pgvector.INSERT 重复主键"] = "成功"
    except Exception as e:  # noqa: BLE001
        sem["pgvector.INSERT 重复主键"] = type(e).__name__
        pg.conn.rollback() if not pg.conn.autocommit else None
    pg.upsert([probe_id], v0[None, :], [m1])
    sem["pgvector.ON CONFLICT 后 region"] = pg.conn.execute(
        f"SELECT meta->>'region' FROM {pg.table} WHERE id = %s", [probe_id]).fetchone()[0]
    for store, nm in [(ch, "chroma"), (qd, "qdrant"), (pg, "pgvector"), (la, "lancedb")]:
        store.delete([probe_id])
        sem[f"{nm} 删除后计数"] = store.count()
    result["write_semantics"] = sem
    print("semantics", json.dumps(sem, ensure_ascii=False), flush=True)

    # 6. 规模：十万级（向量加扰动复制 10 份）
    rng = np.random.default_rng(0)
    big = np.concatenate([vecs] + [vecs + rng.normal(scale=0.02, size=vecs.shape).astype(np.float32) for _ in range(9)])
    big /= np.linalg.norm(big, axis=1, keepdims=True)
    bt = []
    for q in qv:
        s = big @ q
        bt.append(list(np.argsort(-s)[:10]))
    scale = {"n": int(len(big))}
    idx = faiss.IndexHNSWFlat(big.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 100
    idx.add(big)
    for ef in (128, 256, 512):
        idx.hnsw.efSearch = ef
        _, I = idx.search(qv, 10)
        scale[f"HNSW M16 ef{ef}"] = round(statistics.mean(len(set(bt[i]) & set(I[i])) / 10 for i in range(len(qv))), 4)
    ivfpq = faiss.IndexIVFPQ(faiss.IndexFlatIP(big.shape[1]), big.shape[1], 256, 64, 8, faiss.METRIC_INNER_PRODUCT)
    ivfpq.train(big)
    ivfpq.add(big)
    for nprobe in (8, 32, 128):
        ivfpq.nprobe = nprobe
        _, I = ivfpq.search(qv, 10)
        scale[f"IVF256-PQ64 nprobe{nprobe}"] = round(statistics.mean(len(set(bt[i]) & set(I[i])) / 10 for i in range(len(qv))), 4)
    result["scale_100k"] = scale
    print("scale", scale, flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()

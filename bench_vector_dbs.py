#!/usr/bin/env python3
"""第 5 章规模化对照：Chroma / Qdrant（本地模式）/ LanceDB。

同一份扩增语料（corpus-10k.jsonl）、同一批 bge-m3 向量、同一组查询，
测量三件事：建库耗时、无过滤与带过滤查询的延迟分布（p50/p95）、
带过滤查询相对子集内精确检索的召回。另含两组实验：
- HNSW 参数扫描（Qdrant 主线）：M、ef_construct、查询 ef 的组合对
  召回（相对精确检索）与延迟的影响。
- 过滤语义对照与写入更新行为：同一组过滤条件在三家的结果计数；
  按 id 覆盖写、删除、批量写入的实际行为。

向量只算一次，缓存为 embeddings-10k.npy，三家共用，保证对照条件一致。
用法：python bench_vector_dbs.py --data corpus-10k.jsonl --eval eval.jsonl \
        --out runs/vector-dbs-10k.json
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

TOPK = 10
N_LAT_QUERIES = 60


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q))


def lat_stats(times_ms):
    return {"p50_ms": round(pct(times_ms, 50), 2), "p95_ms": round(pct(times_ms, 95), 2),
            "mean_ms": round(float(np.mean(times_ms)), 2)}


def recall_at_k(retrieved_ids, gold_ids, k=TOPK):
    return len(set(retrieved_ids[:k]) & set(gold_ids)) / max(1, min(k, len(gold_ids)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="corpus-10k.jsonl")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/vector-dbs-10k.json")
    ap.add_argument("--workdir", default="benchdb")
    ap.add_argument("--hnsw-only-points", type=int, default=0,
                    help=">0 时 HNSW 扫描只用前 N 条（默认全量）")
    ap.add_argument("--tfidf", action="store_true",
                    help="用 TF-IDF + SVD 512 维向量代替神经嵌入（规模实验的向量来源在结果中注明）")
    args = ap.parse_args()

    rows = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines()]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    ids = [r["id"] for r in rows]
    metas = [r["meta"] for r in rows]
    id2idx = {d: i for i, d in enumerate(ids)}

    cache = Path("embeddings-10k.npy")
    qcache = Path("qembeddings.npy")
    if args.tfidf:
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
        print(f"tfidf-svd embeddings {emb.shape}", flush=True)
        vector_source = "tfidf-svd-512"
    if not args.tfidf:
        from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model) if not args.tfidf else None
    if args.tfidf:
        pass
    elif cache.exists() and qcache.exists():
        emb = np.load(cache); qemb = np.load(qcache)
    else:
        # 分块编码并逐块落盘，进程中断后可从已完成块续跑
        chunk_dir = Path("emb-chunks"); chunk_dir.mkdir(exist_ok=True)
        parts = []
        CH = 840
        for s in range(0, len(rows), CH):
            cf = chunk_dir / f"chunk-{s:05d}.npy"
            if cf.exists():
                parts.append(np.load(cf)); continue
            part = model.encode([r["text"] for r in rows[s:s + CH]],
                                normalize_embeddings=True, batch_size=64,
                                show_progress_bar=False).astype(np.float32)
            np.save(cf, part); parts.append(part)
            print(f"encoded {s + len(part)}/{len(rows)}", flush=True)
        emb = np.concatenate(parts, axis=0)
        qemb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32)
        np.save(cache, emb); np.save(qcache, qemb)
    if not args.tfidf:
        vector_source = args.model
    print(f"embeddings {emb.shape}", flush=True)

    queries = evals[:N_LAT_QUERIES]
    # 精确检索基准（无过滤）与按 product 过滤的子集基准
    sims = emb @ qemb[:N_LAT_QUERIES].T  # [n_docs, n_q]
    exact_top = []
    for qi in range(N_LAT_QUERIES):
        exact_top.append([ids[i] for i in np.argsort(-sims[:, qi], kind="stable")[:TOPK]])

    # 过滤条件：product 等于查询涉及型号在扩增语料中的一个变体（低选择性），
    # 以及 version 等值（较高选择性）。product 取该型号的 B 系列变体。
    def filter_for(qi):
        import re
        m = re.search(r"HY-[KBD]\d+", queries[qi]["q"])
        return (m.group(0) + "B") if m else None

    filt_products = [filter_for(i) for i in range(N_LAT_QUERIES)]
    exact_filt_top = []
    for qi in range(N_LAT_QUERIES):
        prod = filt_products[qi]
        cand = [i for i, mt in enumerate(metas) if mt["product"] == prod]
        order = sorted(cand, key=lambda i: -sims[i, qi])[:TOPK]
        exact_filt_top.append([ids[i] for i in order])

    workdir = Path(args.workdir)
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    results = {"n_docs": len(rows), "dim": int(emb.shape[1]), "topk": TOPK,
               "vector_source": vector_source,
               "n_latency_queries": N_LAT_QUERIES, "systems": {}}

    # ---------------- Chroma ----------------
    import chromadb
    from chromadb.config import Settings
    t0 = time.perf_counter()
    client = chromadb.PersistentClient(path=str(workdir / "chroma"),
                                       settings=Settings(anonymized_telemetry=False))
    col = client.create_collection("rag", metadata={"hnsw:space": "cosine"})
    B = 2000
    for i in range(0, len(rows), B):
        col.add(ids=ids[i:i + B], embeddings=emb[i:i + B].tolist(),
                documents=[r["text"][:200] for r in rows[i:i + B]],
                metadatas=[{"product": m["product"], "version": m["version"],
                            "kind": m["kind"], "region": m["region"], "year": m["year"]}
                           for m in metas[i:i + B]])
    build_chroma = time.perf_counter() - t0

    def chroma_query(qi, where=None):
        r = col.query(query_embeddings=[qemb[qi].tolist()], n_results=TOPK,
                      where=where, include=[])
        return r["ids"][0]

    times, rec = [], []
    for qi in range(N_LAT_QUERIES):
        t0 = time.perf_counter(); got = chroma_query(qi); times.append((time.perf_counter() - t0) * 1000)
        rec.append(recall_at_k(got, exact_top[qi]))
    ftimes, frec = [], []
    for qi in range(N_LAT_QUERIES):
        if not filt_products[qi]:
            continue
        t0 = time.perf_counter()
        got = chroma_query(qi, where={"product": filt_products[qi]})
        ftimes.append((time.perf_counter() - t0) * 1000)
        frec.append(recall_at_k(got, exact_filt_top[qi]))
    results["systems"]["chroma"] = {
        "version": chromadb.__version__, "build_s": round(build_chroma, 2),
        "query": lat_stats(times), "recall_vs_exact": round(float(np.mean(rec)), 4),
        "filtered_query": lat_stats(ftimes), "filtered_recall_vs_exact_subset": round(float(np.mean(frec)), 4)}
    print("chroma done", flush=True)

    # ---------------- Qdrant (local) ----------------
    from qdrant_client import QdrantClient, models
    t0 = time.perf_counter()
    qc = QdrantClient(path=str(workdir / "qdrant"))
    qc.create_collection("rag", vectors_config=models.VectorParams(
        size=emb.shape[1], distance=models.Distance.COSINE,
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100)))
    for field in ("product", "version", "kind", "region", "year"):
        qc.create_payload_index("rag", field_name=field,
                                field_schema=models.PayloadSchemaType.KEYWORD
                                if field != "year" else models.PayloadSchemaType.INTEGER)
    for i in range(0, len(rows), B):
        qc.upsert("rag", points=[models.PointStruct(
            id=j, vector=emb[j].tolist(), payload=metas[j]) for j in range(i, min(i + B, len(rows)))])
    build_qdrant = time.perf_counter() - t0

    def qdrant_query(qi, flt=None):
        r = qc.query_points("rag", query=qemb[qi].tolist(), limit=TOPK,
                            query_filter=flt, with_payload=False)
        return [str(p.id) if not isinstance(p.id, int) else ids[p.id] for p in r.points]

    # 本地模式下 point id 用整数序号，payload 里另存原始 id
    # 注：上面 upsert 用序号作 id，这里把序号映射回原始 id
    times, rec = [], []
    for qi in range(N_LAT_QUERIES):
        t0 = time.perf_counter(); got = qdrant_query(qi); times.append((time.perf_counter() - t0) * 1000)
        rec.append(recall_at_k(got, exact_top[qi]))
    ftimes, frec = [], []
    for qi in range(N_LAT_QUERIES):
        if not filt_products[qi]:
            continue
        flt = models.Filter(must=[models.FieldCondition(
            key="product", match=models.MatchValue(value=filt_products[qi]))])
        t0 = time.perf_counter(); got = qdrant_query(qi, flt); ftimes.append((time.perf_counter() - t0) * 1000)
        frec.append(recall_at_k(got, exact_filt_top[qi]))
    results["systems"]["qdrant"] = {
        "version": "1.20.0", "mode": "local", "build_s": round(build_qdrant, 2),
        "query": lat_stats(times), "recall_vs_exact": round(float(np.mean(rec)), 4),
        "filtered_query": lat_stats(ftimes), "filtered_recall_vs_exact_subset": round(float(np.mean(frec)), 4)}
    print("qdrant done", flush=True)

    # ---------------- LanceDB ----------------
    import lancedb
    import pyarrow as pa
    t0 = time.perf_counter()
    db = lancedb.connect(str(workdir / "lance"))
    table_data = [{"id": ids[i], "vector": emb[i].tolist(), "text": rows[i]["text"][:200],
                   "product": metas[i]["product"], "version": metas[i]["version"],
                   "kind": metas[i]["kind"], "region": metas[i]["region"],
                   "year": metas[i]["year"]} for i in range(len(rows))]
    lt = db.create_table("rag", data=table_data)
    lt.create_index(metric="cosine", num_partitions=64, num_sub_vectors=64)
    build_lance = time.perf_counter() - t0

    def lance_query(qi, where=None):
        q = lt.search(qemb[qi].tolist()).metric("cosine").limit(TOPK)
        if where:
            q = q.where(where, prefilter=True)
        return [r["id"] for r in q.to_list()]

    times, rec = [], []
    for qi in range(N_LAT_QUERIES):
        t0 = time.perf_counter(); got = lance_query(qi); times.append((time.perf_counter() - t0) * 1000)
        rec.append(recall_at_k(got, exact_top[qi]))
    ftimes, frec = [], []
    for qi in range(N_LAT_QUERIES):
        if not filt_products[qi]:
            continue
        t0 = time.perf_counter()
        got = lance_query(qi, where=f"product = '{filt_products[qi]}'")
        ftimes.append((time.perf_counter() - t0) * 1000)
        frec.append(recall_at_k(got, exact_filt_top[qi]))
    results["systems"]["lancedb"] = {
        "version": lancedb.__version__, "build_s": round(build_lance, 2),
        "query": lat_stats(times), "recall_vs_exact": round(float(np.mean(rec)), 4),
        "filtered_query": lat_stats(ftimes), "filtered_recall_vs_exact_subset": round(float(np.mean(frec)), 4)}
    print("lancedb done", flush=True)

    # ---------------- 过滤语义对照 ----------------
    # 同一组逻辑条件：product 等值 / year 范围 / kind 与 version 组合 /
    # product 集合成员。三家各执行一次，记录返回计数与是否报错。
    sem = {}
    prod_any = metas[0]["product"]
    # Chroma
    sem["chroma"] = {
        "eq": len(col.query(query_embeddings=[qemb[0].tolist()], n_results=10000,
                            where={"product": prod_any}, include=[])["ids"][0]),
        "range_year": len(col.query(query_embeddings=[qemb[0].tolist()], n_results=10000,
                                    where={"year": {"$gte": 2026}}, include=[])["ids"][0]),
        "and_combo": len(col.query(query_embeddings=[qemb[0].tolist()], n_results=10000,
                                   where={"$and": [{"kind": "手册"}, {"version": "V3.0"}]},
                                   include=[])["ids"][0]),
        "in_set": len(col.query(query_embeddings=[qemb[0].tolist()], n_results=10000,
                                where={"version": {"$in": ["V2.1", "V3.0"]}},
                                include=[])["ids"][0]),
    }
    # Qdrant（scroll 计数）
    def qcount(flt):
        return qc.count("rag", count_filter=flt, exact=True).count
    sem["qdrant"] = {
        "eq": qcount(models.Filter(must=[models.FieldCondition(
            key="product", match=models.MatchValue(value=prod_any))])),
        "range_year": qcount(models.Filter(must=[models.FieldCondition(
            key="year", range=models.Range(gte=2026))])),
        "and_combo": qcount(models.Filter(must=[
            models.FieldCondition(key="kind", match=models.MatchValue(value="手册")),
            models.FieldCondition(key="version", match=models.MatchValue(value="V3.0"))])),
        "in_set": qcount(models.Filter(must=[models.FieldCondition(
            key="version", match=models.MatchAny(any=["V2.1", "V3.0"]))])),
    }
    # LanceDB
    def lcount(where):
        return lt.count_rows(filter=where)
    sem["lancedb"] = {
        "eq": lcount(f"product = '{prod_any}'"),
        "range_year": lcount("year >= 2026"),
        "and_combo": lcount("kind = '手册' AND version = 'V3.0'"),
        "in_set": lcount("version IN ('V2.1', 'V3.0')"),
    }
    ground = {
        "eq": sum(1 for m in metas if m["product"] == prod_any),
        "range_year": sum(1 for m in metas if m["year"] >= 2026),
        "and_combo": sum(1 for m in metas if m["kind"] == "手册" and m["version"] == "V3.0"),
        "in_set": sum(1 for m in metas if m["version"] in ("V2.1", "V3.0")),
    }
    results["filter_semantics"] = {"ground_truth": ground, "counts": sem}
    print("filter semantics done", flush=True)

    # ---------------- 写入与更新行为 ----------------
    upd = {}
    # Chroma：同 id 再次 add 报错，须 upsert；删除后计数变化
    try:
        col.add(ids=[ids[0]], embeddings=[emb[0].tolist()], documents=["x"],
                metadatas=[{"product": "Z", "version": "V0", "kind": "手册",
                            "region": "华东", "year": 2026}])
        upd["chroma_add_existing_id"] = "ok"
    except Exception as e:
        upd["chroma_add_existing_id"] = f"error: {type(e).__name__}"
    new_vec = (emb[0] + 0.5 * emb[1]).tolist()
    col.upsert(ids=[ids[0]], embeddings=[new_vec], documents=["updated"],
               metadatas=[{"product": "Z", "version": "V0", "kind": "手册",
                           "region": "华东", "year": 2026}])
    got = col.get(ids=[ids[0]], include=["metadatas"])
    upd["chroma_upsert_visible"] = got["metadatas"][0]["product"] == "Z"
    c_before = col.count(); col.delete(ids=[ids[0]]); upd["chroma_delete_count_delta"] = c_before - col.count()
    # Qdrant：同 id upsert 直接覆盖；删除按 id
    qc.upsert("rag", points=[models.PointStruct(id=0, vector=new_vec, payload={**metas[0], "product": "Z"})])
    p = qc.retrieve("rag", ids=[0], with_payload=True)[0]
    upd["qdrant_upsert_visible"] = p.payload["product"] == "Z"
    qc.delete("rag", points_selector=models.PointIdsList(points=[0]))
    upd["qdrant_delete_gone"] = len(qc.retrieve("rag", ids=[0])) == 0
    # LanceDB：add 同 id 产生重复行，须 merge_insert 或先删后加
    lt.add([{"id": ids[1], "vector": emb[1].tolist(), "text": "dup",
             "product": "Z", "version": "V0", "kind": "手册", "region": "华东", "year": 2026}])
    upd["lancedb_add_existing_id_rows"] = lt.count_rows(filter=f"id = '{ids[1]}'")
    lt.delete(f"id = '{ids[1]}'")
    upd["lancedb_rows_after_delete_all"] = lt.count_rows(filter=f"id = '{ids[1]}'")
    results["update_behavior"] = upd
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("update behavior done (checkpoint written)", flush=True)

    # ---------------- HNSW 参数扫描（Qdrant） ----------------
    n_h = args.hnsw_only_points or len(rows)
    hnsw_rows = []
    for (m_par, efc) in [(8, 64), (16, 100), (32, 200), (64, 200)]:
        for ef in [16, 32, 64, 128, 256]:
            name = f"h_m{m_par}_efc{efc}"
            if qc.collection_exists(name):
                qc.delete_collection(name)
            qc.create_collection(name, vectors_config=models.VectorParams(
                size=emb.shape[1], distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(m=m_par, ef_construct=efc)))
            for i in range(0, n_h, B):
                qc.upsert(name, points=[models.PointStruct(
                    id=j, vector=emb[j].tolist()) for j in range(i, min(i + B, n_h))])
            times, rec = [], []
            for qi in range(N_LAT_QUERIES):
                exact_h = [ids.index(x) for x in exact_top[qi] if ids.index(x) < n_h]
                t0 = time.perf_counter()
                r = qc.query_points(name, query=qemb[qi].tolist(), limit=TOPK,
                                    search_params=models.SearchParams(hnsw_ef=ef),
                                    with_payload=False)
                times.append((time.perf_counter() - t0) * 1000)
                got_idx = [p.id for p in r.points]
                denom = max(1, len(exact_h))
                rec.append(len(set(got_idx) & set(exact_h)) / denom)
            hnsw_rows.append({"M": m_par, "ef_construct": efc, "ef": ef,
                              "recall_vs_exact": round(float(np.mean(rec)), 4),
                              **lat_stats(times)})
            qc.delete_collection(name)
            print(f"hnsw M={m_par} efc={efc} ef={ef} done", flush=True)
    results["hnsw_sweep_qdrant"] = hnsw_rows

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""第 5 章 E06 前半：十万级索引结构对照（HNSW 对 IVF_PQ）。

语料由 corpus-10k.jsonl 的 10,080 篇按厂区维度再扩增 10 倍得到
100,800 篇：每篇追加厂区代码（A 到 J）进正文与元数据，文档编号同步
替换。向量为 TF-IDF+SVD 512 维，与第 5 章其余对照同一来源。测量项：
建库耗时、查询 p50/p95、与精确检索的 Recall@10 重合、索引文件体量。
系统为 hnswlib 的 HNSW（M=16、ef_construction=100、查询 ef=128）与
LanceDB 的 IVF_PQ（256 分区、64 子向量、nprobe 取 8 与 32 两档）。

用法：python scale_100k.py --data corpus-10k.jsonl --eval eval.jsonl \
        --out runs/scale-100k.json --workdir benchdb100k
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

PLANTS = list("ABCDEFGHIJ")


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q))


def lat_stats(xs):
    return {"p50_ms": round(pct(xs, 50), 2), "p95_ms": round(pct(xs, 95), 2),
            "mean_ms": round(float(np.mean(xs)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="corpus-10k.jsonl")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/scale-100k.json")
    ap.add_argument("--workdir", default="benchdb100k")
    args = ap.parse_args()

    rows10 = [json.loads(x) for x in Path(args.data).read_text(encoding="utf-8").splitlines()]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()][:60]
    rows = []
    for p in PLANTS:
        for r in rows10:
            nid = f"{r['id']}-{p}"
            text = r["text"].replace(r["id"], nid) + f"\n适用厂区：{p} 区。"
            meta = dict(r["meta"]); meta["plant"] = p
            rows.append({"id": nid, "text": text, "meta": meta})
    ids = [r["id"] for r in rows]
    n = len(rows)
    print(f"docs {n}", flush=True)

    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    t0 = time.time()
    vec = TfidfVectorizer(token_pattern=r"[a-zA-Z0-9]+|[一-鿿]",
                          ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform([r["text"] for r in rows])
    svd = TruncatedSVD(n_components=512, random_state=20261206)
    emb = svd.fit_transform(X).astype(np.float32)
    qemb = svd.transform(vec.transform([e["q"] for e in evals])).astype(np.float32)
    for arr in (emb, qemb):
        arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
    vectorize_s = round(time.time() - t0, 2)
    print(f"vectors {emb.shape} in {vectorize_s}s", flush=True)

    exact = []
    for qi in range(len(evals)):
        sims = emb @ qemb[qi]
        order = np.argsort(-sims, kind="stable")[:10]
        exact.append([ids[i] for i in order])

    def recall(got):
        return round(float(np.mean([len(set(g) & set(e)) / 10.0
                                    for g, e in zip(got, exact)])), 4)

    result = {"n_docs": n, "dim": 512, "vector_source": "tfidf-svd-512",
              "vectorize_s": vectorize_s,
              "vector_bytes": int(emb.nbytes)}

    # ---- hnswlib HNSW ----
    import hnswlib
    t0 = time.time()
    idx = hnswlib.Index(space="cosine", dim=512)
    idx.init_index(max_elements=n, ef_construction=100, M=16)
    idx.add_items(emb, np.arange(n))
    hnsw_build = round(time.time() - t0, 2)
    idx.set_ef(128)
    times, got = [], []
    for qi in range(len(evals)):
        t0 = time.perf_counter()
        labels, _ = idx.knn_query(qemb[qi], k=10)
        times.append((time.perf_counter() - t0) * 1000)
        got.append([ids[i] for i in labels[0]])
    hnsw_path = Path(args.workdir) / "hnsw.bin"
    hnsw_path.parent.mkdir(parents=True, exist_ok=True)
    idx.save_index(str(hnsw_path))
    result["hnsw"] = {"build_s": hnsw_build, "latency": lat_stats(times),
                      "recall_vs_exact": recall(got),
                      "index_bytes": hnsw_path.stat().st_size,
                      "params": {"M": 16, "ef_construction": 100, "ef": 128}}
    print("hnsw done", result["hnsw"], flush=True)

    # ---- LanceDB IVF_PQ ----
    import lancedb
    wd = Path(args.workdir) / "lance"
    if wd.exists():
        shutil.rmtree(wd)
    db = lancedb.connect(str(wd))
    t0 = time.time()
    data = [{"id": r["id"], "vector": emb[i], "product": r["meta"]["product"],
             "version": r["meta"]["version"], "kind": r["meta"]["kind"],
             "region": r["meta"]["region"], "year": r["meta"]["year"],
             "plant": r["meta"]["plant"]} for i, r in enumerate(rows)]
    tbl = db.create_table("rag", data=data)
    lance_write = round(time.time() - t0, 2)
    t0 = time.time()
    tbl.create_index(metric="cosine", num_partitions=256, num_sub_vectors=64)
    lance_index = round(time.time() - t0, 2)
    lance_bytes = sum(f.stat().st_size for f in wd.rglob("*") if f.is_file())
    entry = {"write_s": lance_write, "index_s": lance_index, "dir_bytes": lance_bytes}
    for nprobe in (8, 32):
        times, got = [], []
        for qi in range(len(evals)):
            t0 = time.perf_counter()
            res = tbl.search(qemb[qi]).nprobes(nprobe).limit(10).to_list()
            times.append((time.perf_counter() - t0) * 1000)
            got.append([r["id"] for r in res])
        entry[f"nprobe_{nprobe}"] = {"latency": lat_stats(times),
                                     "recall_vs_exact": recall(got)}
    result["lancedb_ivfpq"] = entry
    print("lance done", entry, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

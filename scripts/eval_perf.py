"""性能与成本的本地测量（CPU）。

1. 嵌入批量吞吐：bge-small-zh-v1.5 与 bge-m3，节级块（标题前缀），批量 8、32、128，每档两轮，
   首批（预热）不计；块先按长度排序再分批；
2. 存放精度：bge-m3 节级块向量，fp32、fp16、int8 标量量化、二值、乘积量化（8 子段），
   文档级 MRR、每向量字节、总字节；二值与乘积量化另测两级结构（粗筛候选 50/100/200 的金标覆盖、
   在粗筛候选上用 fp32 精确重打分后的 MRR）；
3. 单查询分段时延：20 条问题，查询嵌入（bge-m3）、稠密检索、BM25、重排 20 候选（bge-reranker-base），
   中位数与 P95；
4. 并发梯度：8 条问题，并发 1、2、4，本地四段（嵌入、稠密检索、BM25、重排 20 候选），中位数、P95、总耗时、吞吐。

机器负载会影响全部时延与吞吐，脚本把开始与结束时的负载均值写进结果文件。
用法：python scripts/eval_perf.py --out runs/perf.json [--skip-m3-throughput]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def doc_order(scores, ids):
    out, seen = [], set()
    for i in np.argsort(-scores, kind="stable"):
        if ids[i] not in seen:
            seen.add(ids[i])
            out.append(ids[i])
    return out


def throughput(model, texts, batch, rounds=2):
    """按长度排序后分批；第一批是预热，不计入。返回每轮的块/秒。"""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches = [[texts[i] for i in order[k:k + batch]] for k in range(0, len(order), batch)]
    model.encode(batches[0], batch_size=batch, normalize_embeddings=True)
    out = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        n = 0
        for b in batches[1:]:
            model.encode(b, batch_size=batch, normalize_embeddings=True)
            n += len(b)
        out.append(round(n / (time.perf_counter() - t0), 2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/perf.json")
    ap.add_argument("--skip-m3-throughput", action="store_true")
    args = ap.parse_args()
    res: dict = {"load_start": os.getloadavg(), "cpu_count": os.cpu_count(),
                 "threads": os.environ.get("OMP_NUM_THREADS")}
    docs = load_corpus(ROOT / "data/corpus")
    chunks = [c for d in docs for c in chunk_document(d, "section", title_prefix=True)]
    texts = [c.embed_text for c in chunks]
    ids = [c.doc_id for c in chunks]
    qs = load_evalset(ROOT / "data/eval.jsonl")

    # 1. 批量吞吐
    from sentence_transformers import SentenceTransformer
    res["throughput"] = {}
    small = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    res["throughput"]["bge-small-zh-v1.5"] = {b: throughput(small, texts, b) for b in (8, 32, 128)}
    print("throughput small", res["throughput"]["bge-small-zh-v1.5"], flush=True)
    if not args.skip_m3_throughput:
        m3 = SentenceTransformer("BAAI/bge-m3")
        sample = texts[:384]
        res["throughput"]["bge-m3(384 块)"] = {b: throughput(m3, sample, b, rounds=1) for b in (8, 32, 128)}
        print("throughput m3", res["throughput"]["bge-m3(384 块)"], flush=True)
        del m3

    # 2. 存放精度
    emb = BgeM3Embedder()
    X = emb.dense(texts).astype(np.float32)
    Q = emb.dense([q.q for q in qs]).astype(np.float32)
    dim = X.shape[1]

    def mrr_of(S):
        rs = [first_gold_rank([d in q.gold for d in doc_order(S[:, j], ids)]) for j, q in enumerate(qs)]
        return summarize(rs)

    prec = {}
    prec["fp32"] = (mrr_of(X @ Q.T), 4 * dim)
    prec["fp16"] = (mrr_of(X.astype(np.float16).astype(np.float32) @ Q.T), 2 * dim)
    lo, hi = X.min(0), X.max(0)
    scale = (hi - lo) / 255.0
    Xi = np.round((X - lo) / scale).astype(np.uint8)
    prec["int8"] = (mrr_of((Xi.astype(np.float32) * scale + lo) @ Q.T), dim)
    Xb, Qb = X > 0, Q > 0
    Sb = (Xb[:, None, :] == Qb[None, :, :]).sum(-1).astype(np.float32)          # 汉明相似度
    prec["binary"] = (mrr_of(Sb), dim // 8)
    import faiss
    pq = faiss.IndexPQ(dim, 8, 8, faiss.METRIC_INNER_PRODUCT)
    pq.train(X)
    pq.add(X)
    D, I = pq.search(Q, len(X))
    Spq = np.full((len(X), len(qs)), -1e9, dtype=np.float32)
    for j in range(len(qs)):
        Spq[I[j], j] = D[j]
    prec["pq_m8"] = (mrr_of(Spq), 8)
    res["precision"] = {k: {"MRR": v[0]["MRR"], "R@1": v[0]["R@1"], "bytes_per_vector": v[1],
                            "total_bytes": v[1] * len(X)} for k, v in prec.items()}
    print("precision", json.dumps(res["precision"]), flush=True)
    # 两级结构：粗筛候选（块级）上用 fp32 精确重打分
    S32 = X @ Q.T
    two = {}
    for name, S in (("binary", Sb), ("pq_m8", Spq)):
        for n_cand in (50, 100, 200):
            cover, ranks = 0, []
            for j, q in enumerate(qs):
                cand = np.argsort(-S[:, j], kind="stable")[:n_cand]
                cover += any(ids[i] in q.gold for i in cand)
                sub = S32[cand, j]
                order = [ids[cand[i]] for i in np.argsort(-sub, kind="stable")]
                seen, dl = set(), []
                for d in order:
                    if d not in seen:
                        seen.add(d)
                        dl.append(d)
                ranks.append(first_gold_rank([d in q.gold for d in dl]))
            two[f"{name}/{n_cand}"] = {"coverage": round(cover / len(qs), 3), "rescored_MRR": summarize(ranks)["MRR"]}
    res["two_stage"] = two
    print("two_stage", json.dumps(two), flush=True)

    # 3. 单查询分段时延
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("BAAI/bge-reranker-base")
    bm = BM25Index(texts)
    m3model = emb.model
    seg = {"query_embed": [], "dense": [], "bm25": [], "rerank20": []}

    def pipeline(q, record=True):
        t = time.perf_counter(); v = m3model.encode([q], batch_size=1, max_length=512)["dense_vecs"][0]; t1 = time.perf_counter()
        s = X @ v.astype(np.float32); top = np.argsort(-s)[:20]; t2 = time.perf_counter()
        bm.search(q, 20); t3 = time.perf_counter()
        reranker.predict([(q, chunks[i].text) for i in top], batch_size=20); t4 = time.perf_counter()
        if record:
            seg["query_embed"].append((t1 - t) * 1000); seg["dense"].append((t2 - t1) * 1000)
            seg["bm25"].append((t3 - t2) * 1000); seg["rerank20"].append((t4 - t3) * 1000)
        return t4 - t
    pipeline("预热", record=False)
    for q in qs[:20]:
        pipeline(q.q)
    res["segments_ms"] = {k: {"median": round(statistics.median(v), 2), "p95": round(pct(v, 0.95), 2)} for k, v in seg.items()}
    print("segments", json.dumps(res["segments_ms"]), flush=True)

    # 4. 并发梯度
    conc = {}
    sample = [q.q for q in qs[20:28]]
    for c in (1, 2, 4):
        lat = []
        t0 = time.perf_counter()
        with ThreadPoolExecutor(c) as ex:
            for d in ex.map(lambda q: pipeline(q, record=False), sample):
                lat.append(d * 1000)
        total = time.perf_counter() - t0
        conc[c] = {"median_ms": round(statistics.median(lat)), "p95_ms": round(pct(lat, 0.95)),
                   "total_s": round(total, 1), "throughput_qps": round(len(sample) / total, 2)}
        print("concurrency", c, conc[c], flush=True)
    res["concurrency"] = conc
    res["load_end"] = os.getloadavg()
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

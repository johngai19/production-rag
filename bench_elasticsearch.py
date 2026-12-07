#!/usr/bin/env python3
"""第 6 章 Elasticsearch 一路实测：BM25、稠密 knn 与混合对照。

单节点 Elasticsearch（security 关闭），240 篇语料整篇一块，120 条评估
问题，口径与 bench_hybrid 相同（R@1、R@5、MRR，按 fact/fault/version
分组）。content 字段用 standard 分析器与自定义 BM25 similarity
（k1=1.5、b=0.75）；稠密一路把 bge-m3 向量存入 dense_vector 字段走
knn；混合给两条结果：服务端 RRF retriever（取前 10 名，只算 R@1 与
MRR）与客户端加权分数融合（w=0.5，最小最大归一化）。另做过滤走查：
product、version 的 keyword 字段上四类条件的计数与真值对照，以及
knn 带 filter（前置过滤）时返回结果的合规检查。

用法：python bench_elasticsearch.py --corpus corpus --eval eval.jsonl \
        --out runs/elasticsearch-bench.json
环境变量 ES_URL 默认 http://127.0.0.1:9200。
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def metrics(ranked, gold):
    gs = set(gold)
    out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = len(gs & set(ranked[:kk])) / len(gs)
    out["MRR"] = next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gs), 0.0)
    return out


def agg(records, key):
    out = {}
    for scope in ("all", "fact", "fault", "version"):
        rows = [r[key] for r in records if scope == "all" or r["type"] == scope]
        out[scope] = {k: round(float(np.mean([x[k] for x in rows])), 4)
                      for k in ("R@1", "R@5", "R@10", "MRR")}
    return out


def doc_meta(text):
    m = re.search(r"(HY-[A-Z]\d+[A-Z]?)", text)
    v = re.search(r"版本：(V[\d.]+)", text)
    return (m.group(1) if m else "?", v.group(1) if v else "?")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--emb-cache", default="",
                    help="预计算向量目录（含 doc_emb.npy、query_emb.npy、doc_ids.json），"
                         "给出时不再加载嵌入模型")
    ap.add_argument("--out", default="runs/elasticsearch-bench.json")
    args = ap.parse_args()

    from elasticsearch import Elasticsearch, helpers

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    metas = {d: doc_meta(docs[d]) for d in doc_ids}
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

    if args.emb_cache:
        cache = Path(args.emb_cache)
        cached_ids = json.loads((cache / "doc_ids.json").read_text(encoding="utf-8"))
        assert cached_ids == doc_ids, "emb cache doc order mismatch"
        c_emb = np.load(cache / "doc_emb.npy")
        q_emb = np.load(cache / "query_emb.npy")
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(args.model)
        c_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                             show_progress_bar=False)
    dim = int(c_emb.shape[1])

    es = Elasticsearch(os.environ.get("ES_URL", "http://127.0.0.1:9200"))
    info = es.info()
    index = "device-kb"
    if es.indices.exists(index=index):
        es.indices.delete(index=index)
    es.indices.create(index=index, body={
        "settings": {"index": {"similarity": {
            "kb_bm25": {"type": "BM25", "k1": 1.5, "b": 0.75}},
            "number_of_shards": 1, "number_of_replicas": 0}},
        "mappings": {"properties": {
            "content": {"type": "text", "analyzer": "standard", "similarity": "kb_bm25"},
            "product": {"type": "keyword"},
            "version": {"type": "keyword"},
            "embedding": {"type": "dense_vector", "dims": dim,
                          "index": True, "similarity": "cosine"}}}})

    actions = [{"_index": index, "_id": d,
                "_source": {"content": docs[d], "product": metas[d][0],
                            "version": metas[d][1],
                            "embedding": c_emb[i].tolist()}}
               for i, d in enumerate(doc_ids)]
    helpers.bulk(es, actions)
    es.indices.refresh(index=index)
    count = es.count(index=index)["count"]

    def bm25_ranking(q, size=100):
        r = es.search(index=index, body={"size": size, "query": {
            "match": {"content": q}}})
        return [(h["_id"], h["_score"]) for h in r["hits"]["hits"]]

    def knn_ranking(qv, size=100, filter_q=None):
        body = {"size": size, "knn": {"field": "embedding", "query_vector": qv.tolist(),
                                       "k": size, "num_candidates": 240}}
        if filter_q:
            body["knn"]["filter"] = filter_q
        r = es.search(index=index, body=body)
        return [(h["_id"], h["_score"]) for h in r["hits"]["hits"]]

    records = []
    for qi, e in enumerate(evals):
        b = bm25_ranking(e["q"])
        k = knn_ranking(q_emb[qi])
        b_map = dict(b)
        k_map = dict(k)
        def norm(m):
            if not m:
                return {}
            lo, hi = min(m.values()), max(m.values())
            return {d: (v - lo) / (hi - lo + 1e-12) for d, v in m.items()}
        nb, nk = norm(b_map), norm(k_map)
        fused = {d: 0.5 * nk.get(d, 0.0) + 0.5 * nb.get(d, 0.0)
                 for d in sorted(set(nb) | set(nk))}
        f_rank = [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]
        rec = {"qid": e["qid"], "type": e["type"],
               "bm25": metrics([d for d, _ in b], e["gold"]),
               "knn": metrics([d for d, _ in k], e["gold"]),
               "weighted_fusion": metrics(f_rank, e["gold"])}
        # 服务端 RRF retriever（前 10 名）
        try:
            r = es.search(index=index, body={
                "size": 10,
                "retriever": {"rrf": {"retrievers": [
                    {"standard": {"query": {"match": {"content": e["q"]}}}},
                    {"knn": {"field": "embedding", "query_vector": q_emb[qi].tolist(),
                             "k": 50, "num_candidates": 240}}],
                    "rank_window_size": 50, "rank_constant": 60}}})
            rrf_rank = [h["_id"] for h in r["hits"]["hits"]]
            rec["rrf_server"] = metrics(rrf_rank, e["gold"])
        except Exception as ex:  # 记录不可用原因，不中断其余测量
            rec["rrf_server_error"] = str(ex)[:200]
        records.append(rec)

    result = {"es_version": info["version"]["number"], "n_docs": count, "dim": dim,
              "analyzer": "standard", "bm25_params": {"k1": 1.5, "b": 0.75},
              "bm25": agg(records, "bm25"), "knn": agg(records, "knn"),
              "weighted_fusion": agg(records, "weighted_fusion")}
    if all("rrf_server" in r for r in records):
        result["rrf_server"] = agg(records, "rrf_server")
    else:
        errs = [r.get("rrf_server_error") for r in records if "rrf_server_error" in r]
        result["rrf_server_error"] = errs[0] if errs else "partial"

    # 过滤走查：四类条件计数（match_all + filter 子句统计命中数）
    some_product = sorted({m[0] for m in metas.values()})[1]
    conds = {
        "product_eq": ({"term": {"product": some_product}},
                       sum(1 for m in metas.values() if m[0] == some_product)),
        "version_eq": ({"term": {"version": "V3.0"}},
                       sum(1 for m in metas.values() if m[1] == "V3.0")),
        "combo": ({"bool": {"filter": [{"term": {"product": some_product}},
                                        {"term": {"version": "V3.0"}}]}},
                  sum(1 for m in metas.values() if m[0] == some_product and m[1] == "V3.0")),
        "in_set": ({"terms": {"version": ["V2.1", "V3.0"]}},
                   sum(1 for m in metas.values() if m[1] in ("V2.1", "V3.0"))),
    }
    walk = {}
    for name, (fq, truth) in conds.items():
        r = es.search(index=index, body={"size": 0, "query": {
            "bool": {"filter": [fq]}}})
        walk[name] = {"es_count": r["hits"]["total"]["value"], "truth": truth}
    # knn 前置过滤合规：过滤后返回的文档必须全部满足条件
    fk = knn_ranking(q_emb[0], size=50,
                     filter_q={"term": {"product": some_product}})
    walk["knn_prefilter_all_match"] = all(metas[d][0] == some_product for d, _ in fk)
    walk["knn_prefilter_returned"] = len(fk)
    result["filter_walkthrough"] = walk

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

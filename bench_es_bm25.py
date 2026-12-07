#!/usr/bin/env python3
"""第 6 章 ES 实测的 BM25 部分（无需嵌入模型）：单节点 Elasticsearch 上
的 BM25 检索与过滤走查，与 bench_hybrid 的 rank-bm25 结果同口径对照。
稠密 knn 与混合部分见 bench_elasticsearch.py（需预计算的 bge-m3 向量）。
用法：python bench_es_bm25.py --corpus corpus --eval eval.jsonl \
        --out runs/elasticsearch-bm25.json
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


def doc_meta(text):
    m = re.search(r"(HY-[A-Z]\d+[A-Z]?)", text)
    v = re.search(r"版本：(V[\d.]+)", text)
    return (m.group(1) if m else "?", v.group(1) if v else "?")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/elasticsearch-bm25.json")
    args = ap.parse_args()

    from elasticsearch import Elasticsearch, helpers

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    metas = {d: doc_meta(docs[d]) for d in doc_ids}
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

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
            "version": {"type": "keyword"}}}})

    actions = [{"_index": index, "_id": d,
                "_source": {"content": docs[d], "product": metas[d][0],
                            "version": metas[d][1]}} for d in doc_ids]
    helpers.bulk(es, actions)
    es.indices.refresh(index=index)

    records = []
    for e in evals:
        r = es.search(index=index, body={"size": 100, "query": {
            "match": {"content": e["q"]}}})
        ranked = [h["_id"] for h in r["hits"]["hits"]]
        records.append({"qid": e["qid"], "type": e["type"], "m": metrics(ranked, e["gold"])})

    def agg(scope):
        rows = [r["m"] for r in records if scope == "all" or r["type"] == scope]
        return {k: round(float(np.mean([x[k] for x in rows])), 4)
                for k in ("R@1", "R@5", "R@10", "MRR")}
    result = {"es_version": info["version"]["number"], "n_docs": len(doc_ids),
              "analyzer": "standard", "bm25_params": {"k1": 1.5, "b": 0.75},
              "bm25": {s: agg(s) for s in ("all", "fact", "fault", "version")}}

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
        r = es.search(index=index, body={"size": 0, "query": {"bool": {"filter": [fq]}}})
        walk[name] = {"es_count": r["hits"]["total"]["value"], "truth": truth}
    result["filter_walkthrough"] = walk

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

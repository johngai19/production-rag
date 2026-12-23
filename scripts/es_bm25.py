"""Elasticsearch 服务端 BM25 与过滤对照（单节点，贯穿语料 240 篇整篇成块）。

1. 原样提交旧版索引定义（ik_max_word 分词器），记录结果；
2. 用 analysis-smartcn 中文分析器建索引，BM25 k1=1.5、b=0.75，product/version/kind 为 keyword；
3. 120 条问题的 R@1/R@5/MRR（按问题类型拆分），并与内存中的 BM25 实现比较；
4. 四种过滤条件的计数。

前置：docker 中运行 elasticsearch:9.6.0（安全功能关闭、单节点），并安装 analysis-smartcn 插件。
用法：python scripts/es_bm25.py --url http://127.0.0.1:19200
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OLD_DEF = {
    "settings": {"index": {"similarity": {"kb_bm25": {"type": "BM25", "k1": 1.5, "b": 0.75}}},
                 "analysis": {"analyzer": {"kb_analyzer": {"tokenizer": "ik_max_word", "filter": ["lowercase"]}}}},
    "mappings": {"properties": {"content": {"type": "text", "analyzer": "kb_analyzer", "similarity": "kb_bm25"},
                                "product": {"type": "keyword"}, "version": {"type": "keyword"}}},
}
NEW_DEF = {
    "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0,
                           "similarity": {"kb_bm25": {"type": "BM25", "k1": 1.5, "b": 0.75}}},
                 "analysis": {"analyzer": {"kb_analyzer": {"type": "custom", "tokenizer": "smartcn_tokenizer",
                                                           "filter": ["lowercase"]}}}},
    "mappings": {"properties": {"content": {"type": "text", "analyzer": "kb_analyzer", "similarity": "kb_bm25"},
                                "doc_id": {"type": "keyword"}, "product": {"type": "keyword"},
                                "version": {"type": "keyword"}, "kind": {"type": "keyword"}}},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:19200")
    args = ap.parse_args()
    c = httpx.Client(base_url=args.url, timeout=60)
    out = {"version": c.get("/").json()["version"]["number"]}
    c.delete("/device-kb-old")
    r = c.put("/device-kb-old", json=OLD_DEF)
    out["old_definition"] = {"status": r.status_code, "error": r.json().get("error", {}).get("reason")}
    print("旧索引定义：", out["old_definition"], flush=True)
    c.delete("/device-kb")
    r = c.put("/device-kb", json=NEW_DEF)
    assert r.status_code == 200, r.text
    docs = load_corpus(ROOT / "data/corpus")
    lines = []
    for d in docs:
        lines.append(json.dumps({"index": {"_index": "device-kb", "_id": d.doc_id}}))
        lines.append(json.dumps({"content": d.text, "doc_id": d.doc_id, "product": d.model,
                                 "version": d.version, "kind": d.doc_type}, ensure_ascii=False))
    r = c.post("/_bulk?refresh=true", content="\n".join(lines) + "\n", headers={"Content-Type": "application/x-ndjson"})
    assert not r.json()["errors"]
    qs = load_evalset(ROOT / "data/eval.jsonl")
    ranks, g = [], defaultdict(list)
    for q in qs:
        hits = c.post("/device-kb/_search", json={"size": 100, "query": {"match": {"content": q.q}},
                                                  "sort": ["_score", {"doc_id": "asc"}]}).json()["hits"]["hits"]
        r1 = first_gold_rank([h["_id"] in q.gold for h in hits])
        ranks.append(r1)
        g[q.type].append(r1)
    out["bm25"] = {"all": summarize(ranks), **{t: summarize(v) for t, v in g.items()}}
    print("ES BM25：", json.dumps(out["bm25"], ensure_ascii=False), flush=True)
    an = c.post("/device-kb/_analyze", json={"analyzer": "kb_analyzer", "text": "HY-B350 的法兰螺栓紧固扭矩应为多少？"}).json()
    out["analyze"] = [t["token"] for t in an["tokens"]]
    print("分词：", out["analyze"], flush=True)
    filters = {
        "product=HY-K55": {"term": {"product": "HY-K55"}},
        "version=V3.0": {"term": {"version": "V3.0"}},
        "product=HY-K55 且 version=V3.0": {"bool": {"filter": [{"term": {"product": "HY-K55"}}, {"term": {"version": "V3.0"}}]}},
        "kind∈{manual}": {"terms": {"kind": ["manual"]}},
    }
    out["filter_counts"] = {k: c.post("/device-kb/_count", json={"query": v}).json()["count"] for k, v in filters.items()}
    truth = {"product=HY-K55": sum(d.model == "HY-K55" for d in docs),
             "version=V3.0": sum(d.version == "V3.0" for d in docs),
             "product=HY-K55 且 version=V3.0": sum(d.model == "HY-K55" and d.version == "V3.0" for d in docs),
             "kind∈{manual}": sum(d.doc_type == "manual" for d in docs)}
    out["filter_truth"] = truth
    print("过滤计数：", out["filter_counts"], "真值：", truth, flush=True)
    r = c.post("/device-kb/_search", json={"retriever": {"rrf": {"retrievers": [
        {"standard": {"query": {"match": {"content": "HY-B350 法兰螺栓"}}}},
        {"standard": {"query": {"match": {"content": "法兰螺栓 扭矩"}}}}], "rank_window_size": 50}}})
    out["rrf_retriever"] = {"status": r.status_code, "error": r.json().get("error", {}).get("reason") if r.status_code != 200 else None}
    print("rrf 检索器：", out["rrf_retriever"], flush=True)
    Path("runs/es_bm25.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

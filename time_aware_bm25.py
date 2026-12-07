#!/usr/bin/env python3
"""第 6 章时间感知排序的 BM25 部分（无需嵌入模型）：由 facts.jsonl 的
54 个同产品同条目双版本组构造「现行版本」问题（金标为 V3.0 版文档），
比较 BM25 单路、时效加成（按版本序给分数加成）与时效过滤（只保留每组
最新版本）的 top1 命中率；时效过滤同时在原评估集的 fact/version/
fault 分组上复测副作用。稠密与稀疏一路的同口径对照见
hybrid_extensions.py。
用法：python time_aware_bm25.py --corpus corpus --eval eval.jsonl \
        --facts corpus/facts.jsonl --out runs/time-aware-bm25.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def rank_from_scores(scores, doc_ids):
    return [doc_ids[i] for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")]


def r1_mrr(ranked, gold):
    gs = set(gold)
    return (1.0 if ranked and ranked[0] in gs else 0.0,
            next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gs), 0.0))


def agg(pairs):
    if not pairs:
        return {"R@1": 0.0, "MRR": 0.0, "n": 0}
    return {"R@1": round(float(np.mean([p[0] for p in pairs])), 4),
            "MRR": round(float(np.mean([p[1] for p in pairs])), 4), "n": len(pairs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--facts", default="corpus/facts.jsonl")
    ap.add_argument("--out", default="runs/time-aware-bm25.json")
    args = ap.parse_args()

    import jieba
    from rank_bm25 import BM25Okapi

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

    def tok_jieba(s):
        return [t for t in jieba.lcut(s.lower()) if t.strip()]

    bm = BM25Okapi([tok_jieba(t) for t in texts], k1=1.5, b=0.75)

    facts = [json.loads(x) for x in Path(args.facts).read_text(encoding="utf-8").splitlines()]
    groups = defaultdict(list)
    for f in facts:
        if "version" in f:
            groups[(f["product"], f["kind"], f["item"])].append(f)
    ver_order = {"V2.1": 1, "V3.0": 2, "V3.1": 3, "V4.0": 4}
    latest_of_group = {}
    current_queries = []
    for key, fs in groups.items():
        if len({f["version"] for f in fs}) < 2:
            continue
        latest = max(fs, key=lambda f: ver_order[f["version"]])
        latest_of_group[key] = latest["doc_id"]
        item_word = "周期" if fs[0]["kind"] == "maint" else "标准"
        current_queries.append((f"CUR-{len(current_queries):02d}",
                                f"{key[0]} 的{key[2]}现行版本{item_word}是多少？",
                                [latest["doc_id"]], key))
    doc_group = {}
    doc_version_rank = {}
    for f in facts:
        if "version" in f:
            doc_group[f["doc_id"]] = (f["product"], f["kind"], f["item"])
            doc_version_rank[f["doc_id"]] = ver_order[f["version"]] / 4.0

    def bm25_scores(q):
        return bm.get_scores(tok_jieba(q))

    out = {"n_current_queries": len(current_queries)}
    base, bonus, filt = [], [], []
    for qid, q, gold, key in current_queries:
        sc = bm25_scores(q)
        smap = {doc_ids[i]: float(sc[i]) for i in range(len(doc_ids))}
        base.append(r1_mrr(rank_from_scores(sc, doc_ids), gold))
        for lam, acc in ((0.1, None),):
            pass
        boosted = {}
        for d, s in smap.items():
            boosted[d] = s
        # 时效加成按 BM25 分数尺度：加成量取查询最高分的比例
        hi = max(smap.values())
        for lam in (0.1, 0.3):
            bb = {d: s + lam * hi * doc_version_rank.get(d, 0.0) for d, s in smap.items()}
            r = [d for d, _ in sorted(bb.items(), key=lambda kv: (-kv[1], kv[0]))]
            bonus.append((lam, r1_mrr(r, gold)))
        cand = {d: s for d, s in smap.items()
                if doc_group.get(d) != key or d == latest_of_group[key]}
        r = [d for d, _ in sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))]
        filt.append(r1_mrr(r, gold))
    out["bm25_current"] = agg(base)
    for lam in (0.1, 0.3):
        out[f"bm25_recency_bonus_{lam}"] = agg([p for l, p in bonus if l == lam])
    out["bm25_validity_filter"] = agg(filt)

    # 副作用：时效过滤施加到原评估集
    side = {"fact": [], "fault": [], "version": []}
    side_base = {"fact": [], "fault": [], "version": []}
    for e in evals:
        sc = bm25_scores(e["q"])
        r0 = rank_from_scores(sc, doc_ids)
        side_base[e["type"]].append(r1_mrr(r0, e["gold"]))
        smap = {doc_ids[i]: float(sc[i]) for i in range(len(doc_ids))}
        cand = {d: s for d, s in smap.items()
                if doc_group.get(d) is None or d == latest_of_group[doc_group[d]]}
        r = [d for d, _ in sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))]
        side[e["type"]].append(r1_mrr(r, e["gold"]))
    out["validity_filter_side_effects"] = {k: agg(v) for k, v in side.items()}
    out["bm25_baseline_by_type"] = {k: agg(v) for k, v in side_base.items()}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

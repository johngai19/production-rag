#!/usr/bin/env python3
"""第 6 章融合失败归因：逐条问题记录三路名次与融合名次，按类型归因。

对 120 条评估问题计算稠密（bge-m3）、BM25（jieba）、bge-m3 稀疏三路
的完整排序与加权分数融合（w=0.5、最小最大归一化）、RRF（稠密+稀疏）
排序，逐条记录金标在每一路的名次与融合首位文档，并按下述类别归因：

- fused_fail_both_weak：融合首位错误，且两路单路首位均错误
- fused_fail_demotion：一路单路首位正确，融合后金标跌出首位
- fused_fail_tie：融合首位与金标总分并列，靠并列规则分出胜负
- 竞争者关系另行标注：与金标同型号不同版本 / 同型号同版本不同条目 /
  不同型号，取自文档标题与版本行。

用法：python fusion_attribution.py --corpus corpus --eval eval.jsonl \
        --out runs/fusion-attribution.json
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def rank_from_scores(scores, doc_ids):
    return [doc_ids[i] for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")]


def rrf(rankings, k=60):
    from collections import defaultdict as dd
    s = dd(float)
    for ranking in rankings:
        for i, d in enumerate(ranking):
            s[d] += 1.0 / (k + i + 1)
    return [d for d, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))]


def weighted_fusion(a, b, w=0.5):
    def norm(m):
        lo, hi = min(m.values()), max(m.values())
        return {k: (v - lo) / (hi - lo + 1e-12) for k, v in m.items()}
    na, nb = norm(a), norm(b)
    fused = {d: w * na.get(d, 0.0) + (1 - w) * nb.get(d, 0.0)
             for d in sorted(set(na) | set(nb))}
    return fused


def doc_meta(text):
    m = re.search(r"(HY-[A-Z]\d+[A-Z]?)", text)
    v = re.search(r"版本：(V[\d.]+)", text)
    return (m.group(1) if m else "?", v.group(1) if v else "?")


def relation(gold_meta, other_meta):
    if gold_meta[0] == other_meta[0] and gold_meta[1] != other_meta[1]:
        return "same_product_diff_version"
    if gold_meta[0] == other_meta[0] and gold_meta[1] == other_meta[1]:
        return "same_product_same_version"
    return "diff_product"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/fusion-attribution.json")
    args = ap.parse_args()

    import jieba
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    metas = {d: doc_meta(docs[d]) for d in doc_ids}
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

    model = SentenceTransformer(args.model)
    c_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                         show_progress_bar=False)
    dense_scores = c_emb @ q_emb.T

    def tok_jieba(s):
        return [t for t in jieba.lcut(s.lower()) if t.strip()]

    bm = BM25Okapi([tok_jieba(t) for t in texts], k1=1.5, b=0.75)

    from FlagEmbedding import BGEM3FlagModel
    fm = BGEM3FlagModel(args.model, use_fp16=False)
    doc_enc = fm.encode(texts, batch_size=32, max_length=512, return_dense=False,
                        return_sparse=True, return_colbert_vecs=False)
    q_enc = fm.encode([e["q"] for e in evals], batch_size=32, max_length=512,
                      return_dense=False, return_sparse=True, return_colbert_vecs=False)

    records = []
    for qi, e in enumerate(evals):
        gold = e["gold"][0]
        d_rank = rank_from_scores(dense_scores[:, qi], doc_ids)
        b_scores = bm.get_scores(tok_jieba(e["q"]))
        b_rank = rank_from_scores(b_scores, doc_ids)
        s_scores = np.array([fm.compute_lexical_matching_score(
            doc_enc["lexical_weights"][i], q_enc["lexical_weights"][qi])
            for i in range(len(doc_ids))])
        s_rank = rank_from_scores(s_scores, doc_ids)
        d_map = {doc_ids[i]: float(dense_scores[i, qi]) for i in range(len(doc_ids))}
        b_map = {doc_ids[i]: float(b_scores[i]) for i in range(len(doc_ids))}
        fused = weighted_fusion(d_map, b_map, 0.5)
        f_rank = [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]
        r_rank = rrf([d_rank, s_rank], 60)

        def rank_of(r, d):
            return r.index(d) + 1

        # 各权重档位下融合首位是否正确（供权重漂移分析离线重采样）
        w_correct = {}
        for w10 in range(0, 11):
            fw = weighted_fusion(d_map, b_map, w10 / 10.0)
            top = max(fw.items(), key=lambda kv: (kv[1],))
            best = max(fw.values())
            tops = [d for d, v in fw.items() if abs(v - best) < 1e-12]
            w_correct[str(w10 / 10.0)] = (sorted(tops)[0] == gold)
        rec = {"qid": e["qid"], "type": e["type"], "gold": gold,
               "fused_w_correct": w_correct,
               "dense_rank": rank_of(d_rank, gold), "bm25_rank": rank_of(b_rank, gold),
               "sparse_rank": rank_of(s_rank, gold), "fused_rank": rank_of(f_rank, gold),
               "rrf_ds_rank": rank_of(r_rank, gold),
               "fused_top1": f_rank[0], "dense_top1": d_rank[0],
               "bm25_top1": b_rank[0], "sparse_top1": s_rank[0],
               "fused_top1_relation": relation(metas[gold], metas[f_rank[0]]),
               "fused_margin": round(fused[f_rank[0]] - fused[gold], 6)}
        # 融合失败归因
        if f_rank[0] != gold:
            if abs(fused[f_rank[0]] - fused[gold]) < 1e-9:
                rec["fused_fail_category"] = "tie"
            elif d_rank[0] == gold or b_rank[0] == gold:
                rec["fused_fail_category"] = "demotion"
            else:
                rec["fused_fail_category"] = "both_weak"
        records.append(rec)

    def summarize(key_filter, category_key=None):
        rows = [r for r in records if key_filter(r)]
        return len(rows)

    summary = {}
    for scope in ("all", "fact", "fault", "version"):
        rows = [r for r in records if scope == "all" or r["type"] == scope]
        fused_fails = [r for r in rows if r["fused_top1"] != r["gold"]]
        summary[scope] = {
            "n": len(rows),
            "dense_top1_wrong": sum(1 for r in rows if r["dense_top1"] != r["gold"]),
            "bm25_top1_wrong": sum(1 for r in rows if r["bm25_top1"] != r["gold"]),
            "sparse_top1_wrong": sum(1 for r in rows if r["sparse_top1"] != r["gold"]),
            "fused_top1_wrong": len(fused_fails),
            "fused_fail_categories": dict(Counter(
                r.get("fused_fail_category", "?") for r in fused_fails)),
            "fused_fail_relations": dict(Counter(
                r["fused_top1_relation"] for r in fused_fails)),
            "fused_fail_gold_best_single_rank": dict(Counter(
                str(min(r["dense_rank"], r["bm25_rank"])) for r in fused_fails)),
            "dense_fail_relations": dict(Counter(
                relation(metas[r["gold"]], metas[r["dense_top1"]])
                for r in rows if r["dense_top1"] != r["gold"])),
            "bm25_fail_relations": dict(Counter(
                relation(metas[r["gold"]], metas[r["bm25_top1"]])
                for r in rows if r["bm25_top1"] != r["gold"])),
            "sparse_fail_relations": dict(Counter(
                relation(metas[r["gold"]], metas[r["sparse_top1"]])
                for r in rows if r["sparse_top1"] != r["gold"])),
            "rrf_ds_demotes_sparse": sum(
                1 for r in rows if r["sparse_top1"] == r["gold"] and r["rrf_ds_rank"] > 1),
            "both_routes_top1_wrong": sum(
                1 for r in rows if r["dense_top1"] != r["gold"] and r["bm25_top1"] != r["gold"]),
            "routes_disagree_top1": sum(
                1 for r in rows if r["dense_top1"] != r["bm25_top1"]),
        }
    out = {"n_queries": len(records), "summary": summary, "records": records}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

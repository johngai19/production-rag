#!/usr/bin/env python3
"""第 6 章合并实验（一次编码产出三份结果，避免在共享主机上重复编码）：

1. runs/fusion-attribution.json — fusion_attribution.py 的全部内容
   （三路名次、加权融合逐条归因、逐权重档正确性）。
2. runs/hybrid-extensions.json — hybrid_extensions.py 的全部内容
   （噪声子集、稀疏索引体量与延迟、时间感知排序）。
3. emb-cache/ — bge-m3 稠密向量缓存（doc_emb.npy、query_emb.npy、
   doc_ids.json），供 Elasticsearch 对照复用。
用法：python ch06_combined.py --corpus corpus --eval eval.jsonl \
        --facts corpus/facts.jsonl
"""
import argparse
import json
import pickle
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def rank_from_scores(scores, doc_ids):
    return [doc_ids[i] for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")]


def rrf(rankings, k=60):
    s = defaultdict(float)
    for ranking in rankings:
        for i, d in enumerate(ranking):
            s[d] += 1.0 / (k + i + 1)
    return [d for d, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))]


def weighted_fusion(a, b, w=0.5):
    def norm(m):
        lo, hi = min(m.values()), max(m.values())
        return {k: (v - lo) / (hi - lo + 1e-12) for k, v in m.items()}
    na, nb = norm(a), norm(b)
    return {d: w * na.get(d, 0.0) + (1 - w) * nb.get(d, 0.0)
            for d in sorted(set(na) | set(nb))}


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


DOMAIN_WORDS = ["油气分离滤芯", "空气滤芯", "润滑油", "冷却液", "皮带张紧",
                "绝缘电阻", "地脚螺栓", "端盖螺栓", "联轴器螺栓", "法兰螺栓",
                "排气温度", "启动电流", "振动值", "油压", "通讯中断",
                "压力带", "储气罐", "终端电阻", "屏蔽层", "肥皂水检漏",
                "进气阀", "排气阀", "安全阀", "压力开关", "温度传感器",
                "油位计", "干燥机", "储气罐排水", "联轴器", "轴承座"]

SYNONYMS = [("应如何处理", "怎么办"), ("如何处理", "怎么处理"),
            ("更换周期", "多久换一次"), ("的周期是多少", "多久一次"),
            ("是多少", "是多少啊"), ("检查", "看一下"), ("故障", "毛病")]
HOMOPHONES = {"期": "其", "检": "捡", "测": "侧", "压": "押", "漏": "陋", "值": "直"}


def make_noisy(q, kind):
    if kind == "synonym":
        out = q
        for a, b in SYNONYMS:
            out = out.replace(a, b)
        return out
    if kind == "typo":
        out, n = [], 0
        for ch in q:
            if ch in HOMOPHONES and n < 2:
                out.append(HOMOPHONES[ch]); n += 1
            else:
                out.append(ch)
        return "".join(out)
    if kind == "id_noise":
        out = re.sub(r"(HY-[A-Z])(\d)", r"\1 \2", q)
        out = out.replace("-", "")
        out = re.sub(r"V(\d)\.(\d) 版", r"v\1\2版", out)
        out = re.sub(r"V(\d)\.(\d)", r"\1.\2版", out)
        return out
    return q


def r1_mrr(ranked, gold):
    gs = set(gold)
    return (1.0 if ranked and ranked[0] in gs else 0.0,
            next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gs), 0.0))


def agg_r1_mrr(pairs):
    if not pairs:
        return {"R@1": 0.0, "MRR": 0.0, "n": 0}
    return {"R@1": round(float(np.mean([p[0] for p in pairs])), 4),
            "MRR": round(float(np.mean([p[1] for p in pairs])), 4), "n": len(pairs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--facts", default="corpus/facts.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    args = ap.parse_args()

    import jieba
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from FlagEmbedding import BGEM3FlagModel

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    metas = {d: doc_meta(docs[d]) for d in doc_ids}
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

    t0 = time.time()
    model = SentenceTransformer(args.model)
    c_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                         show_progress_bar=False)
    dense_scores = c_emb @ q_emb.T
    print(f"dense encode done {time.time() - t0:.0f}s", flush=True)

    out = Path("emb-cache")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "doc_emb.npy", c_emb)
    np.save(out / "query_emb.npy", q_emb)
    (out / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
    print("emb cache saved", flush=True)

    def tok_jieba(s):
        return [t for t in jieba.lcut(s.lower()) if t.strip()]

    def tok_char(s):
        return re.findall(r"[a-zA-Z0-9]+|[一-鿿]", s.lower())

    tok_dict = jieba.Tokenizer()
    for w in DOMAIN_WORDS:
        tok_dict.add_word(w)

    def tok_dict_fn(s):
        return [t for t in tok_dict.lcut(s.lower()) if t.strip()]

    bm = BM25Okapi([tok_jieba(t) for t in texts], k1=1.5, b=0.75)
    tokenizers = {"char": tok_char, "jieba": tok_jieba, "jieba_dict": tok_dict_fn}
    bm25s = {name: BM25Okapi([tok(t) for t in texts], k1=1.5, b=0.75)
             for name, tok in tokenizers.items()}

    t0 = time.time()
    fm = BGEM3FlagModel(args.model, use_fp16=False)
    doc_enc = fm.encode(texts, batch_size=32, max_length=512, return_dense=False,
                        return_sparse=True, return_colbert_vecs=False)
    q_enc = fm.encode([e["q"] for e in evals], batch_size=32, max_length=512,
                      return_dense=False, return_sparse=True, return_colbert_vecs=False)
    doc_sparse = doc_enc["lexical_weights"]
    q_sparse = q_enc["lexical_weights"]
    print(f"sparse encode done {time.time() - t0:.0f}s", flush=True)

    def sparse_rank(qw):
        scores = np.array([fm.compute_lexical_matching_score(doc_sparse[i], qw)
                           for i in range(len(doc_ids))])
        return rank_from_scores(scores, doc_ids), scores

    # ---------- 1. 融合归因 ----------
    records = []
    for qi, e in enumerate(evals):
        gold = e["gold"][0]
        d_rank = rank_from_scores(dense_scores[:, qi], doc_ids)
        b_scores = bm.get_scores(tok_jieba(e["q"]))
        b_rank = rank_from_scores(b_scores, doc_ids)
        s_rank, _ = sparse_rank(q_sparse[qi])
        d_map = {doc_ids[i]: float(dense_scores[i, qi]) for i in range(len(doc_ids))}
        b_map = {doc_ids[i]: float(b_scores[i]) for i in range(len(doc_ids))}
        fused = weighted_fusion(d_map, b_map, 0.5)
        f_rank = [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]
        r_rank = rrf([d_rank, s_rank], 60)
        w_correct = {}
        for w10 in range(0, 11):
            fw = weighted_fusion(d_map, b_map, w10 / 10.0)
            best = max(fw.values())
            tops = [d for d, v in fw.items() if abs(v - best) < 1e-12]
            w_correct[str(w10 / 10.0)] = (sorted(tops)[0] == gold)
        rec = {"qid": e["qid"], "type": e["type"], "gold": gold,
               "fused_w_correct": w_correct,
               "dense_rank": d_rank.index(gold) + 1, "bm25_rank": b_rank.index(gold) + 1,
               "sparse_rank": s_rank.index(gold) + 1, "fused_rank": f_rank.index(gold) + 1,
               "rrf_ds_rank": r_rank.index(gold) + 1,
               "fused_top1": f_rank[0], "dense_top1": d_rank[0],
               "bm25_top1": b_rank[0], "sparse_top1": s_rank[0],
               "fused_top1_relation": relation(metas[gold], metas[f_rank[0]]),
               "fused_margin": round(fused[f_rank[0]] - fused[gold], 6)}
        if f_rank[0] != gold:
            if abs(fused[f_rank[0]] - fused[gold]) < 1e-9:
                rec["fused_fail_category"] = "tie"
            elif d_rank[0] == gold or b_rank[0] == gold:
                rec["fused_fail_category"] = "demotion"
            else:
                rec["fused_fail_category"] = "both_weak"
        records.append(rec)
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
    Path("runs/fusion-attribution.json").write_text(
        json.dumps({"n_queries": len(records), "summary": summary, "records": records},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("fusion attribution saved", json.dumps(summary, ensure_ascii=False), flush=True)

    # ---------- 2. 噪声子集（三路） ----------
    def evaluate(queries):
        q_emb2 = model.encode([q for _, _, q, _ in queries], normalize_embeddings=True,
                              show_progress_bar=False)
        q_enc2 = fm.encode([q for _, _, q, _ in queries], batch_size=32, max_length=512,
                           return_dense=False, return_sparse=True, return_colbert_vecs=False)
        per_route = {r: [] for r in ("char", "jieba", "jieba_dict", "dense", "sparse", "fused")}
        for qi, (qid, typ, q, gold) in enumerate(queries):
            dense_sc = c_emb @ q_emb2[qi]
            d_rank = rank_from_scores(dense_sc, doc_ids)
            s_rank, _ = sparse_rank(q_enc2["lexical_weights"][qi])
            b_scores = bm.get_scores(tok_jieba(q))
            b_rank = rank_from_scores(b_scores, doc_ids)
            def norm(m):
                lo, hi = min(m.values()), max(m.values())
                return {k: (v - lo) / (hi - lo + 1e-12) for k, v in m.items()}
            nd = norm({doc_ids[i]: float(dense_sc[i]) for i in range(len(doc_ids))})
            nb = norm({doc_ids[i]: float(b_scores[i]) for i in range(len(doc_ids))})
            fused = {d: 0.5 * nd[d] + 0.5 * nb[d] for d in doc_ids}
            f_rank = [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]
            ranks = {"dense": d_rank, "sparse": s_rank, "fused": f_rank}
            for name, tok in tokenizers.items():
                ranks[name] = rank_from_scores(bm25s[name].get_scores(tok(q)), doc_ids)
            for route, r in ranks.items():
                per_route[route].append(r1_mrr(r, gold))
        return per_route

    results = {}
    base_queries = [(e["qid"], e["type"], e["q"], e["gold"]) for e in evals]
    clean_routes = evaluate(base_queries)
    results["clean"] = {r: agg_r1_mrr(v) for r, v in clean_routes.items()}
    noisy_out = {}
    for kind in ("synonym", "typo", "id_noise"):
        qs = [(e["qid"], e["type"], make_noisy(e["q"], kind), e["gold"]) for e in evals]
        routes = evaluate(qs)
        noisy_out[kind] = {r: agg_r1_mrr(v) for r, v in routes.items()}
        noisy_out[kind]["changed_queries"] = sum(
            1 for e in evals if make_noisy(e["q"], kind) != e["q"])
    results["noisy"] = noisy_out
    print("noisy done", flush=True)

    # ---------- 3. 稀疏索引体量与延迟 ----------
    nnz = [len(w) for w in doc_sparse]
    postings = {}
    for i, w in enumerate(doc_sparse):
        for tid, weight in w.items():
            postings.setdefault(int(tid), []).append((i, float(weight)))
    index_bytes = len(pickle.dumps(postings))
    lat = {"sparse_postings": [], "sparse_full_scan": [], "bm25": [], "dense": []}
    for qi, e in enumerate(evals):
        qw = q_sparse[qi]
        t0 = time.perf_counter()
        acc = {}
        for tid, qweight in qw.items():
            for di, dweight in postings.get(int(tid), []):
                acc[di] = acc.get(di, 0.0) + qweight * dweight
        lat["sparse_postings"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        _ = [fm.compute_lexical_matching_score(doc_sparse[i], qw) for i in range(len(doc_ids))]
        lat["sparse_full_scan"].append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        _ = bm.get_scores(tok_jieba(e["q"]))
        lat["bm25"].append((time.perf_counter() - t0) * 1000)
    for qi in range(len(evals)):
        t0 = time.perf_counter()
        _ = c_emb @ q_emb[qi]
        lat["dense"].append((time.perf_counter() - t0) * 1000)

    def lat_stats(xs):
        return {"p50_ms": round(float(np.percentile(xs, 50)), 3),
                "p95_ms": round(float(np.percentile(xs, 95)), 3),
                "mean_ms": round(float(np.mean(xs)), 3)}
    results["sparse_profile"] = {
        "nnz_per_doc": {"mean": round(float(np.mean(nnz)), 1),
                        "median": round(float(np.median(nnz)), 1),
                        "p95": round(float(np.percentile(nnz, 95)), 1),
                        "max": int(np.max(nnz))},
        "vocab_terms_in_index": len(postings),
        "postings_total": int(sum(len(v) for v in postings.values())),
        "inverted_index_bytes": index_bytes,
        "bytes_per_doc": {"sparse_index": round(index_bytes / len(doc_ids), 1),
                          "dense_vector_float32": int(c_emb.shape[1]) * 4,
                          "bm25_tokens_per_doc": round(float(np.mean(
                              [len(tok_jieba(t)) for t in texts])), 1)},
        "query_latency": {k: lat_stats(v) for k, v in lat.items()},
        "n_docs": len(doc_ids)}
    print("sparse profile done", flush=True)

    # ---------- 4. 时间感知排序 ----------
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
        current_queries.append((f"CUR-{len(current_queries):02d}", "current",
                                f"{key[0]} 的{key[2]}现行版本{item_word}是多少？",
                                [latest["doc_id"]], key))
    doc_group = {}
    doc_version_rank = {}
    for f in facts:
        if "version" in f:
            doc_group[f["doc_id"]] = (f["product"], f["kind"], f["item"])
            doc_version_rank[f["doc_id"]] = ver_order[f["version"]] / 4.0

    cq = [(qid, typ, q, gold) for qid, typ, q, gold, _ in current_queries]
    routes_c = evaluate(cq)
    time_out = {"n": len(current_queries),
                "routes": {r: agg_r1_mrr(v) for r, v in routes_c.items()}}
    # 时效加成与过滤基于融合分数重算（用 dense+bm25 融合分数）
    fused_scores_list = []
    for qi, (qid, typ, q, gold) in enumerate(cq):
        dense_sc = c_emb @ model.encode([q], normalize_embeddings=True,
                                        show_progress_bar=False)[0]
        b_scores = bm.get_scores(tok_jieba(q))
        def norm(m):
            lo, hi = min(m.values()), max(m.values())
            return {k: (v - lo) / (hi - lo + 1e-12) for k, v in m.items()}
        nd = norm({doc_ids[i]: float(dense_sc[i]) for i in range(len(doc_ids))})
        nb = norm({doc_ids[i]: float(b_scores[i]) for i in range(len(doc_ids))})
        fused_scores_list.append({d: 0.5 * nd[d] + 0.5 * nb[d] for d in doc_ids})
    for lam in (0.1, 0.2, 0.3):
        pairs = []
        for (qid, typ, q, gold, key), fused in zip(current_queries, fused_scores_list):
            boosted = {d: s + lam * doc_version_rank.get(d, 0.0) for d, s in fused.items()}
            r = [d for d, _ in sorted(boosted.items(), key=lambda kv: (-kv[1], kv[0]))]
            pairs.append(r1_mrr(r, gold))
        time_out[f"fused_recency_bonus_{lam}"] = agg_r1_mrr(pairs)
    pairs = []
    for (qid, typ, q, gold, key), fused in zip(current_queries, fused_scores_list):
        cand = {d: s for d, s in fused.items()
                if doc_group.get(d) != key or d == latest_of_group[key]}
        r = [d for d, _ in sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))]
        pairs.append(r1_mrr(r, gold))
    time_out["fused_validity_filter"] = agg_r1_mrr(pairs)
    results["time_aware"] = time_out
    print("time aware done", flush=True)

    Path("runs/hybrid-extensions.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL DONE")


if __name__ == "__main__":
    main()

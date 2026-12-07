#!/usr/bin/env python3
"""第 6 章扩展实验（E08）：噪声查询复测、稀疏索引体量与延迟、时间感知排序。

三部分共用一次编码（bge-m3 稠密与稀疏、jieba BM25），240 篇语料、
120 条评估问题，指标口径与 bench_hybrid 相同。

A. 噪声与口语化查询子集：对原 120 条问题做三类规则变换——同义口语
   替换（synonym）、同音字混入（typo)、标识符格式噪声（id_noise，
   型号连字符去掉、版本号写法变动）——变换后的问题金标不变，比较
   字级、jieba、jieba 加词典、稠密、稀疏与加权融合在干净集与三个
   噪声子集上的 R@1 与 MRR。
B. 稀疏索引体量与延迟：统计 bge-m3 稀疏权重每篇文档的非零 token 数，
   构建倒排索引并测其序列化体量与逐条查询延迟，与 BM25（rank-bm25
   全量打分）及稠密（矩阵乘法）同场对照；存储按每篇文档字节数报告。
C. 时间感知排序：由 facts.jsonl 的 54 个同产品同条目双版本组构造
   「现行版本」问题（金标为 V3.0 版文档），比较稠密、BM25、稀疏、
   加权融合的 top1 命中率，以及两种时效处理（按生效先后给融合分数
   加成、只保留每组最新版本的时效过滤）后的命中率；时效过滤同时在
   原评估集的 fact 与 version 分组上复测副作用。

用法：python hybrid_extensions.py --corpus corpus --eval eval.jsonl \
        --facts corpus/facts.jsonl --out runs/hybrid-extensions.json
"""
import argparse
import json
import pickle
import re
import time
from pathlib import Path

import numpy as np


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def rank_from_scores(scores, doc_ids):
    return [doc_ids[i] for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")]


def r1_mrr(ranked, gold):
    gs = set(gold)
    r1 = 1.0 if ranked and ranked[0] in gs else 0.0
    mrr = next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gs), 0.0)
    return r1, mrr


def agg_r1_mrr(pairs):
    if not pairs:
        return {"R@1": 0.0, "MRR": 0.0, "n": 0}
    return {"R@1": round(float(np.mean([p[0] for p in pairs])), 4),
            "MRR": round(float(np.mean([p[1] for p in pairs])), 4), "n": len(pairs)}


SYNONYMS = [("应如何处理", "怎么办"), ("如何处理", "怎么处理"),
            ("更换周期", "多久换一次"), ("的周期是多少", "多久一次"),
            ("是多少", "是多少啊"), ("检查", "看一下"), ("故障", "毛病")]
HOMOPHONES = {"期": "其", "检": "捡", "测": "侧", "压": "押", "漏": "陋", "值": "直"}
DOMAIN_WORDS = ["油气分离滤芯", "空气滤芯", "润滑油", "冷却液", "皮带张紧",
                "绝缘电阻", "地脚螺栓", "端盖螺栓", "联轴器螺栓", "法兰螺栓",
                "排气温度", "启动电流", "振动值", "油压", "通讯中断",
                "压力带", "储气罐", "终端电阻", "屏蔽层", "肥皂水检漏"]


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
        out = re.sub(r"(HY-[A-Z])(\d)", r"\1 \2", q)          # 型号中间加空格
        out = out.replace("-", "")                              # 去连字符
        out = re.sub(r"V(\d)\.(\d) 版", r"v\1\2版", out)        # 版本号写法变动
        out = re.sub(r"V(\d)\.(\d)", r"\1.\2版", out)
        return out
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--facts", default="corpus/facts.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/hybrid-extensions.json")
    args = ap.parse_args()

    import jieba
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from FlagEmbedding import BGEM3FlagModel

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

    model = SentenceTransformer(args.model)
    c_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    tok_dict = jieba.Tokenizer()
    for w in DOMAIN_WORDS:
        tok_dict.add_word(w)

    def tok_char(s):
        return re.findall(r"[a-zA-Z0-9]+|[一-鿿]", s.lower())

    def tok_jieba(s):
        return [t for t in jieba.lcut(s.lower()) if t.strip()]

    def tok_dict_fn(s):
        return [t for t in tok_dict.lcut(s.lower()) if t.strip()]

    tokenizers = {"char": tok_char, "jieba": tok_jieba, "jieba_dict": tok_dict_fn}
    bm25s = {name: BM25Okapi([tok(t) for t in texts], k1=1.5, b=0.75)
             for name, tok in tokenizers.items()}

    fm = BGEM3FlagModel(args.model, use_fp16=False)
    doc_enc = fm.encode(texts, batch_size=32, max_length=512, return_dense=False,
                        return_sparse=True, return_colbert_vecs=False)
    doc_sparse = doc_enc["lexical_weights"]

    def sparse_rank(q_sparse):
        scores = np.array([fm.compute_lexical_matching_score(doc_sparse[i], q_sparse)
                           for i in range(len(doc_ids))])
        return rank_from_scores(scores, doc_ids), scores

    def evaluate(queries):
        """queries: list of (qid, type, qtext, gold). 返回各路线 agg 与逐条稠密/融合结果。"""
        q_emb = model.encode([q for _, _, q, _ in queries], normalize_embeddings=True,
                             show_progress_bar=False)
        q_enc = fm.encode([q for _, _, q, _ in queries], batch_size=32, max_length=512,
                          return_dense=False, return_sparse=True, return_colbert_vecs=False)
        per_route = {r: [] for r in ("char", "jieba", "jieba_dict", "dense", "sparse", "fused")}
        per_query = []
        for qi, (qid, typ, q, gold) in enumerate(queries):
            dense_scores = c_emb @ q_emb[qi]
            d_rank = rank_from_scores(dense_scores, doc_ids)
            s_rank, s_scores = sparse_rank(q_enc["lexical_weights"][qi])
            b_rank = rank_from_scores(bm25s["jieba"].get_scores(tok_jieba(q)), doc_ids)
            b_scores = bm25s["jieba"].get_scores(tok_jieba(q))
            def norm(m):
                lo, hi = min(m.values()), max(m.values())
                return {k: (v - lo) / (hi - lo + 1e-12) for k, v in m.items()}
            nd = norm({doc_ids[i]: float(dense_scores[i]) for i in range(len(doc_ids))})
            nb = norm({doc_ids[i]: float(b_scores[i]) for i in range(len(doc_ids))})
            fused = {d: 0.5 * nd[d] + 0.5 * nb[d] for d in doc_ids}
            f_rank = [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]
            ranks = {"dense": d_rank, "sparse": s_rank, "fused": f_rank}
            for name, tok in tokenizers.items():
                r = rank_from_scores(bm25s[name].get_scores(tok(q)), doc_ids)
                ranks[name] = r
            for route, r in ranks.items():
                per_route[route].append(r1_mrr(r, gold))
            per_query.append({"qid": qid, "type": typ, "gold": gold,
                              "dense_top1": d_rank[0], "bm25_top1": b_rank[0],
                              "sparse_top1": s_rank[0], "fused_top1": f_rank[0],
                              "fused_scores": {d: round(float(fused[d]), 6) for d in doc_ids}})
        return per_route, per_query

    results = {}
    base_queries = [(e["qid"], e["type"], e["q"], e["gold"]) for e in evals]
    clean_routes, clean_pq = evaluate(base_queries)
    results["clean"] = {r: agg_r1_mrr(v) for r, v in clean_routes.items()}
    noisy_out = {}
    for kind in ("synonym", "typo", "id_noise"):
        qs = [(e["qid"], e["type"], make_noisy(e["q"], kind), e["gold"]) for e in evals]
        routes, _ = evaluate(qs)
        noisy_out[kind] = {r: agg_r1_mrr(v) for r, v in routes.items()}
        changed = sum(1 for e, (_, _, nq, _) in zip(evals, qs) if nq != e["q"])
        noisy_out[kind]["changed_queries"] = changed
    results["noisy"] = noisy_out

    # ---- B. 稀疏索引体量与延迟 ----
    nnz = [len(w) for w in doc_sparse]
    postings = {}
    for i, w in enumerate(doc_sparse):
        for tid, weight in w.items():
            postings.setdefault(int(tid), []).append((i, float(weight)))
    index_bytes = len(pickle.dumps(postings))
    # 查询延迟：稀疏走倒排累加、BM25 全量打分、稠密矩阵乘法，各测 120 条
    q_enc_all = fm.encode([e["q"] for e in evals], batch_size=32, max_length=512,
                          return_dense=False, return_sparse=True, return_colbert_vecs=False)
    lat = {"sparse_postings": [], "sparse_full_scan": [], "bm25": [], "dense": []}
    for qi, e in enumerate(evals):
        qw = q_enc_all["lexical_weights"][qi]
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
        _ = bm25s["jieba"].get_scores(tok_jieba(e["q"]))
        lat["bm25"].append((time.perf_counter() - t0) * 1000)
    q_emb_all = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                             show_progress_bar=False)
    for qi in range(len(evals)):
        t0 = time.perf_counter()
        _ = c_emb @ q_emb_all[qi]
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

    # ---- C. 时间感知排序 ----
    facts = [json.loads(x) for x in Path(args.facts).read_text(encoding="utf-8").splitlines()]
    from collections import defaultdict
    groups = defaultdict(list)
    for f in facts:
        if "version" in f:
            groups[(f["product"], f["kind"], f["item"])].append(f)
    ver_order = {"V2.1": 1, "V3.0": 2, "V3.1": 3, "V4.0": 4}
    current_queries = []
    latest_of_group = {}
    for key, fs in groups.items():
        if len({f["version"] for f in fs}) < 2:
            continue
        latest = max(fs, key=lambda f: ver_order[f["version"]])
        latest_of_group[key] = latest["doc_id"]
        item_word = "周期" if fs[0]["kind"] == "maint" else "标准"
        q = f"{key[0]} 的{key[2]}现行版本{item_word}是多少？"
        current_queries.append((f"CUR-{len(current_queries):02d}", "current", q,
                                [latest["doc_id"]], key))
    # 文档到组的映射（只有带版本的文档有组）
    doc_group = {}
    for f in facts:
        if "version" in f:
            doc_group[f["doc_id"]] = (f["product"], f["kind"], f["item"])
    doc_version_rank = {}
    for f in facts:
        if "version" in f:
            doc_version_rank[f["doc_id"]] = ver_order[f["version"]] / 4.0

    routes_c, pq_c = evaluate([(qid, typ, q, gold) for qid, typ, q, gold, _ in current_queries])
    time_out = {"n": len(current_queries),
                "routes": {r: agg_r1_mrr(v) for r, v in routes_c.items()}}
    # 时效加成与时效过滤基于融合分数重算
    for lam in (0.1, 0.2, 0.3):
        pairs = []
        for rec in pq_c:
            boosted = {d: s + lam * doc_version_rank.get(d, 0.0)
                       for d, s in rec["fused_scores"].items()}
            r = [d for d, _ in sorted(boosted.items(), key=lambda kv: (-kv[1], kv[0]))]
            pairs.append(r1_mrr(r, rec["gold"]))
        time_out[f"fused_recency_bonus_{lam}"] = agg_r1_mrr(pairs)
    pairs = []
    for rec in pq_c:
        gold_key = None
        for qid, typ, q, gold, key in current_queries:
            if gold[0] == rec["gold"][0]:
                gold_key = key
        cand = {d: s for d, s in rec["fused_scores"].items()
                if doc_group.get(d) != gold_key or d == latest_of_group[gold_key]}
        r = [d for d, _ in sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))]
        pairs.append(r1_mrr(r, rec["gold"]))
    time_out["fused_validity_filter"] = agg_r1_mrr(pairs)
    # 副作用：时效过滤施加到原评估集（按各文档所属组的最新版过滤）
    side = {"fact": [], "version": [], "fault": []}
    for rec in clean_pq:
        cand = {}
        for d, s in rec["fused_scores"].items():
            g = doc_group.get(d)
            if g is None or d == latest_of_group[g]:
                cand[d] = s
        r = [d for d, _ in sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))]
        if rec["type"] in side:
            side[rec["type"]].append(r1_mrr(r, rec["gold"]))
    time_out["validity_filter_side_effects"] = {k: agg_r1_mrr(v) for k, v in side.items()}
    results["time_aware"] = time_out

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    slim = {k: (v if k != "time_aware" else v) for k, v in results.items()}
    print(json.dumps(slim, ensure_ascii=False, indent=2)[:6000])


if __name__ == "__main__":
    main()

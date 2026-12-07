#!/usr/bin/env python3
"""第 6 章对照实验：BM25 参数敏感性、融合方法扫描、学习式稀疏一路。

同一语料（240 篇，整篇一块）与同一评估集（120 条）：
- BM25 参数网格：k1 × b（jieba 分词），另对照分词方式
  （字级基线 / jieba / jieba 加领域词表）。
- 融合扫描：RRF 的 k 取值；加权分数融合的稠密权重（最小最大归一化
  与 z 分数归一化各一条线）。
- 学习式稀疏：bge-m3 稀疏输出（FlagEmbedding）单独成路，并与稠密、
  BM25 做两两及三路 RRF 融合。
- 全部分项按问题类型（fact / fault / version）给出，并统计两路
  Top5 错误的重合条数。

用法：python bench_hybrid.py --corpus corpus --eval eval.jsonl \
        --out runs/hybrid-bench.json
"""
import argparse
import json
import re
from collections import defaultdict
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


def agg(per_q, method):
    out = {}
    for scope in ("all", "fact", "fault", "version"):
        rows = [q[method] for q in per_q if scope == "all" or q["type"] == scope]
        out[scope] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                      for k in ("R@1", "R@5", "R@10", "MRR")}
    return out


def rank_from_scores(scores, doc_ids):
    # 稳定排序：分数相同时按 doc_id 顺序（doc_ids 已按编号排序），
    # 保证全部对照共用同一种并列处理，否则并列顺序会污染指标。
    return [doc_ids[i] for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")]


def rrf(rankings, k):
    s = defaultdict(float)
    for ranking in rankings:
        for i, d in enumerate(ranking):
            s[d] += 1.0 / (k + i + 1)
    return [d for d, _ in sorted(s.items(), key=lambda kv: (-kv[1], kv[0]))]


def weighted_fusion(score_map_a, score_map_b, w_a, norm):
    def norm_map(m):
        vals = np.array(list(m.values()), dtype=float)
        if norm == "minmax":
            lo, hi = vals.min(), vals.max()
            return {k: (v - lo) / (hi - lo + 1e-12) for k, v in m.items()}
        mu, sd = vals.mean(), vals.std() + 1e-12
        return {k: (v - mu) / sd for k, v in m.items()}
    na, nb = norm_map(score_map_a), norm_map(score_map_b)
    keys = sorted(set(na) | set(nb))
    fused = {k: w_a * na.get(k, 0.0) + (1 - w_a) * nb.get(k, 0.0) for k in keys}
    return [d for d, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]


DOMAIN_WORDS = ["油气分离滤芯", "空气滤芯", "润滑油", "冷却液", "皮带张紧",
                "绝缘电阻", "地脚螺栓", "端盖螺栓", "联轴器螺栓", "法兰螺栓",
                "排气温度", "启动电流", "振动值", "油压", "通讯中断",
                "压力带", "储气罐", "终端电阻", "屏蔽层", "肥皂水检漏"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/hybrid-bench.json")
    args = ap.parse_args()

    import jieba
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

    model = SentenceTransformer(args.model)
    c_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                         show_progress_bar=False)
    dense_scores = c_emb @ q_emb.T  # [docs, queries]

    def tok_char(s):
        return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", s.lower())

    def tok_jieba(s):
        return [t for t in jieba.lcut(s.lower()) if t.strip()]

    jieba_dict = jieba.Tokenizer()
    for w in DOMAIN_WORDS:
        jieba_dict.add_word(w)

    def tok_jieba_dict(s):
        return [t for t in jieba_dict.lcut(s.lower()) if t.strip()]

    tokenizers = {"char": tok_char, "jieba": tok_jieba, "jieba_dict": tok_jieba_dict}
    results = {"n_docs": len(doc_ids), "n_queries": len(evals)}

    def save():
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                  encoding="utf-8")

    # ---- BM25 参数网格（jieba 分词）----
    corpus_tokens = [tok_jieba(t) for t in texts]
    q_tokens = [tok_jieba(e["q"]) for e in evals]
    grid = {}
    for k1 in (0.9, 1.2, 1.5, 1.8, 2.0):
        for b in (0.3, 0.5, 0.75, 0.9, 1.0):
            bm = BM25Okapi(corpus_tokens, k1=k1, b=b)
            per_q = []
            for qi, e in enumerate(evals):
                r = rank_from_scores(bm.get_scores(q_tokens[qi]), doc_ids)
                per_q.append({"qid": e["qid"], "type": e["type"], "m": metrics(r, e["gold"])})
            a = agg(per_q, "m")
            grid[f"k1={k1},b={b}"] = {"all": a["all"],
                                      "fact": a["fact"], "fault": a["fault"],
                                      "version": a["version"]}
    results["bm25_grid_jieba"] = grid
    save()
    print("bm25 grid done", flush=True)

    # ---- 分词方式对照（k1=1.5, b=0.75）----
    tok_cmp = {}
    base_rankings = {}
    for name, tok in tokenizers.items():
        bm = BM25Okapi([tok(t) for t in texts], k1=1.5, b=0.75)
        per_q, ranks = [], []
        for qi, e in enumerate(evals):
            r = rank_from_scores(bm.get_scores(tok(e["q"])), doc_ids)
            ranks.append(r)
            per_q.append({"qid": e["qid"], "type": e["type"], "m": metrics(r, e["gold"])})
        tok_cmp[name] = agg(per_q, "m")
        base_rankings[name] = ranks
    results["bm25_tokenizers"] = tok_cmp
    save()
    print("tokenizer cmp done", flush=True)

    bm25_ranks = base_rankings["jieba"]
    dense_ranks = [rank_from_scores(dense_scores[:, qi], doc_ids) for qi in range(len(evals))]
    dense_score_maps = [{doc_ids[i]: float(dense_scores[i, qi]) for i in range(len(doc_ids))}
                        for qi in range(len(evals))]
    bm = BM25Okapi(corpus_tokens, k1=1.5, b=0.75)
    bm25_score_maps = []
    for qi, e in enumerate(evals):
        sc = bm.get_scores(q_tokens[qi])
        bm25_score_maps.append({doc_ids[i]: float(sc[i]) for i in range(len(doc_ids))})

    # ---- 两路错误重合 ----
    both_wrong = dense_only = bm25_only = 0
    for qi, e in enumerate(evals):
        d_ok = len(set(dense_ranks[qi][:5]) & set(e["gold"])) > 0
        b_ok = len(set(bm25_ranks[qi][:5]) & set(e["gold"])) > 0
        if not d_ok and not b_ok:
            both_wrong += 1
        elif not d_ok:
            dense_only += 1
        elif not b_ok:
            bm25_only += 1
    results["top5_error_overlap"] = {"both_wrong": both_wrong,
                                     "dense_wrong_bm25_right": dense_only,
                                     "bm25_wrong_dense_right": bm25_only,
                                     "n": len(evals)}

    # ---- RRF k 扫描 ----
    rrf_scan = {}
    for k in (1, 5, 10, 20, 40, 60, 100, 200):
        per_q = []
        for qi, e in enumerate(evals):
            r = rrf([dense_ranks[qi], bm25_ranks[qi]], k)
            per_q.append({"qid": e["qid"], "type": e["type"], "m": metrics(r, e["gold"])})
        rrf_scan[f"k={k}"] = agg(per_q, "m")
    results["rrf_k_scan"] = rrf_scan
    save()
    print("rrf scan done", flush=True)

    # ---- 加权分数融合扫描 ----
    wf = {}
    for norm in ("minmax", "zscore"):
        for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            per_q = []
            for qi, e in enumerate(evals):
                r = weighted_fusion(dense_score_maps[qi], bm25_score_maps[qi], w, norm)
                per_q.append({"qid": e["qid"], "type": e["type"], "m": metrics(r, e["gold"])})
            wf[f"{norm},w_dense={w}"] = agg(per_q, "m")
    results["weighted_fusion_scan"] = wf
    save()
    print("weighted fusion done", flush=True)

    # ---- bge-m3 稀疏输出 ----
    from FlagEmbedding import BGEM3FlagModel
    fm = BGEM3FlagModel(args.model, use_fp16=False)
    doc_enc = fm.encode(texts, batch_size=32, max_length=512,
                        return_dense=False, return_sparse=True,
                        return_colbert_vecs=False)
    q_enc = fm.encode([e["q"] for e in evals], batch_size=32, max_length=512,
                      return_dense=False, return_sparse=True, return_colbert_vecs=False)
    doc_sparse = doc_enc["lexical_weights"]
    q_sparse = q_enc["lexical_weights"]
    sparse_ranks = []
    for qi in range(len(evals)):
        scores = np.array([fm.compute_lexical_matching_score(doc_sparse[i], q_sparse[qi])
                           for i in range(len(doc_ids))])
        sparse_ranks.append(rank_from_scores(scores, doc_ids))
    per_q = []
    for qi, e in enumerate(evals):
        per_q.append({"qid": e["qid"], "type": e["type"],
                      "sparse": metrics(sparse_ranks[qi], e["gold"]),
                      "dense": metrics(dense_ranks[qi], e["gold"]),
                      "bm25": metrics(bm25_ranks[qi], e["gold"]),
                      "rrf_ds": metrics(rrf([dense_ranks[qi], sparse_ranks[qi]], 60), e["gold"]),
                      "rrf_db": metrics(rrf([dense_ranks[qi], bm25_ranks[qi]], 60), e["gold"]),
                      "rrf_dsb": metrics(rrf([dense_ranks[qi], sparse_ranks[qi],
                                              bm25_ranks[qi]], 60), e["gold"])})
    results["sparse_and_fusions"] = {m: agg(per_q, m) for m in
                                     ("sparse", "dense", "bm25", "rrf_ds", "rrf_db", "rrf_dsb")}
    print("sparse done", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

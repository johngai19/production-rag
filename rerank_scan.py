#!/usr/bin/env python3
"""重排扩展对照评估：候选规模扫描、重排模型对照、次序与过滤位置实验。

条件与 rerank_eval.py 一致：按节切分、稠密 bge-m3 召回、文档得分取块最高分。
- scan      标题前置块上，候选数 10/20/50/100 的指标与延迟（先对 Top100 打分，
            其余档位取截断子集的分数；延迟在 30 条问题子集上按各档位实测）
- bare      裸块（无标题前置）Top20 的分类型指标，与既有 rerank.json 互相印证
- light     轻量重排模型在 Top50 上的指标与延迟，与主线模型同条件对照
- order     融合后重排与分别重排后融合两种次序的指标与重排调用量
- filter    按抽取型号过滤放在重排之前与之后，指标与实际送入重排的候选数

用法：python rerank_scan.py --out runs/rerank-scan.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from eval_retrieval import load_docs, chunk_section, metrics, rank_docs_rrf

PRODUCT_RE = re.compile(r"HY-[A-Z]\d+")


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", s.lower())


CHUNK_DOC: list[str] = []


def doc_rank(scores: np.ndarray, chunk_doc: list[str] | None = None) -> list[str]:
    if chunk_doc is None:
        chunk_doc = CHUNK_DOC
    best: dict[str, float] = {}
    for s, d in zip(scores, chunk_doc):
        if d not in best or s > best[d]:
            best[d] = float(s)
    return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]


def agg(rows: list[dict], types=("fact", "fault", "version")) -> dict:
    out = {}
    for scope in ("all",) + types:
        sel = [r for r in rows if scope == "all" or r["type"] == scope]
        if sel:
            out[scope] = {k: round(float(np.mean([r[k] for r in sel])), 4)
                          for k in ("R@1", "R@5", "R@10", "MRR")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--embed", default="BAAI/bge-m3")
    ap.add_argument("--rerank", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--rerank-light", default="BAAI/bge-reranker-base")
    ap.add_argument("--cache", default="runs/embed-cache.npz")
    ap.add_argument("--out", default="runs/rerank-scan.json")
    args = ap.parse_args()

    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder, SentenceTransformer

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    ctx_chunks, bare_chunks, chunk_doc = [], [], []
    CHUNK_DOC_REF = chunk_doc
    for doc_id, text in docs.items():
        title = text.splitlines()[0].lstrip("# ").strip()
        for c in chunk_section(text):
            bare_chunks.append(c)
            ctx_chunks.append(f"{title}\n{c}")
            chunk_doc.append(doc_id)

    CHUNK_DOC.extend(chunk_doc)
    emb = SentenceTransformer(args.embed)
    if Path(args.cache).exists():
        z = np.load(args.cache)
        c_emb = z["c_emb"]
        assert list(z["chunk_doc"]) == chunk_doc
    else:
        c_emb = emb.encode(ctx_chunks, normalize_embeddings=True, batch_size=64,
                           show_progress_bar=False)
        np.savez(args.cache, c_emb=c_emb, chunk_doc=np.array(chunk_doc))
    q_emb = emb.encode([e["q"] for e in evals], normalize_embeddings=True,
                       show_progress_bar=False)
    bm25 = BM25Okapi([tokenize(c) for c in ctx_chunks])
    results: dict = {"embed": args.embed, "rerank": args.rerank,
                     "rerank_light": args.rerank_light, "chunks": len(ctx_chunks)}

    ce = CrossEncoder(args.rerank)

    def rerank_scores(q: str, idx: np.ndarray, chunks: list[str]) -> np.ndarray:
        pairs = [(q, chunks[i]) for i in idx]
        return np.asarray(ce.predict(pairs, show_progress_bar=False), dtype=float)

    # ---------- 候选规模扫描（标题前置块） ----------
    scan_rows: dict[int, list[dict]] = {n: [] for n in (10, 20, 50, 100)}
    ceiling: dict[int, list[float]] = {n: [] for n in (10, 20, 50, 100)}
    base_rows: list[dict] = []
    full_scores: list[tuple[np.ndarray, np.ndarray]] = []
    for qi, e in enumerate(evals):
        sims = c_emb @ q_emb[qi]
        base_rows.append({**metrics(doc_rank(sims), e["gold"]), "type": e["type"]})
        top100 = np.argsort(-sims)[:100]
        scores100 = rerank_scores(e["q"], top100, ctx_chunks)
        full_scores.append((top100, scores100))
        for n in (10, 20, 50, 100):
            idx, sc = top100[:n], scores100[:n]
            ceiling[n].append(1.0 if set(e["gold"]) & {chunk_doc[i] for i in idx} else 0.0)
            full = np.full(len(ctx_chunks), -1e9)
            full[idx] = sc
            scan_rows[n].append({**metrics(doc_rank(full), e["gold"]), "type": e["type"]})
    results["base_dense"] = agg(base_rows)
    results["scan"] = {str(n): agg(scan_rows[n]) for n in scan_rows}
    results["candidate_ceiling_recall"] = {
        str(n): round(float(np.mean(v)), 4) for n, v in ceiling.items()}

    # 延迟：30 条问题子集上按档位实测每问重排耗时
    lat: dict[str, float] = {}
    subset = evals[:30]
    for n in (10, 20, 50, 100):
        t0 = time.perf_counter()
        for qi, e in enumerate(subset):
            sims = c_emb @ q_emb[qi]
            idx = np.argsort(-sims)[:n]
            _ = rerank_scores(e["q"], idx, ctx_chunks)
        lat[str(n)] = round((time.perf_counter() - t0) / len(subset), 4)
    results["rerank_latency_s_per_query_subset30"] = lat

    # ---------- 裸块 Top20（分类型） ----------
    bare_rows, bare_base_rows = [], []
    bare_cache = Path("runs/bare-embed-cache.npz")
    if bare_cache.exists():
        bz = np.load(bare_cache)
        bare_emb = bz["c_emb"]
    else:
        parts = []
        for s in range(0, len(bare_chunks), 132):
            part = Path(f"runs/bare-part-{s}.npy")
            if part.exists():
                parts.append(np.load(part))
            else:
                v = emb.encode(bare_chunks[s:s + 132], normalize_embeddings=True,
                               batch_size=16, show_progress_bar=False)
                np.save(part, v)
                parts.append(v)
            print(f"bare slice {s} done", flush=True)
        bare_emb = np.vstack(parts)
        np.savez(bare_cache, c_emb=bare_emb, chunk_doc=np.array(chunk_doc))
    for qi, e in enumerate(evals):
        sims = bare_emb @ q_emb[qi]
        bare_base_rows.append({**metrics(doc_rank(sims), e["gold"]), "type": e["type"]})
        idx = np.argsort(-sims)[:20]
        sc = rerank_scores(e["q"], idx, bare_chunks)
        full = np.full(len(bare_chunks), -1e9)
        full[idx] = sc
        bare_rows.append({**metrics(doc_rank(full), e["gold"]), "type": e["type"]})
    results["bare_top20"] = {"base": agg(bare_base_rows), "reranked": agg(bare_rows)}

    # ---------- 轻量重排模型 Top50 ----------
    ce_light = CrossEncoder(args.rerank_light)
    light_rows = []
    t0 = time.perf_counter()
    for qi, e in enumerate(evals[:30]):
        sims = c_emb @ q_emb[qi]
        idx = np.argsort(-sims)[:50]
        pairs = [(e["q"], ctx_chunks[i]) for i in idx]
        _ = ce_light.predict(pairs, show_progress_bar=False)
    light_latency = (time.perf_counter() - t0) / 30
    for qi, e in enumerate(evals):
        sims = c_emb @ q_emb[qi]
        idx = np.argsort(-sims)[:50]
        pairs = [(e["q"], ctx_chunks[i]) for i in idx]
        sc = np.asarray(ce_light.predict(pairs, show_progress_bar=False), dtype=float)
        full = np.full(len(ctx_chunks), -1e9)
        full[idx] = sc
        light_rows.append({**metrics(doc_rank(full), e["gold"]), "type": e["type"]})
    results["light_top50"] = agg(light_rows)
    results["light_latency_s_per_query_subset30"] = round(light_latency, 4)
    results["main_top50_latency_s_per_query_subset30"] = lat["50"]

    # ---------- 次序：融合后重排 vs 分别重排后融合 ----------
    def chunk_rank_from_scores(scores: np.ndarray) -> list[int]:
        return list(np.argsort(-scores))

    fuse_first_rows, rerank_first_rows = [], []
    cand_counts = {"fuse_first": [], "rerank_first": []}
    for qi, e in enumerate(evals):
        sims = c_emb @ q_emb[qi]
        bm = np.asarray(bm25.get_scores(tokenize(e["q"])), dtype=float)
        dense_order = chunk_rank_from_scores(sims)
        bm_order = chunk_rank_from_scores(bm)
        # 融合后重排：RRF 取前 50 块重排
        rrf_score: dict[int, float] = {}
        for order in (dense_order, bm_order):
            for i, ci in enumerate(order[:200]):
                rrf_score[ci] = rrf_score.get(ci, 0.0) + 1.0 / (61 + i)
        pool = [ci for ci, _ in sorted(rrf_score.items(), key=lambda kv: -kv[1])[:50]]
        sc = rerank_scores(e["q"], np.array(pool), ctx_chunks)
        full = np.full(len(ctx_chunks), -1e9)
        full[np.array(pool)] = sc
        fuse_first_rows.append({**metrics(doc_rank(full), e["gold"]), "type": e["type"]})
        cand_counts["fuse_first"].append(len(pool))
        # 分别重排后融合：两路各取前 50 块重排，再以重排名次做 RRF 融合到文档级
        reranked_orders: list[list[str]] = []
        total_pairs = 0
        for order in (dense_order, bm_order):
            idx = np.array(order[:50])
            sc2 = rerank_scores(e["q"], idx, ctx_chunks)
            total_pairs += len(idx)
            sub = np.full(len(ctx_chunks), -1e9)
            sub[idx] = sc2
            reranked_orders.append(doc_rank(sub))
        fused_docs = rank_docs_rrf(reranked_orders)
        rerank_first_rows.append({**metrics(fused_docs, e["gold"]), "type": e["type"]})
        cand_counts["rerank_first"].append(total_pairs)
    results["order_fuse_then_rerank"] = agg(fuse_first_rows)
    results["order_rerank_then_fuse"] = agg(rerank_first_rows)
    results["order_pairs_per_query"] = {
        k: round(float(np.mean(v)), 1) for k, v in cand_counts.items()}

    # ---------- 过滤位置：重排前过滤 vs 重排后过滤 ----------
    before_rows, after_rows = [], []
    pairs_before, pairs_after = [], []
    for qi, e in enumerate(evals):
        m = PRODUCT_RE.search(e["q"])
        product = m.group(0) if m else None
        allowed = {i for i, d in enumerate(chunk_doc)
                   if product is None or docs[d].find(product) >= 0}
        sims = (c_emb @ q_emb[qi]).copy()
        # 前过滤：不允许的块先排除，再取 Top50 重排
        masked = np.where(np.isin(np.arange(len(ctx_chunks)),
                                  np.array(sorted(allowed))), sims, -1e9)
        idx_b = np.argsort(-masked)[:50]
        idx_b = idx_b[masked[idx_b] > -1e8]
        sc_b = rerank_scores(e["q"], idx_b, ctx_chunks)
        full_b = np.full(len(ctx_chunks), -1e9)
        full_b[idx_b] = sc_b
        before_rows.append({**metrics(doc_rank(full_b), e["gold"]), "type": e["type"]})
        pairs_before.append(len(idx_b))
        # 后过滤：先 Top50 重排，再从结果里剔除不匹配文档
        top100, scores100 = full_scores[qi]
        idx_a, sc_a = top100[:50], scores100[:50]
        full_a = np.full(len(ctx_chunks), -1e9)
        full_a[idx_a] = sc_a
        ranked_a = [d for d in doc_rank(full_a)
                    if product is None or docs[d].find(product) >= 0]
        after_rows.append({**metrics(ranked_a, e["gold"]), "type": e["type"]})
        pairs_after.append(len(idx_a))
    results["filter_before_rerank"] = agg(before_rows)
    results["filter_after_rerank"] = agg(after_rows)
    results["filter_pairs_per_query"] = {
        "before": round(float(np.mean(pairs_before)), 1),
        "after": round(float(np.mean(pairs_after)), 1)}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

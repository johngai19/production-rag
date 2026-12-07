#!/usr/bin/env python3
"""重排扩展对照评估（分阶段、逐条检查点版）：候选规模扫描、重排模型对照、
次序与过滤位置实验。每个阶段的逐问重排分数落盘到 runs/ckpt-<stage>.npz，
进程中断后重跑自动续算。条件与 rerank_eval.py 一致。

用法：python rerank_scan2.py --out runs/rerank-scan.json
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


def doc_rank(scores: np.ndarray, chunk_doc: list[str]) -> list[str]:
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


class Ckpt:
    """逐问检查点：{qid: (indices, scores)} 存 npz，每条写一次。"""

    def __init__(self, path: str):
        self.path = Path(path)
        self.data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=True)
            for qid in z["qids"]:
                self.data[str(qid)] = (z[f"idx_{qid}"], z[f"sc_{qid}"])

    def get(self, qid: str):
        return self.data.get(qid)

    def put(self, qid: str, idx: np.ndarray, sc: np.ndarray) -> None:
        self.data[qid] = (idx, sc)
        payload = {"qids": np.array(list(self.data.keys()))}
        for k, (i, s) in self.data.items():
            payload[f"idx_{k}"] = i
            payload[f"sc_{k}"] = s
        np.savez(self.path, **payload)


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

    import torch
    torch.set_num_threads(6)
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder, SentenceTransformer

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    ctx_chunks, bare_chunks, chunk_doc = [], [], []
    for doc_id, text in docs.items():
        title = text.splitlines()[0].lstrip("# ").strip()
        for c in chunk_section(text):
            bare_chunks.append(c)
            ctx_chunks.append(f"{title}\n{c}")
            chunk_doc.append(doc_id)

    z = np.load(args.cache)
    c_emb = z["c_emb"]
    assert list(z["chunk_doc"]) == chunk_doc
    emb = SentenceTransformer(args.embed)
    q_emb = emb.encode([e["q"] for e in evals], normalize_embeddings=True,
                       batch_size=32, show_progress_bar=False)
    bm25 = BM25Okapi([tokenize(c) for c in ctx_chunks])
    results: dict = {"embed": args.embed, "rerank": args.rerank,
                     "rerank_light": args.rerank_light, "chunks": len(ctx_chunks)}
    ce = CrossEncoder(args.rerank)

    def predict(q: str, idx: np.ndarray, chunks: list[str]) -> np.ndarray:
        pairs = [(q, chunks[i]) for i in idx]
        return np.asarray(ce.predict(pairs, batch_size=32, show_progress_bar=False),
                          dtype=float)

    # ---------- 阶段 1：Top100 扫描（检查点） ----------
    ck = Ckpt("runs/ckpt-scan.npz")
    base_rows: list[dict] = []
    scan_rows: dict[int, list[dict]] = {n: [] for n in (10, 20, 50, 100)}
    ceiling: dict[int, list[float]] = {n: [] for n in (10, 20, 50, 100)}
    full_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for qi, e in enumerate(evals):
        sims = c_emb @ q_emb[qi]
        base_rows.append({**metrics(doc_rank(sims, chunk_doc), e["gold"]), "type": e["type"]})
        got = ck.get(e["qid"])
        if got is None:
            top100 = np.argsort(-sims)[:100]
            sc = predict(e["q"], top100, ctx_chunks)
            ck.put(e["qid"], top100, sc)
            got = (top100, sc)
            print(f"scan {qi + 1}/120", flush=True)
        top100, scores100 = got
        full_scores[e["qid"]] = got
        for n in (10, 20, 50, 100):
            idx, sc = top100[:n], scores100[:n]
            ceiling[n].append(1.0 if set(e["gold"]) & {chunk_doc[i] for i in idx} else 0.0)
            full = np.full(len(ctx_chunks), -1e9)
            full[idx] = sc
            scan_rows[n].append({**metrics(doc_rank(full, chunk_doc), e["gold"]),
                                 "type": e["type"]})
    results["base_dense"] = agg(base_rows)
    results["scan"] = {str(n): agg(scan_rows[n]) for n in scan_rows}
    results["candidate_ceiling_recall"] = {
        str(n): round(float(np.mean(v)), 4) for n, v in ceiling.items()}
    print("stage1 scan done", flush=True)

    # ---------- 阶段 2：延迟子集（30 问，按档位实测） ----------
    lat: dict[str, float] = {}
    for n in (10, 20, 50, 100):
        t0 = time.perf_counter()
        for qi, e in enumerate(evals[:30]):
            sims = c_emb @ q_emb[qi]
            idx = np.argsort(-sims)[:n]
            _ = predict(e["q"], idx, ctx_chunks)
        lat[str(n)] = round((time.perf_counter() - t0) / 30, 4)
    results["rerank_latency_s_per_query_subset30"] = lat
    print("stage2 latency done", flush=True)

    # ---------- 阶段 3：裸块 Top20（检查点；裸块向量分片缓存） ----------
    bare_cache = Path("runs/bare-embed-cache.npz")
    if bare_cache.exists():
        bare_emb = np.load(bare_cache)["c_emb"]
    else:
        parts = []
        for s in range(0, len(bare_chunks), 132):
            part = Path(f"runs/bare-part-{s}.npy")
            if part.exists() and np.load(part).shape[0] == len(bare_chunks[s:s + 132]):
                parts.append(np.load(part))
            else:
                v = emb.encode(bare_chunks[s:s + 132], normalize_embeddings=True,
                               batch_size=16, show_progress_bar=False)
                np.save(part, v)
                parts.append(v)
            print(f"bare slice {s} done", flush=True)
        bare_emb = np.vstack(parts)
        np.savez(bare_cache, c_emb=bare_emb, chunk_doc=np.array(chunk_doc))
    ck_bare = Ckpt("runs/ckpt-bare.npz")
    bare_rows, bare_base_rows = [], []
    for qi, e in enumerate(evals):
        sims = bare_emb @ q_emb[qi]
        bare_base_rows.append({**metrics(doc_rank(sims, chunk_doc), e["gold"]),
                               "type": e["type"]})
        got = ck_bare.get(e["qid"])
        if got is None:
            idx = np.argsort(-sims)[:20]
            sc = predict(e["q"], idx, bare_chunks)
            ck_bare.put(e["qid"], idx, sc)
            got = (idx, sc)
            print(f"bare {qi + 1}/120", flush=True)
        idx, sc = got
        full = np.full(len(bare_chunks), -1e9)
        full[idx] = sc
        bare_rows.append({**metrics(doc_rank(full, chunk_doc), e["gold"]), "type": e["type"]})
    results["bare_top20"] = {"base": agg(bare_base_rows), "reranked": agg(bare_rows)}
    print("stage3 bare done", flush=True)

    # ---------- 阶段 4：轻量重排 Top50（检查点） ----------
    ce_light = CrossEncoder(args.rerank_light)

    def predict_light(q: str, idx: np.ndarray) -> np.ndarray:
        pairs = [(q, ctx_chunks[i]) for i in idx]
        return np.asarray(ce_light.predict(pairs, batch_size=32, show_progress_bar=False),
                          dtype=float)

    t0 = time.perf_counter()
    for qi, e in enumerate(evals[:30]):
        sims = c_emb @ q_emb[qi]
        idx = np.argsort(-sims)[:50]
        _ = predict_light(e["q"], idx)
    results["light_latency_s_per_query_subset30"] = round(
        (time.perf_counter() - t0) / 30, 4)
    results["main_top50_latency_s_per_query_subset30"] = lat["50"]
    ck_light = Ckpt("runs/ckpt-light.npz")
    light_rows = []
    for qi, e in enumerate(evals):
        got = ck_light.get(e["qid"])
        if got is None:
            sims = c_emb @ q_emb[qi]
            idx = np.argsort(-sims)[:50]
            sc = predict_light(e["q"], idx)
            ck_light.put(e["qid"], idx, sc)
            got = (idx, sc)
            print(f"light {qi + 1}/120", flush=True)
        idx, sc = got
        full = np.full(len(ctx_chunks), -1e9)
        full[idx] = sc
        light_rows.append({**metrics(doc_rank(full, chunk_doc), e["gold"]), "type": e["type"]})
    results["light_top50"] = agg(light_rows)
    print("stage4 light done", flush=True)

    # ---------- 阶段 5：次序（检查点） ----------
    ck_ff = Ckpt("runs/ckpt-order-ff.npz")
    ck_rf1 = Ckpt("runs/ckpt-order-rf-dense.npz")
    ck_rf2 = Ckpt("runs/ckpt-order-rf-bm25.npz")
    fuse_first_rows, rerank_first_rows = [], []
    cand_counts = {"fuse_first": [], "rerank_first": []}
    for qi, e in enumerate(evals):
        sims = c_emb @ q_emb[qi]
        bm = np.asarray(bm25.get_scores(tokenize(e["q"])), dtype=float)
        dense_order = list(np.argsort(-sims))
        bm_order = list(np.argsort(-bm))
        got = ck_ff.get(e["qid"])
        if got is None:
            rrf_score: dict[int, float] = {}
            for order in (dense_order, bm_order):
                for i, ci in enumerate(order[:200]):
                    rrf_score[ci] = rrf_score.get(ci, 0.0) + 1.0 / (61 + i)
            pool = np.array([ci for ci, _ in
                             sorted(rrf_score.items(), key=lambda kv: -kv[1])[:50]])
            sc = predict(e["q"], pool, ctx_chunks)
            ck_ff.put(e["qid"], pool, sc)
            got = (pool, sc)
        pool, sc = got
        full = np.full(len(ctx_chunks), -1e9)
        full[pool] = sc
        fuse_first_rows.append({**metrics(doc_rank(full, chunk_doc), e["gold"]),
                                "type": e["type"]})
        cand_counts["fuse_first"].append(len(pool))
        reranked_orders: list[list[str]] = []
        total_pairs = 0
        for ck_rf, order in ((ck_rf1, dense_order), (ck_rf2, bm_order)):
            got2 = ck_rf.get(e["qid"])
            if got2 is None:
                idx = np.array(order[:50])
                sc2 = predict(e["q"], idx, ctx_chunks)
                ck_rf.put(e["qid"], idx, sc2)
                got2 = (idx, sc2)
            idx, sc2 = got2
            total_pairs += len(idx)
            sub = np.full(len(ctx_chunks), -1e9)
            sub[idx] = sc2
            reranked_orders.append(doc_rank(sub, chunk_doc))
        fused_docs = rank_docs_rrf(reranked_orders)
        rerank_first_rows.append({**metrics(fused_docs, e["gold"]), "type": e["type"]})
        cand_counts["rerank_first"].append(total_pairs)
        if qi % 10 == 0:
            print(f"order {qi + 1}/120", flush=True)
    results["order_fuse_then_rerank"] = agg(fuse_first_rows)
    results["order_rerank_then_fuse"] = agg(rerank_first_rows)
    results["order_pairs_per_query"] = {
        k: round(float(np.mean(v)), 1) for k, v in cand_counts.items()}
    print("stage5 order done", flush=True)

    # ---------- 阶段 6：过滤位置（前过滤检查点；后过滤复用阶段 1 分数） ----------
    ck_fb = Ckpt("runs/ckpt-filter-before.npz")
    before_rows, after_rows = [], []
    pairs_before, pairs_after = [], []
    for qi, e in enumerate(evals):
        m = PRODUCT_RE.search(e["q"])
        product = m.group(0) if m else None
        allowed = {i for i, d in enumerate(chunk_doc)
                   if product is None or docs[d].find(product) >= 0}
        got = ck_fb.get(e["qid"])
        if got is None:
            sims = (c_emb @ q_emb[qi]).copy()
            masked = np.full(len(ctx_chunks), -1e9)
            allowed_idx = np.array(sorted(allowed))
            masked[allowed_idx] = sims[allowed_idx]
            idx_b = np.argsort(-masked)[:50]
            idx_b = idx_b[masked[idx_b] > -1e8]
            sc_b = predict(e["q"], idx_b, ctx_chunks)
            ck_fb.put(e["qid"], idx_b, sc_b)
            got = (idx_b, sc_b)
            print(f"filter {qi + 1}/120", flush=True)
        idx_b, sc_b = got
        full_b = np.full(len(ctx_chunks), -1e9)
        full_b[idx_b] = sc_b
        before_rows.append({**metrics(doc_rank(full_b, chunk_doc), e["gold"]),
                            "type": e["type"]})
        pairs_before.append(len(idx_b))
        top100, scores100 = full_scores[e["qid"]]
        idx_a, sc_a = top100[:50], scores100[:50]
        full_a = np.full(len(ctx_chunks), -1e9)
        full_a[idx_a] = sc_a
        ranked_a = [d for d in doc_rank(full_a, chunk_doc)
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

#!/usr/bin/env python3
"""重排对照评估：稠密召回 Top-N 候选块，经交叉编码器重排前后的文档级指标。

用法：python rerank_eval.py --corpus corpus --eval eval.jsonl \
        --embed BAAI/bge-m3 --rerank BAAI/bge-reranker-v2-m3 \
        --topn 20 --out runs/rerank.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from eval_retrieval import load_docs, chunk_section, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--embed", default="BAAI/bge-m3")
    ap.add_argument("--rerank", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--topn", type=int, default=20)
    ap.add_argument("--context", action="store_true",
                    help="给每个块前置所属文档标题（上下文增强块）")
    ap.add_argument("--out", default="runs/rerank.json")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer, CrossEncoder

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    chunks, chunk_doc = [], []
    for doc_id, text in docs.items():
        title = text.splitlines()[0].lstrip("# ").strip()
        for c in chunk_section(text):
            chunks.append(f"{title}\n{c}" if args.context else c)
            chunk_doc.append(doc_id)
    emb = SentenceTransformer(args.embed)
    c_emb = emb.encode(chunks, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    q_emb = emb.encode([e["q"] for e in evals], normalize_embeddings=True, show_progress_bar=False)
    ce = CrossEncoder(args.rerank)

    def doc_rank(chunk_scores: np.ndarray) -> list[str]:
        best: dict[str, float] = {}
        for s, d in zip(chunk_scores, chunk_doc):
            if d not in best or s > best[d]:
                best[d] = float(s)
        return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]

    rows = {"base": [], "reranked": []}
    for qi, e in enumerate(evals):
        sims = c_emb @ q_emb[qi]
        base_rank = doc_rank(sims)
        rows["base"].append(metrics(base_rank, e["gold"]))
        top_idx = np.argsort(-sims)[: args.topn]
        pairs = [(e["q"], chunks[i]) for i in top_idx]
        ce_scores = ce.predict(pairs, show_progress_bar=False)
        full = np.full(len(chunks), -1e9)
        full[top_idx] = ce_scores
        rows["reranked"].append(metrics(doc_rank(full), e["gold"]))
    agg = {k: {m: round(float(np.mean([r[m] for r in v])), 4) for m in ("R@1", "R@5", "R@10", "MRR")}
           for k, v in rows.items()}
    print(json.dumps({"embed": args.embed, "rerank": args.rerank, "topn": args.topn, "agg": agg},
                     ensure_ascii=False, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"embed": args.embed, "rerank": args.rerank, "topn": args.topn, "agg": agg},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

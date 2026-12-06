#!/usr/bin/env python3
"""检索策略对照评估：同语料、同评估集，比较切分与检索方式。

策略维度：
- 切分：whole（整篇一块）、fixed400、fixed1000、section（按二级标题）
- 检索：dense（嵌入余弦）、bm25、rrf（稠密与 BM25 的名次融合）
文档得分取其所属块的最高分。指标：Recall@1/5/10、MRR，整体与分问题类型各一份。

用法：python eval_retrieval.py --corpus corpus --eval eval.jsonl \
        --model BAAI/bge-m3 --out runs/retrieval-bge-m3.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_docs(corpus: Path) -> dict[str, str]:
    docs = {}
    for p in sorted(corpus.rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    return docs


def chunk_fixed(text: str, size: int, overlap: int) -> list[str]:
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += max(1, size - overlap)
    return chunks


def chunk_section(text: str) -> list[str]:
    parts = re.split(r"\n(?=## )", text)
    return [p for p in parts if p.strip()]


STRATEGIES = {
    "whole": lambda t: [t],
    "fixed400": lambda t: chunk_fixed(t, 400, 80),
    "fixed1000": lambda t: chunk_fixed(t, 1000, 200),
    "section": chunk_section,
}


def rank_docs(scores: np.ndarray, chunk_doc: list[str]) -> list[str]:
    best: dict[str, float] = {}
    for s, d in zip(scores, chunk_doc):
        if d not in best or s > best[d]:
            best[d] = float(s)
    return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]


def rank_docs_rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    score: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for i, d in enumerate(ranking):
            score[d] += 1.0 / (k + i + 1)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])]


def metrics(ranked: list[str], gold: list[str]) -> dict:
    gold_set = set(gold)
    out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = len(gold_set & set(ranked[:kk])) / len(gold_set)
    out["MRR"] = next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gold_set), 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/retrieval.json")
    ap.add_argument("--strategies", default="whole,fixed400,fixed1000,section")
    args = ap.parse_args()

    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer(args.model)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True, show_progress_bar=False)

    def tokenize(s: str) -> list[str]:
        # 中文按字、英文数字按词的简易分词，仅作教学用 BM25 基线
        return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", s.lower())

    results = {}
    for strat_name in args.strategies.split(","):
        chunks, chunk_doc = [], []
        for doc_id, text in docs.items():
            for c in STRATEGIES[strat_name](text):
                chunks.append(c)
                chunk_doc.append(doc_id)
        c_emb = model.encode(chunks, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        bm25 = BM25Okapi([tokenize(c) for c in chunks])
        per_q = []
        for qi, e in enumerate(evals):
            dense_rank = rank_docs(c_emb @ q_emb[qi], chunk_doc)
            bm_scores = bm25.get_scores(tokenize(e["q"]))
            bm_rank = rank_docs(np.asarray(bm_scores, dtype=float), chunk_doc)
            fused = rank_docs_rrf([dense_rank, bm_rank])
            per_q.append({"qid": e["qid"], "type": e["type"],
                          "dense": metrics(dense_rank, e["gold"]),
                          "bm25": metrics(bm_rank, e["gold"]),
                          "rrf": metrics(fused, e["gold"])})
        agg = {}
        for method in ("dense", "bm25", "rrf"):
            agg[method] = {}
            for scope in ("all", "fact", "fault", "version"):
                rows = [q[method] for q in per_q if scope == "all" or q["type"] == scope]
                agg[method][scope] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                                      for k in ("R@1", "R@5", "R@10", "MRR")}
        results[strat_name] = {"chunks": len(chunks), "agg": agg}
        print(f"[{strat_name}] chunks={len(chunks)} dense R@5={agg['dense']['all']['R@5']} "
              f"bm25 R@5={agg['bm25']['all']['R@5']} rrf R@5={agg['rrf']['all']['R@5']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"model": args.model, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

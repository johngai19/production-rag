"""切分策略对照：在贯穿语料与长文档语料上比较文档级与块级检索指标。

指标：
  文档级 R@5 —— 金标文档是否进入前 5（文档得分取其块的最高分）
  块级 R@1 与 MRR —— 第一个金标块（出自金标文档且含标准答案）的名次，截断 100
  金标覆盖 —— 至少存在一个金标块的问题比例（答案被切分点穿过时为 0）
两路检索：bge-m3 稠密与 BM25，分别报告。

用法：python scripts/eval_chunking.py --out runs/chunking.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document, STRATEGIES, split_sentences  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.corpus.long_docs import build_long_manuals  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize, doc_ranking  # noqa: E402
from prag.retrieval import BM25Index, DenseIndex  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_WS = re.compile(r"\s+")


def n(s: str) -> str:
    return _WS.sub("", s)


def evaluate(chunks, questions, gold_fn, emb, k_cut=100):
    """返回（稠密指标, BM25 指标, 金标覆盖率）。gold_fn(question, chunk) -> bool。"""
    vecs = emb.dense([c.embed_text for c in chunks])
    dense, bm25 = DenseIndex(vecs), BM25Index([c.embed_text for c in chunks])
    qv = emb.dense([q.q for q in questions])
    covered = sum(any(gold_fn(q, c) for c in chunks) for q in questions) / len(questions)
    out = {}
    for name in ("dense", "bm25"):
        doc_ranks, chunk_ranks = [], []
        for i, q in enumerate(questions):
            hits = dense.search(qv[i], k_cut) if name == "dense" else bm25.search(q.q, k_cut)
            docs = doc_ranking(chunks[h.idx].doc_id for h in hits)
            doc_ranks.append(first_gold_rank([d in q.gold for d in docs]))
            chunk_ranks.append(first_gold_rank([gold_fn(q, chunks[h.idx]) for h in hits]))
        out[name] = {"doc": summarize(doc_ranks, ks=(1, 5)), "chunk": summarize(chunk_ranks, ks=(1, 5))}
    return out, round(covered, 4)


def length_stats(chunks):
    lens = sorted(len(n(c.text)) for c in chunks)
    return {"chunks": len(chunks), "median": statistics.median(lens),
            "p95": lens[int(0.95 * (len(lens) - 1))], "max": lens[-1]}


def semantic_threshold(docs, emb, q: float = 0.2) -> float:
    sims = []
    for d in docs:
        sents = [d.text[a:b] for a, b in split_sentences(d.text)]
        if len(sents) > 1:
            v = emb.dense(sents)
            sims += list((v[:-1] * v[1:]).sum(axis=1))
    return float(np.quantile(sims, q)), sims


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/chunking.json")
    args = ap.parse_args()
    emb = BgeM3Embedder()
    docs = load_corpus(ROOT / "data/corpus")
    questions = load_evalset(ROOT / "data/eval.jsonl")
    result: dict = {"corpus": {}, "long": {}}

    def gold_std(q, c):
        return c.doc_id in q.gold and n(q.answer) in n(c.text)

    thr, sims = semantic_threshold(docs, emb)
    result["semantic_threshold_q20"] = round(thr, 4)
    result["adjacent_sim_hist"] = np.histogram(sims, bins=10, range=(0, 1))[0].tolist()
    strategies = dict(STRATEGIES)
    strategies["semantic"] = {"strategy": "semantic", "threshold": thr, "max_size": 800}
    for name, cfg in strategies.items():
        chunks = [c for d in docs for c in chunk_document(d, embed=emb.dense, **cfg)]
        metrics, cov = evaluate(chunks, questions, gold_std, emb)
        result["corpus"][name] = {"lengths": length_stats(chunks), "coverage": cov, **metrics}
        print(name, json.dumps(result["corpus"][name], ensure_ascii=False), flush=True)

    # 长文档：维护周期类问题（事实直查中的维护周期 + 版本敏感），金标映射到完整手册
    longs = build_long_manuals(docs)
    span_of = {}
    for ld in longs:
        for sec_doc, span in ld.section_spans.items():
            span_of[sec_doc] = (ld.doc.doc_id, span)
    long_qs = []
    for q in questions:
        if q.gold[0] in span_of:
            q2 = type(q)(**{**q.__dict__})
            q2.gold = [span_of[q.gold[0]][0]]
            q2.fact_doc = q.gold[0]
            long_qs.append(q2)

    def gold_long(q, c):
        doc_id, (a, b) = span_of[q.fact_doc]
        return c.doc_id == doc_id and c.char_start < b and c.char_end > a and n(q.answer) in n(c.text)

    long_cfgs = {
        "whole": {"strategy": "whole"},
        "fixed200": {"strategy": "fixed", "size": 200},
        "fixed200_o40": {"strategy": "fixed", "size": 200, "overlap": 40},
        "fixed400": {"strategy": "fixed", "size": 400},
        "fixed400_o80": {"strategy": "fixed", "size": 400, "overlap": 80},
        "fixed800": {"strategy": "fixed", "size": 800},
        "recursive400": {"strategy": "recursive", "size": 400},
        "section": {"strategy": "section"},
        "section_title": {"strategy": "section", "title_prefix": True},
        "semantic": {"strategy": "semantic", "threshold": thr, "max_size": 800},
    }
    ldocs = [ld.doc for ld in longs]
    result["long_docs"] = {"n_docs": len(ldocs), "n_questions": len(long_qs),
                           "median_chars": statistics.median(len(n(d.text)) for d in ldocs)}
    for name, cfg in long_cfgs.items():
        chunks = [c for d in ldocs for c in chunk_document(d, embed=emb.dense, **cfg)]
        metrics, cov = evaluate(chunks, long_qs, gold_long, emb)
        result["long"][name] = {"lengths": length_stats(chunks), "coverage": cov, **metrics}
        print("long", name, json.dumps(result["long"][name], ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""重排的归因分析（只读嵌入与重排缓存，不需要重新推理）。

对每条问题取稠密检索前 10 名（整篇成块），读出两个重排模型的分数，统计：
1. 金标与它的孪生文档（同型号同事项的另一版本，或同产品线同故障码的另一份规程）之间的分差；
2. 前 10 名候选的分数分布：最高分与第二高分的差、前 10 名的分数跨度；
3. 首位变坏的问题中，排在第一的是孪生文档的比例。
用法：python scripts/rerank_analysis.py --out runs/rerank_analysis.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.rerank.cross_encoder import CrossEncoderReranker  # noqa: E402
from prag.metrics.stats import paired_bootstrap  # noqa: E402
from prag.retrieval.fusion import ranked  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/rerank_analysis.json")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    ids = [c.doc_id for c in chunks]
    text = {c.doc_id: c.text for c in chunks}
    emb = BgeM3Embedder()
    dv, _ = emb.encode([c.embed_text for c in chunks])
    qs = load_evalset(ROOT / "data/eval.jsonl")
    qv, _ = emb.encode([q.q for q in qs])

    def twin_of(g: str) -> set[str]:
        d = by_id[g]
        key = d.title.replace(d.version, "")
        return {x.doc_id for x in docs if x.doc_id != g and x.model == d.model and x.title.replace(x.version, "") == key}

    res = {}
    base_r1 = []
    for i, q in enumerate(qs):
        top = ranked(dict(zip(ids, (dv @ qv[i]).tolist())))[:10]
        base_r1.append(1.0 if top[0] in q.gold else 0.0)
    for model in ("BAAI/bge-reranker-base", "BAAI/bge-reranker-v2-m3"):
        rr = CrossEncoderReranker(model)
        gaps, spans, top_gaps, worse_twin, worse = [], [], [], 0, 0
        r1, example = [], None
        for i, q in enumerate(qs):
            top = ranked(dict(zip(ids, (dv @ qv[i]).tolist())))[:10]
            sc = dict(zip(top, rr.score(q.q, [text[t] for t in top])))
            g = q.gold[0]
            tw = [t for t in top if t in twin_of(g)]
            if tw:
                gaps.append(sc[g] - max(sc[t] for t in tw))
            ordered = sorted(sc.values(), reverse=True)
            top_gaps.append(ordered[0] - ordered[1])
            spans.append(ordered[0] - ordered[-1])
            first = max(sc, key=lambda t: (sc[t], -top.index(t)))
            r1.append(1.0 if first in q.gold else 0.0)
            if top[0] == g and first != g:
                worse += 1
                worse_twin += first in twin_of(g)
                if example is None:
                    example = {"qid": q.qid, "q": q.q, "gold": g, "gold_version": by_id[g].version,
                               "reranked_first": first, "first_version": by_id[first].version,
                               "scores": {g: round(sc[g], 4), first: round(sc[first], 4)}}
        res[model] = {
            "questions_with_twin_in_top10": len(gaps),
            "gold_minus_twin": {"median": round(statistics.median(gaps), 4),
                                "abs_below_0.05": sum(abs(x) < 0.05 for x in gaps),
                                "gold_lower": sum(x < 0 for x in gaps)},
            "top1_minus_top2_median": round(statistics.median(top_gaps), 4),
            "top10_span_median": round(statistics.median(spans), 4),
            "worse": worse, "worse_twin_first": worse_twin,
            "paired_vs_dense_R1": paired_bootstrap(r1, base_r1),
            "by_type_R1": {t: round(sum(x for x, qq in zip(r1, qs) if qq.type == t) / sum(qq.type == t for qq in qs), 4)
                           for t in ("fact", "fault", "version")},
            "worse_example": example,
        }
        print(model, json.dumps(res[model], ensure_ascii=False), flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

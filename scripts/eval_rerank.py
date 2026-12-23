"""重排对照（贯穿语料，整篇成块，120 条问题）。

1. 候选上限曲线：第一阶段（稠密、稀疏）在深度 5/10/20/50 时金标的覆盖率，以及金标名次分布；
2. 重排：bge-reranker-v2-m3 与 bge-reranker-base，候选深度 10 与 20，全集与逐类型；
3. 护栏：重排分数与第一阶段分数按权重混合；
4. 首位变化：重排改变了多少条问题的首位，变好与变坏各多少。

用法：python scripts/eval_rerank.py --out runs/rerank.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402
from prag.rerank import CrossEncoderReranker, blend  # noqa: E402
from prag.retrieval.fusion import ranked  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/rerank.json")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    ids = [c.doc_id for c in chunks]
    text = {c.doc_id: c.text for c in chunks}
    qs = load_evalset(ROOT / "data/eval.jsonl")
    emb = BgeM3Embedder()
    dv, dsp = emb.encode([c.embed_text for c in chunks])
    qv, qsp = emb.encode([q.q for q in qs])
    first = {
        "dense": [dict(zip(ids, (dv @ qv[i]).tolist())) for i in range(len(qs))],
        "sparse": [{d: sum(w * x.get(t, 0.0) for t, w in qsp[i].items()) for d, x in zip(ids, dsp)} for i in range(len(qs))],
    }
    res: dict = {"ceiling": {}, "rank_hist": {}, "baseline": {}, "rerank": {}, "blend": {}, "top1_change": {}}
    for st, maps in first.items():
        orders = [ranked(m) for m in maps]
        ranks = [first_gold_rank([d in q.gold for d in o]) for o, q in zip(orders, qs)]
        res["ceiling"][st] = {k: round(sum(r is not None and r <= k for r in ranks) / len(qs), 4) for k in (1, 2, 5, 10, 20, 50)}
        res["rank_hist"][st] = dict(Counter("1" if r == 1 else "2" if r == 2 else "3-5" if r <= 5 else "6-10" if r <= 10 else ">10" for r in ranks))
        res["baseline"][st] = {"all": summarize(ranks), **{t: summarize([r for r, q in zip(ranks, qs) if q.type == t])
                                                          for t in ("fact", "fault", "version")}}
    print("ceiling", res["ceiling"], res["rank_hist"], flush=True)
    for model in ("BAAI/bge-reranker-base", "BAAI/bge-reranker-v2-m3"):
        rr = CrossEncoderReranker(model)
        for st, maps in first.items():
            for depth in (10, 20):
                ranks, changes = [], Counter()
                blends = defaultdict(list)
                for i, q in enumerate(qs):
                    cand = ranked(maps[i])[:depth]
                    out = rr.rerank(q.q, [(c, text[c]) for c in cand])
                    r = first_gold_rank([d in q.gold for d in out.order])
                    ranks.append(r)
                    b0 = cand[0] in q.gold
                    b1 = out.order[0] in q.gold
                    changes["首位改变"] += cand[0] != out.order[0]
                    changes["变好"] += (not b0) and b1
                    changes["变坏"] += b0 and not b1
                    if depth == 20:
                        fs = {c: maps[i][c] for c in cand}
                        for w in (0.1, 0.3, 0.5, 0.7):
                            blends[w].append(first_gold_rank([d in q.gold for d in blend(fs, out.scores, w)]))
                key = f"{model.split('/')[1]}/{st}/depth{depth}"
                res["rerank"][key] = {"all": summarize(ranks), **{t: summarize([r for r, q in zip(ranks, qs) if q.type == t])
                                                                 for t in ("fact", "fault", "version")}}
                res["top1_change"][key] = dict(changes)
                if blends:
                    res["blend"][key] = {w: summarize(v) for w, v in blends.items()}
                print(key, json.dumps(res["rerank"][key]["all"]), dict(changes), flush=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

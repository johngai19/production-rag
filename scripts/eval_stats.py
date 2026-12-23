"""检索评估的统计判断（贯穿语料，整篇成块）。

1. 逐题结果：稠密、BM25（并列按编号）、稀疏三条单路在 120 条日常集与 40 条保留集上的名次；
2. 单分数区间：bootstrap 与 Wilson；
3. 配对比较：稀疏 vs 稠密、稠密 vs BM25 的配对 bootstrap 与逐题胜负；
4. 分级金标的 nDCG：版本敏感题中同事项另一版本记 1 级、金标记 2 级；
5. 错误集合重合度、难度分层、多重比较与 A/B 样本量；
6. 检索侧拒答阈值：有答案问题与无答案问题的最高分分布。

用法：python scripts/eval_stats.py --out runs/stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize, ndcg_at_k  # noqa: E402
from prag.metrics.stats import (bootstrap_mean, wilson, paired_bootstrap, jaccard, familywise_error,  # noqa: E402
                                two_proportion_sample_size, binomial_halfwidth)
from prag.retrieval import BM25Index  # noqa: E402
from prag.retrieval.fusion import ranked  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/stats.json")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    ids = [c.doc_id for c in chunks]
    emb = BgeM3Embedder()
    dv, dsp = emb.encode([c.embed_text for c in chunks])
    bm = BM25Index([c.embed_text for c in chunks])
    res: dict = {}
    per_q: dict = {}
    for split, path in (("dev", "data/eval.jsonl"), ("holdout", "data/holdout.jsonl")):
        qs = load_evalset(ROOT / path)
        qv, qsp = emb.encode([q.q for q in qs])
        orders = {
            "dense": [ranked(dict(zip(ids, (dv @ qv[i]).tolist()))) for i in range(len(qs))],
            "bm25": [ranked(dict(zip(ids, bm.scores(q.q).tolist()))) for q in qs],
            "sparse": [ranked({d: sum(w * x.get(t, 0.0) for t, w in qsp[i].items()) for d, x in zip(ids, dsp)})
                       for i in range(len(qs))],
        }
        per_q[split] = {}
        res[split] = {}
        for name, os_ in orders.items():
            ranks = [first_gold_rank([d in q.gold for d in o]) for o, q in zip(os_, qs)]
            per_q[split][name] = {"ranks": ranks, "r1": [1.0 if r == 1 else 0.0 for r in ranks],
                                  "rr": [1.0 / r if r else 0.0 for r in ranks], "orders": os_}
            res[split][name] = summarize(ranks)
        res[split]["types"] = dict(Counter(q.type for q in qs))
        if split == "dev":
            dev_qs = qs
    P = per_q["dev"]
    res["intervals"] = {name: {"R@1_bootstrap": bootstrap_mean(v["r1"]),
                               "R@1_wilson": wilson(int(sum(v["r1"])), len(v["r1"])),
                               "R@5_wilson": wilson(sum(1 for r in v["ranks"] if r and r <= 5), len(v["ranks"]))}
                        for name, v in P.items()}
    res["paired"] = {
        "sparse-dense R@1": paired_bootstrap(P["sparse"]["r1"], P["dense"]["r1"]),
        "sparse-dense MRR": paired_bootstrap(P["sparse"]["rr"], P["dense"]["rr"]),
        "dense-bm25 R@1": paired_bootstrap(P["dense"]["r1"], P["bm25"]["r1"]),
        "dense-bm25 MRR": paired_bootstrap(P["dense"]["rr"], P["bm25"]["rr"]),
        "sparse-bm25 R@1": paired_bootstrap(P["sparse"]["r1"], P["bm25"]["r1"]),
        "sparse-bm25 MRR": paired_bootstrap(P["sparse"]["rr"], P["bm25"]["rr"]),
    }
    # 首位错误的形态：排第一的是同型号同事项的另一版本，还是同事项的另一型号，还是其他
    def item_key(d):
        return d.title.replace(d.model, "").strip() if d.doc_type != "procedure" else d.title.split("（")[0]
    forms = {}
    for name in P:
        c = Counter()
        for o, q, r in zip(P[name]["orders"], dev_qs, P[name]["ranks"]):
            if r == 1:
                continue
            g, t = by_id[q.gold[0]], by_id[o[0]]
            if t.model == g.model and item_key(t) == item_key(g):
                c[(q.type, "同型号另一版本")] += 1
            elif item_key(t) == item_key(g):
                c[(q.type, "同事项另一型号")] += 1
            else:
                c[(q.type, "其他")] += 1
        forms[name] = {f"{a}/{b}": v for (a, b), v in sorted(c.items())}
    res["top1_error_forms"] = forms
    diffs = [a - b for a, b in zip(P["dense"]["r1"], P["bm25"]["r1"])]
    m = sum(diffs) / len(diffs)
    sd = (sum((x - m) ** 2 for x in diffs) / (len(diffs) - 1)) ** 0.5
    res["power"] = {"sd_of_diff": round(sd, 3), "se": round(sd / len(diffs) ** 0.5, 3),
                    "min_detectable_approx": round(2.8 * sd / len(diffs) ** 0.5, 3)}
    # 分级金标 nDCG@5：版本题中同事项另一版本记 1 级
    def gains(order, q):
        g = []
        twin = by_id[q.gold[0]].superseded_by or by_id[q.gold[0]].supersedes
        for d in order[:5]:
            g.append(2 if d in q.gold else 1 if (q.type == "version" and d == twin) else 0)
        return g
    nd = {}
    for name in P:
        vals = []
        for o, q in zip(P[name]["orders"], dev_qs):
            if q.type != "version":
                continue
            g = gains(o, q)
            vals.append(ndcg_at_k(g, [2, 1], 5))
        nd[name] = round(sum(vals) / len(vals), 4)
    res["ndcg5_version_graded"] = nd
    err = {n: {q.qid for q, r in zip(dev_qs, P[n]["ranks"]) if r != 1} for n in P}
    res["error_jaccard"] = {"dense|bm25": round(jaccard(err["dense"], err["bm25"]), 3),
                            "dense|sparse": round(jaccard(err["dense"], err["sparse"]), 3),
                            "bm25|sparse": round(jaccard(err["bm25"], err["sparse"]), 3)}
    res["difficulty"] = dict(Counter("易" if r == 1 else "中" if r and r <= 5 else "难" for r in P["dense"]["ranks"]))
    res["familywise_12"] = familywise_error(12)
    res["halfwidth_p075"] = {n: binomial_halfwidth(0.75, n) for n in (60, 120, 240, 480)}
    res["ab_sample_size_20_to_18"] = two_proportion_sample_size(0.20, 0.18)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

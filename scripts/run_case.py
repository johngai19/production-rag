"""案例一的整条管线验收：把各章选定的做法逐项装配，每加一项在日常集（120 条）与保留集（40 条）上测一次。

配置（逐项累加）：
  1 基线：bge-m3 稠密检索，整篇成块；
  2 + 时效：问题不带版本时只在现行版本（未被替代的文档）中检索（第 6 章）；
  3 + 规则抽取与过滤、路由：型号过滤；问题带版本时按版本过滤（不再套用时效）；带故障码或版本号的问题
      走 bge-m3 稀疏检索，其余走稠密检索（第 7 章）；
  4 + 重排：bge-reranker-base 对前 10 名重排（第 8 章）。
过滤之后没有候选（例如问题中的型号不存在）时返回空列表，由生成环节在检索侧拒答，不回退到无过滤的排序。
最终配置走第 9 章的约束生成（prag.generation.answer_with_constraints）：检索侧信号（候选为空、过滤后为空、
稀疏最高分低于 0.30）先于生成拒答；前 3 篇带标题、版本与生效日期组装，结构化输出，逐条校验引用与实体，
不通过重试一次，仍不通过降级。参考日期固定为 2026-12-01。
作答集：保留集 40 条，加第 9 章的 12 条无答案问题。统计按类型的作答、降级、拒答条数与结论包含标准答案的条数；
无答案问题统计拒答与编造（结论中出现数字）的条数。另记录一条请求从抽取到校验的完整路径与各段耗时。
用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/run_case.py --out runs/case.json
      只跑检索：python scripts/run_case.py --no-generation --out runs/case_retrieval.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.generation import RetrievalSignal  # noqa: E402
from prag.generation.pipeline import answer_with_constraints  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402
from prag.metrics.stats import paired_bootstrap  # noqa: E402
from prag.query import FAULT_CODE_RE, extract_by_rule  # noqa: E402
from prag.rerank.cross_encoder import CrossEncoderReranker  # noqa: E402
from prag.retrieval.fusion import ranked  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_query import CachedLLM  # noqa: E402

_WS = re.compile(r"\s+")
THRESHOLD = 0.30          # 稀疏最高分的保守下限：第 9 章有答案问题的最低分是 0.336
REFERENCE_DATE = "2026-12-01"
NO_ANSWER = ([f"HY-K{n} 的润滑油更换周期是多少？" for n in (65, 90, 130, 160)] +
             [f"{m} 的油品化验周期是多少？" for m in ("HY-K55", "HY-B350", "HY-D90", "HY-D200")] +
             [f"{m} 报故障码 {c} 应如何处理？" for m, c in (("HY-K55", "EK12"), ("HY-B200", "EB15"), ("HY-D132", "ED09"),
                                                         ("HY-K75", "EK20"))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/case.json")
    ap.add_argument("--no-generation", action="store_true")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    ids = [d.doc_id for d in docs]
    current = {d.doc_id for d in docs if not d.superseded_by}
    emb = BgeM3Embedder()
    dv, dsp = emb.encode([d.text for d in docs])
    reranker = CrossEncoderReranker("BAAI/bge-reranker-base")
    sets = {"dev": load_evalset(ROOT / "data/eval.jsonl"), "holdout": load_evalset(ROOT / "data/holdout.jsonl")}

    def run(q, stage, trace=None):
        t0 = time.perf_counter()
        qv, qsp = emb.encode([q])
        t1 = time.perf_counter()
        dense = dict(zip(ids, (dv @ qv[0]).tolist()))
        sparse = {i: sum(w * x.get(t, 0.0) for t, w in qsp[0].items()) for i, x in zip(ids, dsp)}
        f = extract_by_rule(q)
        allow = set(ids)
        if stage >= 2 and not f["version"]:
            allow &= current
        if stage >= 3:
            if f["product"]:
                allow &= {i for i in ids if by_id[i].model == f["product"]}
            if f["version"]:
                allow &= {i for i in ids if by_id[i].version == f["version"]}
            scores = sparse if (FAULT_CODE_RE.search(q) or f["version"]) else dense
        else:
            scores = dense
        order = ranked({i: s for i, s in scores.items() if i in allow})     # 过滤后为空就返回空，不回退
        if trace is not None:
            trace.update({"extract": f, "allowed": len(allow),
                          "route": "sparse" if scores is sparse else "dense",
                          "top5": [(i, by_id[i].version, round(scores[i], 4)) for i in order[:5]],
                          "max_sparse": round(max((sparse[i] for i in allow), default=0.0), 4),
                          "ms": {"embed": round((t1 - t0) * 1000, 1), "filter_rank": round((time.perf_counter() - t1) * 1000, 1)}})
        if stage >= 4:
            top = order[:10]
            rr = reranker.rerank(q, [(i, by_id[i].text) for i in top])
            order = rr.order + order[10:]
        return order

    res: dict = {"stages": {}}
    names = {1: "基线（稠密）", 2: "+时效", 3: "+抽取、过滤与路由", 4: "+重排"}
    final_orders, per_q = {}, {}
    for stage in (1, 2, 3, 4):
        for sname, qs in sets.items():
            orders = [run(q.q, stage) for q in qs]
            ranks = [first_gold_rank([d in q.gold for d in o]) for o, q in zip(orders, qs)]
            out = {"all": summarize(ranks)}
            for t in ("fact", "fault", "version"):
                out[t] = summarize([r for r, q in zip(ranks, qs) if q.type == t])
            res["stages"][f"{names[stage]}/{sname}"] = out
            per_q.setdefault(sname, {})[stage] = ranks
            if stage == 4:
                final_orders[sname] = orders
            print(names[stage], sname, json.dumps({k: (v["R@1"], v["MRR"]) for k, v in out.items()}, ensure_ascii=False),
                  flush=True)
    # 门禁：最终配置（第 3 项）相对基线的配对 bootstrap，逐题 R@1 与倒数名次
    def rr(r):
        return 0.0 if r is None else 1.0 / r
    res["gate"] = {}
    for sname, st in per_q.items():
        r1 = paired_bootstrap([float(x == 1) for x in st[3]], [float(x == 1) for x in st[1]])
        mrr = paired_bootstrap([rr(x) for x in st[3]], [rr(x) for x in st[1]])
        res["gate"][sname] = {"R@1": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r1.items()},
                              "MRR": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in mrr.items()}}
    print("gate", json.dumps(res["gate"]), flush=True)
    if not args.no_generation:
        llm = CachedLLM()

        def answer(q_text, trace=None):
            tr = {} if trace is None else trace
            order = run(q_text, 3, tr)
            sig = RetrievalSignal(candidates=len(order) or len(ids), max_score=tr["max_sparse"], filtered_empty=not order)
            t = time.perf_counter()
            a = answer_with_constraints(q_text, [by_id[i] for i in order[:3]], sig, THRESHOLD, llm, REFERENCE_DATE)
            tr["ms"]["generate_and_check"] = round((time.perf_counter() - t) * 1000, 1)
            return a

        def conclusion(a):
            return a.answer.get("conclusion", "") if isinstance(a.answer, dict) else str(a.answer)

        gen = {t: {"n": 0, "answered": 0, "degraded": 0, "refused": 0, "retried": 0, "correct": 0}
               for t in ("fact", "fault", "version")}
        samples = []
        for q in sets["holdout"]:
            a = answer(q.q)
            g = gen[q.type]
            g["n"] += 1
            g[a.status] += 1
            g["retried"] += a.retried
            g["correct"] += a.status == "answered" and _WS.sub("", q.answer) in _WS.sub("", conclusion(a))
            if a.status != "answered" or not _WS.sub("", q.answer) in _WS.sub("", conclusion(a)):
                samples.append({"q": q.q, "status": a.status, "answer": str(a.answer)[:300], "errors": a.errors[:3],
                                "gold": q.answer})
        llm.save()
        na = {"n": 0, "refused_retrieval": 0, "refused_other": 0, "answered_with_number": 0, "answered_no_number": 0,
              "degraded": 0, "triggers": {}}
        for text in NO_ANSWER:
            a = answer(text)
            na["n"] += 1
            if a.status == "refused":
                trig = a.answer.get("retrieval_signal", {}).get("trigger", "") if isinstance(a.answer, dict) else ""
                na["triggers"][trig] = na["triggers"].get(trig, 0) + 1
                na["refused_retrieval" if trig in ("filtered_empty", "no_candidates", "score_below_threshold")
                   else "refused_other"] += 1
            elif a.status == "degraded":
                na["degraded"] += 1
            else:
                na["answered_with_number" if re.search(r"\d", conclusion(a)) else "answered_no_number"] += 1
                samples.append({"q": text, "status": a.status, "answer": str(a.answer)[:300]})
        llm.save()
        # 一条请求的完整路径（保留集中的一条版本敏感问题）
        tq = next(q for q in sets["holdout"] if q.type == "version")
        tr: dict = {"question": tq.q}
        a = answer(tq.q, tr)
        tr.update({"status": a.status, "answer": a.answer, "errors": a.errors, "retried": a.retried,
                   "conflicts": [{"key": c["key"], "mode": c.get("mode")} for c in a.conflicts], "gold": tq.answer})
        res["generation_holdout"] = gen
        res["no_answer"] = na
        res["trace"] = tr
        res["samples"] = samples[:12]
        print("generation", gen, flush=True)
        print("no_answer", na, flush=True)
        print("trace", json.dumps(tr, ensure_ascii=False)[:1500], flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

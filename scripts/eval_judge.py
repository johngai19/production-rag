"""生成质量评估（本地 LFM3-1.7B 作答与裁判）。

1. 取 20 条事实直查与故障处置问题，证据为 BM25 前 3 篇，生成答案；
2. 规则判分（答案包含标准答案字符串）作为参照标签；
3. 模型裁判逐条给出忠实度与正确性，统计与规则标签的一致率与 kappa、解析失败数；
3b. 构造缺陷样本（数值替换、无据添加、答非所问各 6 条），统计裁判在每类上的通过数；
4. 判定者方差：6 条答案在温度 0.7 下各裁判 3 次，统计结论翻转的条数；
5. 抽检样本量：误差 ±5% 与 ±10% 时的样本量，以及有限总体修正。

用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/eval_judge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.judge import JUDGE_PROMPT, parse_verdict, rule_correct, sample_size_proportion, finite_population  # noqa: E402
from prag.metrics.stats import cohen_kappa  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_query import CachedLLM  # noqa: E402
from eval_assembly import PROMPT  # noqa: E402


def main() -> None:
    llm = CachedLLM()
    docs = load_corpus(ROOT / "data/corpus")
    bm = BM25Index([d.text for d in docs])
    qs = [q for q in load_evalset(ROOT / "data/eval.jsonl") if q.type in ("fact", "fault")][:20]
    rows = []
    for q in qs:
        top = [docs[h.idx] for h in bm.search(q.q, 3)]
        ctx = "\n\n".join(f"[E{i}] {d.title}（{d.version}，生效 {d.effective}）\n{d.body.strip()}" for i, d in enumerate(top, 1))
        ans = llm(PROMPT.format(ctx=ctx, q=q.q))
        verdict = parse_verdict(llm(JUDGE_PROMPT.format(evidence=ctx, question=q.q, reference=q.answer, answer=ans)))
        rows.append({"qid": q.qid, "type": q.type, "rule": rule_correct(ans, q.answer), "judge": verdict,
                     "answer": ans[:200], "ctx": ctx})
    parsed = [r for r in rows if r["judge"] is not None]
    agree = sum(r["rule"] == r["judge"]["correct"] for r in parsed)
    res = {"n": len(rows), "parse_failed": len(rows) - len(parsed), "rule_correct": sum(r["rule"] for r in rows),
           "judge_correct": sum(r["judge"]["correct"] for r in parsed), "judge_faithful": sum(r["judge"]["faithful"] for r in parsed),
           "agreement": agree, "kappa": cohen_kappa([r["rule"] for r in parsed], [r["judge"]["correct"] for r in parsed]),
           "by_type": {t: {"n": sum(r["type"] == t for r in parsed),
                           "agree": sum(r["rule"] == r["judge"]["correct"] for r in parsed if r["type"] == t)}
                       for t in ("fact", "fault")},
           "disagreements": [{k: r[k] for k in ("qid", "type", "rule", "judge", "answer")}
                             for r in parsed if r["rule"] != r["judge"]["correct"]][:5]}
    print("judge", json.dumps({k: v for k, v in res.items() if k != "disagreements"}, ensure_ascii=False), flush=True)
    llm.save()

    # 构造缺陷：标签在构造时确定。基底是「根据 [E1]，<标准答案>。」这一忠实且正确的答案。
    facts = [(q, r) for q, r in zip(qs, rows) if q.type == "fact"][:6]
    others = [q for q in load_evalset(ROOT / "data/eval.jsonl") if q.type == "fact"]
    defects = []
    for i, (q, r) in enumerate(facts):
        other = next(o for o in others[i + 7:] + others if o.answer != q.answer and o.answer.split()[-1] == q.answer.split()[-1])
        base = f"根据 [E1]，{q.answer}。"
        defects.append(("数值替换", q, r, f"根据 [E1]，{other.answer}。", {"faithful": False, "correct": False}))
        defects.append(("无据添加", q, r, base + "另外，每次作业后须复测绝缘电阻，阻值不低于 50 MΩ。", {"faithful": False, "correct": True}))
        off = next(o for o in others if o.qid != q.qid and q.q.split()[0] in o.q and o.answer != q.answer)
        defects.append(("答非所问", q, r, f"根据 [E1]，{off.answer}。", {"faithful": None, "correct": False}))
    conf = {}
    for kind, q, r, ans, label in defects:
        v = parse_verdict(llm(JUDGE_PROMPT.format(evidence=r["ctx"], question=q.q, reference=q.answer, answer=ans)))
        c = conf.setdefault(kind, {"n": 0, "parse_failed": 0, "judge_faithful": 0, "judge_correct": 0,
                                   "label": label})
        c["n"] += 1
        if v is None:
            c["parse_failed"] += 1
            continue
        c["judge_faithful"] += v["faithful"]
        c["judge_correct"] += v["correct"]
    res["defects"] = conf
    print("defects", json.dumps(conf, ensure_ascii=False), flush=True)
    llm.save()
    flips = 0
    for r, q in list(zip(rows, qs))[:6]:
        outs = []
        for i in range(3):
            prompt = JUDGE_PROMPT.format(evidence=r["ctx"], question=q.q, reference=q.answer, answer=r["answer"]) + f"\n（第 {i + 1} 次评估）"
            v = parse_verdict(llm.llm(prompt, temperature=0.7))
            outs.append(None if v is None else v["correct"])
        flips += len({o for o in outs if o is not None}) > 1
    res["variance_flips_of_6"] = flips
    res["sample_size"] = {"±5%": sample_size_proportion(0.5, 0.05), "±10%": sample_size_proportion(0.5, 0.10),
                          "±5%_N1000": finite_population(sample_size_proportion(0.5, 0.05), 1000),
                          "±5%_N300": finite_population(sample_size_proportion(0.5, 0.05), 300)}
    print("variance", flips, res["sample_size"], flush=True)
    (ROOT / "runs/judge.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

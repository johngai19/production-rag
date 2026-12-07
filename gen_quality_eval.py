#!/usr/bin/env python3
"""第 12 章生成质量评估：模型裁判与人工标注的一致率。

两步：
  build  生成 15 条真实答案并构造 15 条已知缺陷答案（数值替换、无依据添加、答非所问），
         输出待标注文件；人工按标注规则填写 human_faithful / human_relevant 后运行 judge。
  judge  裁判模型逐条拆断言判定支持与否并打相关性分，与人工标注计算一致率与 kappa。

标注规则（人工）：
  human_faithful=1 当且仅当答案中每个数值、型号、故障码实体都出现在所给证据中，
  且答案包含金标答案的全部实体；任一不满足记 0。
  human_relevant=1 当且仅当答案回应的正是问题所问的事项（型号、事项、版本对应）；
  答成同一设备的另一事项记 0。

用法：OLLAMA_API_KEY=... python gen_quality_eval.py build|judge --out runs/<name>.json
"""
import argparse
import json
import random
import re
from pathlib import Path

from genlib import bm25_rank, context_block, load_docs, run_many, save
from gen_constraints_eval import entities

PROMPT = "你是设备运维知识库问答系统。只能依据下列证据回答问题，给出简短答案。\n\n证据：\n{ctx}\n\n问题：{q}"

JUDGE_PROMPT = """你是评估员。给定问题、证据与待评答案，完成两件事并只输出 JSON：
1. 把答案拆成事实性断言，逐条判断该断言是否能从证据推出，输出 claims 数组，每项含 claim 与 supported（true/false）。
2. 给相关性打分 relevance（1 到 5 的整数）：答案是否回应问题所问的事项。
输出格式：{{"claims": [{{"claim": "...", "supported": true}}], "relevance": 4}}

问题：{q}

证据：
{ctx}

待评答案：{ans}"""


def cmd_build(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = evals[70:100]
    jobs, meta = [], {}
    for e in sel:
        rank = bm25_rank(docs, e["q"])
        top = rank[:5]
        if e["gold"][0] not in top:
            top[-1] = e["gold"][0]
        meta[e["qid"]] = {"ctx_ids": top, "ctx": context_block(top, docs, numbered=False),
                          "gold_answer": e["answer"], "type": e["type"], "q": e["q"]}
        jobs.append((e["qid"], [{"role": "user", "content": PROMPT.format(
            ctx=meta[e["qid"]]["ctx"], q=e["q"])}], 0.0))
    outs = run_many(jobs)
    rng = random.Random(20261206)
    items = []
    genuine = [e for e in sel if isinstance(outs.get(e["qid"]), str)]
    for e in genuine[:15]:
        items.append({"id": f"G{e['qid']}", "kind": "genuine", "q": e["q"],
                      "ctx": meta[e["qid"]]["ctx"], "answer": outs[e["qid"]],
                      "gold_answer": e["answer"]})
    pool = genuine[15:]
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    for i, e in enumerate(pool):
        m = meta[e["qid"]]
        mode = ["swap", "add", "wrong_item"][i % 3]
        base = outs[e["qid"]]
        if mode == "swap":
            nums = re.findall(r"\d+(?:\.\d+)?", m["gold_answer"])
            other = rng.choice([f for f in facts if str(f.get("value")) not in nums and "value" in f])
            ans = base
            for n in nums:
                ans = ans.replace(n, str(other["value"]), 1)
        elif mode == "add":
            ans = base.rstrip("。") + "。另外，该设备每 777 小时须做一次磁粉探伤检测。"
        else:
            sib = next((x for x in sel if x is not e and x["type"] == e["type"]), sel[0])
            ans = outs[sib["qid"]] if isinstance(outs.get(sib["qid"]), str) else base
        items.append({"id": f"C{i+1:02d}-{mode}", "kind": mode, "q": e["q"],
                      "ctx": m["ctx"], "answer": ans, "gold_answer": e["answer"]})
    save({"items": items}, args.out)


def cohen_kappa(pairs):
    n = len(pairs)
    if not n:
        return 0.0
    agree = sum(1 for a, b in pairs if a == b) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((agree - pe) / (1 - pe), 3) if pe < 1 else 1.0


def cmd_judge(args):
    data = json.loads(Path(args.items).read_text(encoding="utf-8"))
    items = data["items"]
    jobs = [(it["id"], [{"role": "user", "content": JUDGE_PROMPT.format(
        q=it["q"], ctx=it["ctx"], ans=it["answer"])}], 0.0) for it in items]
    outs = run_many(jobs)
    rows, f_pairs, r_pairs = [], [], []
    for it in items:
        raw = outs.get(it["id"])
        verdict = None
        if isinstance(raw, str):
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    verdict = json.loads(m.group())
                except Exception:  # noqa: BLE001
                    verdict = None
        if not verdict or "claims" not in verdict:
            rows.append({"id": it["id"], "judge_parse_failed": True})
            continue
        claims = verdict["claims"]
        judge_faithful = int(all(c.get("supported") for c in claims)) if claims else 1
        judge_rel = int(verdict.get("relevance", 0) >= 4)
        hf, hr = it.get("human_faithful"), it.get("human_relevant")
        if hf is not None:
            f_pairs.append((hf, judge_faithful))
        if hr is not None:
            r_pairs.append((hr, judge_rel))
        rows.append({"id": it["id"], "kind": it["kind"], "human_faithful": hf,
                     "judge_faithful": judge_faithful, "human_relevant": hr,
                     "judge_relevance": verdict.get("relevance"),
                     "n_claims": len(claims),
                     "n_unsupported": sum(1 for c in claims if not c.get("supported"))})
    agg = {
        "n_judged": len(f_pairs),
        "faithful_agreement": round(sum(1 for a, b in f_pairs if a == b) / max(1, len(f_pairs)), 3),
        "faithful_kappa": cohen_kappa(f_pairs),
        "relevance_agreement": round(sum(1 for a, b in r_pairs if a == b) / max(1, len(r_pairs)), 3),
        "relevance_kappa": cohen_kappa(r_pairs),
        "confusion_faithful": {
            "tp": sum(1 for a, b in f_pairs if a == 1 and b == 1),
            "tn": sum(1 for a, b in f_pairs if a == 0 and b == 0),
            "fp": sum(1 for a, b in f_pairs if a == 0 and b == 1),
            "fn": sum(1 for a, b in f_pairs if a == 1 and b == 0)},
    }
    save({"model": "deepseek-v4.1-flash", "agg": agg, "rows": rows}, args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "judge"])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--items", default="runs/judge-items.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": cmd_build, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    main()

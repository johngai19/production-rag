#!/usr/bin/env python3
"""第 12 章裁判一致性扩样：把校准样本从 30 条扩到 60 条。

新增 30 条取自评估集 Q041–Q070（原 30 条为 Q071–Q100），构造规则与
gen_quality_eval.py 完全一致：15 条正常生成 + 15 条构造缺陷
（数值替换、无据添加、答非所问各 5 条）。
人工标注规则与原轮相同（实体出处口径），由规则程序执行：
  faithful=1 当且仅当答案每个数值/型号/故障码实体都出现在证据中，
  且答案包含金标答案的全部实体。
  relevant：正常、数值替换、无据添加记 1，答非所问记 0。
另设第二标注者 B 用独立实现（逐句实体检查）对全部 60 条复标，
输出标注者间一致率与 kappa 的计算实例数据。

用法：OLLAMA_API_KEY=... python judge_expand.py build|judge|agree
"""
import argparse
import json
import random
import re
from pathlib import Path

from genlib import bm25_rank, context_block, load_docs, run_many, save
from gen_constraints_eval import entities
from gen_quality_eval import JUDGE_PROMPT, PROMPT, cohen_kappa

BASE = Path(__file__).parent


def label_faithful(answer, ctx, gold_answer):
    ans_e = entities(answer)
    ctx_e = entities(ctx)
    gold_e = entities(gold_answer)
    return int(ans_e <= ctx_e and gold_e <= ans_e)


def label_faithful_b(answer, ctx, gold_answer):
    """第二标注者：逐句检查实体出处，再查金标覆盖（独立实现）。"""
    ctx_e = entities(ctx)
    for s in re.split(r"[。！？\n]", answer):
        s = re.sub(r"^\s*\d+[.、)]\s*", "", s)
        if s.strip() and not entities(s) <= ctx_e:
            return 0
    gold_norm = re.sub(r"\s+", "", gold_answer)
    ans_norm = re.sub(r"\s+", "", answer)
    if gold_norm and gold_norm not in ans_norm and not entities(gold_answer) <= entities(answer):
        return 0
    return 1


def cmd_build(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = evals[40:70]
    jobs, meta = [], {}
    for e in sel:
        rank = bm25_rank(docs, e["q"])
        top = rank[:5]
        if e["gold"][0] not in top:
            top[-1] = e["gold"][0]
        meta[e["qid"]] = {"ctx": context_block(top, docs, numbered=False),
                          "gold_answer": e["answer"]}
        jobs.append((e["qid"], [{"role": "user", "content": PROMPT.format(
            ctx=meta[e["qid"]]["ctx"], q=e["q"])}], 0.0))
    outs = run_many(jobs)
    rng = random.Random(20261207)
    items = []
    genuine = [e for e in sel if isinstance(outs.get(e["qid"]), str)]
    for e in genuine[:15]:
        it = {"id": f"G{e['qid']}", "kind": "genuine", "q": e["q"],
              "ctx": meta[e["qid"]]["ctx"], "answer": outs[e["qid"]],
              "gold_answer": e["answer"]}
        it["human_faithful"] = label_faithful(it["answer"], it["ctx"], it["gold_answer"])
        it["human_relevant"] = 1
        items.append(it)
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
        it = {"id": f"C{16+i:02d}-{mode}", "kind": mode, "q": e["q"],
              "ctx": m["ctx"], "answer": ans, "gold_answer": e["answer"]}
        it["human_faithful"] = label_faithful(ans, m["ctx"], e["answer"])
        it["human_relevant"] = 0 if mode == "wrong_item" else 1
        items.append(it)
    save({"items": items}, args.out)
    print("built", len(items), "genuine_faithful",
          sum(it["human_faithful"] for it in items if it["kind"] == "genuine"))


def cmd_judge(args):
    old = json.loads(Path("runs/judge-items.json").read_text(encoding="utf-8"))["items"]
    new = json.loads(Path(args.items).read_text(encoding="utf-8"))["items"]
    items = old + new
    save({"items": items}, "runs/judge-items-60.json")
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
            rows.append({"id": it["id"], "kind": it["kind"], "judge_parse_failed": True})
            continue
        claims = verdict["claims"]
        jf = int(all(c.get("supported") for c in claims)) if claims else 1
        jr = int(verdict.get("relevance", 0) >= 4)
        hf, hr = it.get("human_faithful"), it.get("human_relevant")
        if hf is not None:
            f_pairs.append((hf, jf))
        if hr is not None:
            r_pairs.append((hr, jr))
        rows.append({"id": it["id"], "kind": it["kind"], "human_faithful": hf,
                     "judge_faithful": jf, "human_relevant": hr,
                     "judge_relevance": verdict.get("relevance"),
                     "n_claims": len(claims),
                     "n_unsupported": sum(1 for c in claims if not c.get("supported"))})

    def agg(pairs):
        return {"n": len(pairs),
                "agreement": round(sum(1 for a, b in pairs if a == b) / max(1, len(pairs)), 3),
                "kappa": cohen_kappa(pairs),
                "tp": sum(1 for a, b in pairs if a == 1 and b == 1),
                "tn": sum(1 for a, b in pairs if a == 0 and b == 0),
                "fp": sum(1 for a, b in pairs if a == 0 and b == 1),
                "fn": sum(1 for a, b in pairs if a == 1 and b == 0)}

    # 蕴含口径对照：人工忠实定义改派生数值可推出即算支持，
    # 操作化为把 A 标注中仅因派生数值判 0 的正常答案改判 1 需逐条复核，
    # 这里给出可复算的派生量：出处口径与裁判分歧条目清单。
    disagree = [r["id"] for r in rows if r.get("human_faithful") is not None
                and r["human_faithful"] != r["judge_faithful"]]
    out = {"model": "deepseek-v4.1-flash", "n_items": len(items),
           "n_parse_failed": sum(1 for r in rows if r.get("judge_parse_failed")),
           "faithful": agg(f_pairs), "relevance": agg(r_pairs),
           "faithful_disagree_ids": disagree, "rows": rows}
    save(out, args.out)


def cmd_agree(args):
    items = json.loads(Path("runs/judge-items-60.json").read_text(encoding="utf-8"))["items"]
    pairs, rows = [], []
    for it in items:
        b = label_faithful_b(it["answer"], it["ctx"], it["gold_answer"])
        pairs.append((it["human_faithful"], b))
        rows.append({"id": it["id"], "kind": it["kind"],
                     "annotator_a": it["human_faithful"], "annotator_b": b})
    out = {"n": len(pairs),
           "agreement": round(sum(1 for a, b in pairs if a == b) / len(pairs), 3),
           "kappa": cohen_kappa(pairs),
           "both_faithful": sum(1 for a, b in pairs if a == 1 and b == 1),
           "both_unfaithful": sum(1 for a, b in pairs if a == 0 and b == 0),
           "a_only": sum(1 for a, b in pairs if a == 1 and b == 0),
           "b_only": sum(1 for a, b in pairs if a == 0 and b == 1),
           "rows": rows}
    save(out, args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "judge", "agree"])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--items", default="runs/judge-items-new30.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": cmd_build, "judge": cmd_judge, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    main()

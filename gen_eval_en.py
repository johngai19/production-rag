#!/usr/bin/env python3
"""由同一事实表派生英文评估集（120 条），与 eval.jsonl 同分布同金标口径，
用于跨语言检索对照：英文查询检索中文语料。采样种子与 gen_eval.py 相同，
抽到的事实条目与中文版一一对应，answer 字段保留中文答案字符串，
以便复用块级金标派生（含答案字符串即金标块）。

用法：python gen_eval_en.py --corpus corpus --out eval_en.jsonl
"""
import argparse
import json
import random
from pathlib import Path

ITEM_EN = {
    "润滑油更换": "lubricating oil change",
    "油气分离滤芯更换": "oil-gas separator element replacement",
    "空气滤芯清洁": "air filter cleaning",
    "冷却液更换": "coolant change",
    "皮带张紧检查": "belt tension check",
    "绝缘电阻复测": "insulation resistance retest",
}
UNIT_EN = {"小时": "hours", "个月": "months"}
PART_EN = {
    "地脚螺栓": "anchor",
    "法兰螺栓": "flange",
    "端盖螺栓": "end cover",
    "联轴器螺栓": "coupling",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--out", default="eval_en.jsonl")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = random.Random(args.seed)

    maint = [f for f in facts if f["kind"] == "maint" and f["version"] == "V3.0"]
    torque = [f for f in facts if f["kind"] == "torque"]
    faults = [f for f in facts if f["kind"] == "fault"]

    qs: list[dict] = []
    for f in rng.sample(maint, 30):
        qs.append({"q": f"What is the {ITEM_EN[f['item']]} interval for the {f['product']}?",
                   "gold": [f["doc_id"]], "type": "fact",
                   "answer": f"{f['value']} {f['unit']}"})
    for f in rng.sample(torque, 30):
        qs.append({"q": f"What tightening torque is specified for the {PART_EN[f['part']]} bolts of the {f['product']}?",
                   "gold": [f["doc_id"]], "type": "fact",
                   "answer": f"{f['value']} N·m"})
    for f in rng.sample(faults, 30):
        qs.append({"q": f"How should fault code {f['code']} on the {f['product']} be handled?",
                   "gold": [f["doc_id"]], "type": "fault",
                   "answer": f["fix"]})
    maint_v21 = [f for f in facts if f["kind"] == "maint" and f["version"] == "V2.1"]
    for f in rng.sample(maint_v21, 30):
        qs.append({"q": f"According to the V2.1 manual, what is the {ITEM_EN[f['item']]} interval for the {f['product']}?",
                   "gold": [f["doc_id"]], "type": "version",
                   "answer": f"{f['value']} {f['unit']}"})
    rng.shuffle(qs)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i, q in enumerate(qs, 1):
            q["qid"] = f"E{i:03d}"
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"eval_en={len(qs)} by_type={dict(Counter(q['type'] for q in qs))}")


if __name__ == "__main__":
    main()

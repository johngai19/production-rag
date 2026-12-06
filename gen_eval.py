#!/usr/bin/env python3
"""由事实表派生评估集（120 条）。

三类问题：事实直查（60）、故障处置（30）、版本敏感（30）。每条标注应命中的
文档编号（gold doc），检索评估以文档级 Recall@k 与 MRR 计算。版本敏感类问题
显式指定版本，金标只认对应版本文档，用来测过滤与版本意识。

用法：python gen_eval.py --corpus corpus --out eval.jsonl
"""
import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--out", default="eval.jsonl")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = random.Random(args.seed)
    by_doc: dict[str, list[dict]] = {}
    for f in facts:
        by_doc.setdefault(f["doc_id"], []).append(f)

    qs: list[dict] = []
    maint = [f for f in facts if f["kind"] == "maint" and f["version"] == "V3.0"]
    torque = [f for f in facts if f["kind"] == "torque"]
    faults = [f for f in facts if f["kind"] == "fault"]

    for f in rng.sample(maint, 30):
        qs.append({"q": f"{f['product']} 的{f['item']}周期是多少？",
                   "gold": [f["doc_id"]], "type": "fact",
                   "answer": f"{f['value']} {f['unit']}"})
    for f in rng.sample(torque, 30):
        qs.append({"q": f"{f['product']} 的{f['part']}紧固扭矩应为多少？",
                   "gold": [f["doc_id"]], "type": "fact",
                   "answer": f"{f['value']} N·m"})
    for f in rng.sample(faults, 30):
        qs.append({"q": f"{f['product']} 报故障码 {f['code']}（{f['name']}）应如何处理？",
                   "gold": [f["doc_id"]], "type": "fault",
                   "answer": f["fix"]})
    maint_v21 = [f for f in facts if f["kind"] == "maint" and f["version"] == "V2.1"]
    for f in rng.sample(maint_v21, 30):
        qs.append({"q": f"按 V2.1 版手册，{f['product']} 的{f['item']}周期是多少？",
                   "gold": [f["doc_id"]], "type": "version",
                   "answer": f"{f['value']} {f['unit']}"})
    rng.shuffle(qs)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i, q in enumerate(qs, 1):
            q["qid"] = f"Q{i:03d}"
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"eval={len(qs)} by_type={dict(Counter(q['type'] for q in qs))}")


if __name__ == "__main__":
    main()

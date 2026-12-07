#!/usr/bin/env python3
"""由评估集派生查询处理实验用的两个变体集（确定性变换，无模型参与）。

- colloquial：把书面问法换成口语说法（术语口语化、问句口语化），型号、故障码、
  版本号等标识符保留。模拟用户说法与文档术语不一致的情形。
- composite：把同一型号的两条 fact 问题拼成一条复合问题，金标为两篇文档。
  模拟一条问题里含两个并列子问题、需要分解的情形。

用法：python gen_query_variants.py --eval eval.jsonl --out runs/query-variants.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SWAPS = [
    (r"紧固扭矩应为多少？", "要拧到多紧？"),
    (r"更换周期是多少？", "多久换一次？"),
    (r"复测周期是多少？", "多久复测一次？"),
    (r"检查周期是多少？", "多久检查一次？"),
    (r"清洁周期是多少？", "多久清洁一次？"),
    (r"应如何处理？", "该怎么处理？"),
    (r"按 (V[\d.]+) 版手册，", r"\1 那版手册里，"),
]


def colloquialize(q: str) -> str:
    out = q
    for pat, rep in SWAPS:
        out = re.sub(pat, rep, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/query-variants.json")
    args = ap.parse_args()

    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    colloquial = [{"qid": e["qid"], "type": e["type"], "q": colloquialize(e["q"]),
                   "q_orig": e["q"], "gold": e["gold"]} for e in evals]

    by_product: dict[str, list[dict]] = defaultdict(list)
    for e in evals:
        if e["type"] == "fact":
            m = re.search(r"HY-[A-Z]\d+", e["q"])
            if m:
                by_product[m.group(0)].append(e)
    composite = []
    for product, items in sorted(by_product.items()):
        for i in range(0, len(items) - 1, 2):
            a, b = items[i], items[i + 1]
            body = lambda q: re.sub(r"(?:应为|是)?多少？$", "", q)
            composite.append({
                "qid": f"C{len(composite) + 1:02d}", "type": "composite",
                "q": f"{body(a['q'])}；{body(b['q'])}，分别是多少？",
                "parts": [a["q"], b["q"]],
                "gold": a["gold"] + b["gold"]})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"colloquial": colloquial, "composite": composite},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"colloquial={len(colloquial)} composite={len(composite)} -> {args.out}")
    for r in colloquial[:3]:
        print(" ", r["q_orig"], "=>", r["q"])
    for r in composite[:2]:
        print(" ", r["q"], r["gold"])


if __name__ == "__main__":
    main()

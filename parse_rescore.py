#!/usr/bin/env python3
"""对 parse_specials.py 保存的原始提取文本重新计分。

计分前把每行空白归一化（连续空白压成单个空格），消除 Markdown 表格
单元格填充空格对「同行共现」判定的影响。指标定义与 parse_compare2.py
一致，结果覆盖写入 runs/parse-specials.json。

用法：python parse_rescore.py --work runs/special --md corpus --out runs/parse-specials.json
"""
import argparse
import json
import re
from pathlib import Path

from parse_compare2 import order_score, probes


def norm_lines(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]


def row_fidelity(text: str, rows: list[tuple[str, str]]) -> float:
    lines = norm_lines(text)
    ok = sum(1 for head, val in rows if any(head in ln and val in ln for ln in lines))
    return round(ok / max(1, len(rows)), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/special")
    ap.add_argument("--md", default="corpus")
    ap.add_argument("--out", default="runs/parse-specials.json")
    args = ap.parse_args()
    work = Path(args.work)
    facts = [json.loads(l) for l in (Path(args.md) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    torque = [f for f in facts if f["kind"] == "torque"]
    markers = [f"编号 L{i}" for i in range(1, 7)] + [f"编号 R{i}" for i in range(1, 7)]
    table_md = (work / "table-source.md")
    names = ("pymupdf", "pymupdf_sorted", "docling", "unstructured")
    table_res, col_res = {}, {}
    for n in names:
        t = (work / f"table-{n}.txt").read_text(encoding="utf-8")
        table_res[n] = {
            "row_fidelity_model_value_same_line": row_fidelity(t, [(f["product"], str(f["value"])) for f in torque]),
            "row_fidelity_model_part_value_same_line": row_fidelity(t, [(f"{f['product']} | {f['part']}", str(f["value"])) for f in torque]),
        }
        c = (work / f"columns-{n}.txt").read_text(encoding="utf-8")
        col_res[n] = {"order_score": order_score(c, markers)}
    summary = {"table_doc_rows": len(torque), "table_doc": table_res, "columns_doc": col_res,
               "note": "scores recomputed from saved raw texts with whitespace-normalized lines"}
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

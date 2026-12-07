#!/usr/bin/env python3
"""专门文档解析对照：只跑表格密集与双栏两份专门文档，四解析器全测。

与 parse_compare2.py 的区别是范围：专门文档是本章新增证据的主体，单独成脚本
便于快速复跑。指标定义与 parse_compare2.py 一致。

用法：python parse_specials.py --md corpus --out runs/parse-specials.json
"""
import argparse
import json
from pathlib import Path

from parse_compare2 import build_special_pdfs, order_score, probes, row_fidelity


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="corpus")
    ap.add_argument("--work", default="runs/special")
    ap.add_argument("--out", default="runs/parse-specials.json")
    args = ap.parse_args()

    import fitz
    from docling.document_converter import DocumentConverter
    from unstructured.partition.pdf import partition_pdf

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    special = build_special_pdfs(work, Path(args.md) / "facts.jsonl")
    converter = DocumentConverter()

    def run(pdf: Path) -> dict:
        doc = fitz.open(pdf)
        out = {
            "pymupdf": "\n".join(p.get_text() for p in doc),
            "pymupdf_sorted": "\n".join(p.get_text(sort=True) for p in doc),
            "docling": converter.convert(str(pdf)).document.export_to_markdown(),
        }
        els = partition_pdf(filename=str(pdf), strategy="fast")
        out["unstructured"] = "\n".join(e.text for e in els)
        out["unstructured_categories"] = sorted({e.category for e in els})
        return out

    names = ("pymupdf", "pymupdf_sorted", "docling", "unstructured")
    ttexts = run(work / "SPECIAL-TABLE.pdf")
    for n in names:
        (work / f"table-{n}.txt").write_text(ttexts[n], encoding="utf-8")
    table_res = {}
    for n in names:
        table_res[n] = {
            "row_fidelity_model_value_same_line": row_fidelity(ttexts[n], [(p, v) for p, part, v in special["table_gold_rows"]]),
            "row_fidelity_model_part_value_same_line": row_fidelity(ttexts[n], [(f"{p} | {part}", v) for p, part, v in special["table_gold_rows"]]),
            "probe_recall": round(sum(1 for g in probes(special["table_md"]) if g in ttexts[n]) / max(1, len(probes(special["table_md"]))), 4),
            "sample_excerpt": ttexts[n][:400],
        }
    ctexts = run(work / "SPECIAL-COLUMNS.pdf")
    for n in names:
        (work / f"columns-{n}.txt").write_text(ctexts[n], encoding="utf-8")
    col_res = {n: {"order_score": order_score(ctexts[n], special["column_markers"]),
                   "sample_excerpt": ctexts[n][:400]} for n in names}
    summary = {"table_doc_rows": len(special["table_gold_rows"]), "table_doc": table_res, "columns_doc": col_res}
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {n: {kk: vv for kk, vv in v.items() if kk != "sample_excerpt"} for n, v in val.items()} if isinstance(val, dict) else val for k, val in summary.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""解析对照：同一批 PDF 分别用 PyMuPDF 与 Docling 提取，与 Markdown 原文比对。

比对口径：以原文中的事实串（数值加单位）为探针，统计每个解析器提取文本中
命中的比例；另统计表格行文本是否成行保留。结果写入 runs/parse-compare.json。

用法：python parse_compare.py --md corpus --pdf corpus-pdf --out runs/parse-compare.json
"""
import argparse
import json
import re
from pathlib import Path


def probes(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?\s?(?:小时|个月|N·m|MPa|Ω|mm|mg/m³|kW|dB\(A\))", text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="corpus")
    ap.add_argument("--pdf", default="corpus-pdf")
    ap.add_argument("--out", default="runs/parse-compare.json")
    args = ap.parse_args()

    import fitz  # PyMuPDF
    from docling.document_converter import DocumentConverter

    md_by_stem = {p.stem: p.read_text(encoding="utf-8") for p in Path(args.md).rglob("*.md")}
    converter = DocumentConverter()
    rows = []
    for pdf in sorted(Path(args.pdf).glob("*.pdf")):
        original = md_by_stem[pdf.stem]
        gold = probes(original)
        doc = fitz.open(pdf)
        pymupdf_text = "\n".join(page.get_text() for page in doc)
        docling_text = converter.convert(str(pdf)).document.export_to_markdown()
        rows.append({
            "doc": pdf.stem,
            "probes": len(gold),
            "pymupdf_hit": sum(1 for g in gold if g in pymupdf_text),
            "docling_hit": sum(1 for g in gold if g in docling_text),
            "table_row_kept_pymupdf": "额定功率" in pymupdf_text and "55" in pymupdf_text,
            "table_row_kept_docling": "| 额定功率" in docling_text or "额定功率 |" in docling_text,
        })
    tot = {k: sum(r[k] for r in rows) for k in ("probes", "pymupdf_hit", "docling_hit")}
    summary = {"docs": len(rows),
               "probe_recall_pymupdf": round(tot["pymupdf_hit"] / max(1, tot["probes"]), 4),
               "probe_recall_docling": round(tot["docling_hit"] / max(1, tot["probes"]), 4),
               "rows": rows}
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:1200])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

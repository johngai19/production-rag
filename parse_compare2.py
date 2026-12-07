#!/usr/bin/env python3
"""解析对照加厚版：三解析器 x 三类文档。

文档集：
- corpus-pdf/ 既有 12 篇语料 PDF（单栏、正文加参数表）；
- 专门生成的表格密集文档（9 型号 x 4 部位扭矩矩阵表，事实来自 facts.jsonl）；
- 专门生成的双栏文档（左右栏各 6 个带序号的段落，测阅读顺序）。

解析器：PyMuPDF（get_text 默认序与 sort=True 两档）、Docling、Unstructured（fast 策略）。
指标：探针命中率（数值加单位）、表格行保真（行标题与数值同行共现的比例）、
标题保全（标题文本是否以标题形态出现）、双栏阅读顺序（序号段落的 Kendall 顺序得分）。

用法：python parse_compare2.py --md corpus --pdf corpus-pdf --out runs/parse-compare-v2.json
依赖：pymupdf、docling、unstructured、weasyprint、markdown。
"""
import argparse
import itertools
import json
import re
from pathlib import Path

PROBE_RE = r"\d+(?:\.\d+)?\s?(?:小时|个月|N·m|MPa|Ω|mm|mg/m³|kW|dB\(A\))"


def probes(text: str) -> list[str]:
    return re.findall(PROBE_RE, text)


def row_fidelity(text: str, rows: list[tuple[str, str]]) -> float:
    """表格行保真：行标题与数值出现在同一行（或同一 Markdown 表格行）内的比例。"""
    lines = text.splitlines()
    ok = 0
    for head, val in rows:
        if any(head in ln and val in ln for ln in lines):
            ok += 1
    return round(ok / max(1, len(rows)), 4)


def order_score(text: str, markers: list[str]) -> float:
    """阅读顺序得分：markers 在文本中出现位置的逆序对占比的补。

    查找前先去除全部空白：提取文本中的换行会把标记字符串从中间断开，
    不归一化会把排版换行误判为顺序错误。
    """
    flat = re.sub(r"\s+", "", text)
    pos = []
    for m in markers:
        i = flat.find(re.sub(r"\s+", "", m))
        if i < 0:
            return 0.0
        pos.append(i)
    inv = sum(1 for a, b in itertools.combinations(pos, 2) if a > b)
    total = len(pos) * (len(pos) - 1) / 2
    return round(1 - inv / max(1, total), 4)


def build_special_pdfs(work: Path, facts_path: Path) -> dict:
    import markdown
    import weasyprint

    facts = [json.loads(l) for l in facts_path.read_text(encoding="utf-8").splitlines()]
    torque = [f for f in facts if f["kind"] == "torque"]
    rows_md = ["| 型号 | 部位 | 紧固扭矩 |", "|---|---|---|"]
    gold_rows = []
    for f in torque:
        rows_md.append(f"| {f['product']} | {f['part']} | {f['value']} N·m |")
        gold_rows.append((f["product"], f["part"], f"{f['value']}"))
    table_md = (
        "# 紧固扭矩汇总表\n\n本表汇总全部九个型号四个部位的紧固扭矩，现行有效。\n\n"
        + "\n".join(rows_md)
        + "\n\n注：通告发布后以通告数值为准，本表每季度与通告核对一次。\n"
    )
    css = ("@page { size: A4; margin: 2cm; } body { font-family: 'Noto Sans CJK SC', sans-serif;"
           " font-size: 11pt; line-height: 1.6; } table { border-collapse: collapse; }"
           " td, th { border: 1px solid #666; padding: 2px 8px; }")
    html = markdown.markdown(table_md, extensions=["tables"])
    weasyprint.HTML(string=f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}</body></html>").write_pdf(work / "SPECIAL-TABLE.pdf")

    left = [f"左栏第{i}段。空压机日常点检包括油位、油温与排气压力三项读数，读数记录保留 90 天，编号 L{i}。" for i in range(1, 7)]
    right = [f"右栏第{i}段。工业泵巡检包括振动、噪声与密封泄漏三项检查，检查结果写入巡检表，编号 R{i}。" for i in range(1, 7)]
    col_html = "".join(f"<p>{p}</p>" for p in left + right)
    css2 = ("@page { size: A4; margin: 2cm; } body { font-family: 'Noto Sans CJK SC', sans-serif;"
            " font-size: 11pt; line-height: 1.6; column-count: 2; column-gap: 2em; }")
    weasyprint.HTML(string=f"<html><head><meta charset='utf-8'><style>{css2}</style></head><body><h1>点检与巡检要点</h1>{col_html}</body></html>").write_pdf(work / "SPECIAL-COLUMNS.pdf")
    markers = [f"编号 L{i}" for i in range(1, 7)] + [f"编号 R{i}" for i in range(1, 7)]
    return {"table_gold_rows": gold_rows, "column_markers": markers, "table_md": table_md}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="corpus")
    ap.add_argument("--pdf", default="corpus-pdf")
    ap.add_argument("--work", default="runs/special")
    ap.add_argument("--out", default="runs/parse-compare-v2.json")
    args = ap.parse_args()

    import fitz
    from docling.document_converter import DocumentConverter
    from unstructured.partition.pdf import partition_pdf

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    special = build_special_pdfs(work, Path(args.md) / "facts.jsonl")
    converter = DocumentConverter()

    def run_parsers(pdf: Path) -> dict:
        doc = fitz.open(pdf)
        pm_default = "\n".join(p.get_text() for p in doc)
        pm_sorted = "\n".join(p.get_text(sort=True) for p in doc)
        dl = converter.convert(str(pdf)).document.export_to_markdown()
        try:
            els = partition_pdf(filename=str(pdf), strategy="fast")
            un = "\n".join(e.text for e in els)
            un_titles = sum(1 for e in els if e.category == "Title")
        except Exception as exc:  # 记录失败形态本身
            un, un_titles = f"__ERROR__ {exc}", -1
        return {"pymupdf": pm_default, "pymupdf_sorted": pm_sorted, "docling": dl,
                "unstructured": un, "unstructured_titles": un_titles}

    md_by_stem = {p.stem: p.read_text(encoding="utf-8") for p in Path(args.md).rglob("*.md")}
    corpus_rows = []
    for pdf in sorted(Path(args.pdf).glob("*.pdf")):
        gold = probes(md_by_stem[pdf.stem])
        texts = run_parsers(pdf)
        row = {"doc": pdf.stem, "probes": len(gold)}
        for name in ("pymupdf", "pymupdf_sorted", "docling", "unstructured"):
            row[f"recall_{name}"] = round(sum(1 for g in gold if g in texts[name]) / max(1, len(gold)), 4)
        title_line = md_by_stem[pdf.stem].splitlines()[0].lstrip("# ").strip()
        row["title_marked_docling"] = any(ln.startswith("#") and title_line[:8] in ln for ln in texts["docling"].splitlines())
        row["unstructured_titles"] = texts["unstructured_titles"]
        corpus_rows.append(row)

    # 表格密集文档
    ttexts = run_parsers(work / "SPECIAL-TABLE.pdf")
    gold_rows3 = [(f"{p} | {part}", v) for p, part, v in special["table_gold_rows"]]
    table_res = {}
    for name in ("pymupdf", "pymupdf_sorted", "docling", "unstructured"):
        table_res[name] = {
            "row_fidelity_model_part_value_same_line": row_fidelity(ttexts[name], [(f"{p}", v) for p, part, v in special["table_gold_rows"]]),
            "row_fidelity_full": row_fidelity(ttexts[name], gold_rows3),
            "probe_recall": round(sum(1 for g in probes(special["table_md"]) if g in ttexts[name]) / max(1, len(probes(special["table_md"]))), 4),
        }

    # 双栏文档
    ctexts = run_parsers(work / "SPECIAL-COLUMNS.pdf")
    col_res = {name: {"order_score": order_score(ctexts[name], special["column_markers"])}
               for name in ("pymupdf", "pymupdf_sorted", "docling", "unstructured")}

    def agg(rows, key):
        return round(sum(r[key] for r in rows) / max(1, len(rows)), 4)

    summary = {
        "corpus_docs": len(corpus_rows),
        "corpus_mean_recall": {n: agg(corpus_rows, f"recall_{n}") for n in ("pymupdf", "pymupdf_sorted", "docling", "unstructured")},
        "corpus_title_marked_docling_rate": agg(corpus_rows, "title_marked_docling"),
        "table_doc": table_res,
        "columns_doc": col_res,
        "rows": corpus_rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

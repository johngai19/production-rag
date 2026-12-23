"""HTML、DOCX 与 Excel 的转换对照。

构造同一篇手册内容的三种来源：带站点外框（导航、侧栏推荐、页脚）的 HTML、
带样式标题与原生表格的 DOCX、带纵向合并单元格的 Excel 扭矩表，分别用
MarkItDown、Unstructured 转换，检查标题形态、表格行与外框噪声的去向；
Excel 表按行渲染成陈述句。

用法：python scripts/convert_compare.py --work runs/convert_work
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.parsing.office import (fill_merged_down, html_elements, html_to_markdown,  # noqa: E402
                                 read_xlsx_rows, render_rows)
from prag.parsing.probes import row_fidelity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOISE = ["网站首页", "产品中心", "联系我们", "相关推荐", "版权所有"]


def torque_rows(model: str) -> list[tuple[str, str]]:
    docs = [d for d in load_corpus(ROOT / "data/corpus") if d.doc_type == "notice" and d.model == model]
    out = []
    for d in docs:
        part = d.title.split()[2].replace("紧固扭矩的服务通告", "")
        value = d.sections[1][1].split("调整为 ")[1].split("，")[0]
        out.append((part, value))
    return out


def build_html(path: Path, rows) -> None:
    trs = "".join(f"<tr><td>{p}</td><td>{v}</td></tr>" for p, v in rows)
    path.write_text(f"""<html><head><meta charset="utf-8"></head><body>
<nav><a href="/">网站首页</a> <a href="/p">产品中心</a> <a href="/c">联系我们</a></nav>
<aside>相关推荐：HY-K75 空压机选型指南</aside>
<main><h1>HY-B350 工业泵维护手册 紧固要求</h1>
<h2>适用范围</h2><p>本节适用于 HY-B350 工业泵的螺栓紧固作业。</p>
<h2>紧固扭矩</h2><table><tr><th>部位</th><th>紧固扭矩</th></tr>{trs}</table></main>
<footer>© 衡岳重工 版权所有</footer></body></html>""", encoding="utf-8")


def build_docx(path: Path, rows) -> None:
    from docx import Document as Docx

    doc = Docx()
    doc.add_heading("HY-B350 工业泵维护手册 紧固要求", level=1)
    doc.add_heading("适用范围", level=2)
    doc.add_paragraph("本节适用于 HY-B350 工业泵的螺栓紧固作业。")
    doc.add_heading("紧固扭矩", level=2)
    t = doc.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "部位", "紧固扭矩"
    for p, v in rows:
        c = t.add_row().cells
        c[0].text, c[1].text = p, v
    doc.save(path)


def build_xlsx(path: Path, models: list[str]) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["型号", "部位", "紧固扭矩"])
    r = 2
    for m in models:
        rows = torque_rows(m)
        for i, (p, v) in enumerate(rows):
            ws.append([m if i == 0 else None, p, v])
        ws.merge_cells(start_row=r, start_column=1, end_row=r + len(rows) - 1, end_column=1)
        r += len(rows)
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="runs/convert_work")
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = torque_rows("HY-B350")
    triples = [(p, "紧固扭矩", v) for p, v in rows]
    report: dict = {}

    html, docx, xlsx = work / "manual.html", work / "manual.docx", work / "torque.xlsx"
    build_html(html, rows)
    build_docx(docx, rows)
    build_xlsx(xlsx, ["HY-B350", "HY-K75"])

    for name, src in [("html", html), ("docx", docx)]:
        md = html_to_markdown(str(src)) if name == "html" else __import__("markitdown").MarkItDown().convert(str(src)).markdown
        els = html_elements(str(src)) if name == "html" else [
            (e.category, e.text) for e in __import__("unstructured.partition.docx", fromlist=["x"]).partition_docx(filename=str(src))]
        joined = "\n".join(t for _, t in els)
        report[name] = {
            "markitdown": {"noise_items": [w for w in NOISE if w in md],
                           "heading_marks": md.count("\n#") + md.startswith("#"),
                           "row_fidelity": row_fidelity(triples, md)},
            "unstructured": {"noise_items": [w for w in NOISE if w in joined],
                             "categories": sorted({c for c, _ in els}),
                             "row_fidelity_text": row_fidelity(triples, joined)},
        }
        (work / f"{name}.markitdown.md").write_text(md, encoding="utf-8")
        (work / f"{name}.unstructured.json").write_text(json.dumps(els, ensure_ascii=False, indent=1), encoding="utf-8")

    xrows = fill_merged_down([{"model": r["型号"], "part": r["部位"], "value": r["紧固扭矩"]}
                              for r in read_xlsx_rows(str(xlsx))], ["model"])
    sentences = render_rows(xrows, "{model} 的{part}紧固扭矩为 {value}", ["model", "part", "value"])
    report["xlsx"] = {"rows": len(xrows), "sentences": sentences}
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

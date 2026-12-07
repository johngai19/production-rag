#!/usr/bin/env python3
"""HTML 与 Office 转换探针：同一份内容分别以 HTML 与 DOCX 形态存在，
用 MarkItDown 与 Unstructured 转换，检查噪声混入、标题保全与表格行保真。

HTML 样本带站点导航、页脚与推荐位；DOCX 样本用 Word 样式标题与原生表格。
用法：python convert_probe.py --out runs/convert-probe.json
依赖：markitdown、unstructured、python-docx。
"""
import argparse
import json
from pathlib import Path

NAV_NOISE = ["网站首页", "产品中心", "联系我们", "相关推荐", "版权所有"]
TABLE_ROWS = [("HY-K55", "地脚螺栓", "85"), ("HY-K75", "地脚螺栓", "120"), ("HY-B350", "法兰螺栓", "95")]

HTML = """<!DOCTYPE html><html><head><title>HY-K55 维护手册</title></head><body>
<nav><ul><li>网站首页</li><li>产品中心</li><li>联系我们</li></ul></nav>
<article>
<h1>HY-K55 空压机维护手册</h1>
<h2>周期与标准</h2>
<p>润滑油更换的周期为每 2000 小时 一次。若设备运行环境粉尘浓度高于 0.5 mg/m³，周期缩短为标准值的三分之二。</p>
<h2>紧固扭矩</h2>
<table><tr><th>型号</th><th>部位</th><th>扭矩</th></tr>
<tr><td>HY-K55</td><td>地脚螺栓</td><td>85 N·m</td></tr>
<tr><td>HY-K75</td><td>地脚螺栓</td><td>120 N·m</td></tr>
<tr><td>HY-B350</td><td>法兰螺栓</td><td>95 N·m</td></tr>
</table>
</article>
<aside>相关推荐：HY-K75 产品页、备件商城</aside>
<footer>版权所有 衡岳重工</footer>
</body></html>"""


def build_docx(path: Path) -> None:
    from docx import Document
    d = Document()
    d.add_heading("HY-K55 空压机维护手册", level=1)
    d.add_heading("周期与标准", level=2)
    d.add_paragraph("润滑油更换的周期为每 2000 小时 一次。若设备运行环境粉尘浓度高于 0.5 mg/m³，周期缩短为标准值的三分之二。")
    d.add_heading("紧固扭矩", level=2)
    t = d.add_table(rows=1, cols=3)
    for i, h in enumerate(("型号", "部位", "扭矩")):
        t.rows[0].cells[i].text = h
    for model, part, val in TABLE_ROWS:
        cells = t.add_row().cells
        cells[0].text, cells[1].text, cells[2].text = model, part, f"{val} N·m"
    d.save(path)


def metrics(text: str) -> dict:
    lines = text.splitlines()
    return {
        "noise_hits": {n: (n in text) for n in NAV_NOISE},
        "probe_hit": "2000 小时" in text.replace("  ", " ") or "2000小时" in text.replace(" ", ""),
        "table_rows_same_line": sum(1 for m, p, v in TABLE_ROWS if any(m in ln and p in ln and v in ln for ln in lines)),
        "heading_marked": any(ln.lstrip().startswith("#") and "周期与标准" in ln for ln in lines),
        "chars": len(text),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="runs/convert")
    ap.add_argument("--out", default="runs/convert-probe.json")
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    html_path = work / "sample.html"
    html_path.write_text(HTML, encoding="utf-8")
    docx_path = work / "sample.docx"
    build_docx(docx_path)

    from markitdown import MarkItDown
    from unstructured.partition.html import partition_html
    from unstructured.partition.docx import partition_docx

    md = MarkItDown()
    out = {}
    out["html_markitdown"] = metrics(md.convert(str(html_path)).markdown)
    els = partition_html(filename=str(html_path))
    out["html_unstructured"] = metrics("\n".join(e.text for e in els))
    out["html_unstructured_categories"] = sorted({e.category for e in els})
    out["docx_markitdown"] = metrics(md.convert(str(docx_path)).markdown)
    els2 = partition_docx(filename=str(docx_path))
    out["docx_unstructured"] = metrics("\n".join(e.text for e in els2))
    out["docx_unstructured_categories"] = sorted({e.category for e in els2})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

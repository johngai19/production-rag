#!/usr/bin/env python3
"""扫描件质量分层实验：三档成像质量 x 三条解析路线。

文档：MAN-018（正文加参数表，探针来自原文）与 SPECIAL-TABLE（36 行扭矩矩阵，
行保真按型号、部位、数值三者同行统计，空白归一化后逐行判定，与
parse_specials.py 的复算口径一致）。

成像分层（把原生文本 PDF 的页面渲染为图像后重新封装为无文本层的图像 PDF）：
- clear_300dpi：300 dpi 直接封装；
- tilt_200dpi：200 dpi，整页旋转 3 度，白边填充；
- lowres_120dpi_blur：120 dpi，高斯模糊半径 1。

解析路线：
- pymupdf_text：对图像 PDF 直接 get_text（预期为空，验证文本层路线在扫描件上的失效形态）；
- rapidocr：逐页图像走 RapidOCR，识别行按纵坐标再横坐标排序拼接；
- docling：DocumentConverter 默认管线（含其 OCR 与版面分析），导出 Markdown。

指标：探针命中率（数值加单位字符串，空白去除后比对）、表格行保真
（型号与数值同行、型号部位数值三者同行两种粒度）、字符错误率（仅 MAN-018，
与文本层原文比对，空白去除）。

用法：python scan_quality_probe.py --md corpus --pdf corpus-pdf --out runs/scan-quality.json
依赖：pymupdf、rapidocr-onnxruntime、docling、pillow、numpy、weasyprint、markdown。
"""
import argparse
import json
import re
from pathlib import Path

PROBE_RE = r"\d+(?:\.\d+)?\s?(?:小时|个月|N·m|MPa|Ω|mm|mg/m³|kW|dB\(A\))"


def flat(s: str) -> str:
    return re.sub(r"\s+", "", s)


def probe_recall(text: str, gold: list[str]) -> float:
    t = flat(text)
    return round(sum(1 for g in gold if flat(g) in t) / max(1, len(gold)), 4)


def row_fidelity(text: str, rows: list[tuple[str, str, str]]) -> dict:
    lines = [flat(ln) for ln in text.splitlines() if ln.strip()]
    mv = sum(1 for p, part, v in rows if any(p in ln and v in ln for ln in lines))
    full = sum(1 for p, part, v in rows if any(p in ln and part in ln and v in ln for ln in lines))
    n = max(1, len(rows))
    return {"model_value_same_line": round(mv / n, 4), "model_part_value_same_line": round(full / n, 4)}


def cer(ref: str, hyp: str) -> float:
    r, h = flat(ref), flat(hyp)
    import numpy as np
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return round(float(d[len(r), len(h)]) / max(1, len(r)), 4)


def make_scan_pdf(src_pdf: Path, tier: str, out_pdf: Path) -> list:
    """把源 PDF 渲染成图像并按分层处理，封装为无文本层 PDF；返回逐页图像数组。"""
    import fitz
    import numpy as np
    from PIL import Image, ImageFilter

    dpi, rot, blur = {"clear_300dpi": (300, 0.0, 0), "tilt_200dpi": (200, 3.0, 0),
                      "lowres_120dpi_blur": (120, 0.0, 1)}[tier]
    doc = fitz.open(src_pdf)
    out = fitz.open()
    arrays = []
    for page in doc:
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if rot:
            img = img.rotate(rot, expand=True, fillcolor=(255, 255, 255))
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(blur))
        arrays.append(np.array(img))
        rect = fitz.Rect(0, 0, img.width * 72 / dpi, img.height * 72 / dpi)
        npage = out.new_page(width=rect.width, height=rect.height)
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        npage.insert_image(rect, stream=buf.getvalue())
    out.save(out_pdf)
    return arrays


def build_table_pdf(work: Path, facts_path: Path, fontfile: str) -> dict:
    """用 PyMuPDF 按网格绘制 36 行扭矩矩阵表 PDF，行结构与事实表逐行对应。"""
    import fitz

    facts = [json.loads(l) for l in facts_path.read_text(encoding="utf-8").splitlines()]
    torque = [f for f in facts if f["kind"] == "torque"]
    gold_rows = [(f["product"], f["part"], f"{f['value']}") for f in torque]
    table_md = "\n".join(f"{p} {part} {v} N·m" for p, part, v in gold_rows)
    doc = fitz.open()
    cols = [60, 200, 340, 500]
    per_page = 19
    font = fitz.Font(fontfile=fontfile)
    for start in range(0, len(gold_rows), per_page):
        page = doc.new_page(width=595, height=842)
        y = 60
        page.insert_text((cols[0], y), "紧固扭矩汇总表", fontfile=fontfile, fontsize=14)
        y += 30
        for x, head in zip(cols, ["型号", "部位", "紧固扭矩", ""]):
            page.insert_text((x, y), head, fontfile=fontfile, fontsize=11)
        y += 8
        page.draw_line((50, y), (545, y))
        for p, part, v in gold_rows[start:start + per_page]:
            y += 22
            for x, cell in zip(cols, [p, part, f"{v} N·m", ""]):
                page.insert_text((x, y), cell, fontfile=fontfile, fontsize=11)
            page.draw_line((50, y + 6), (545, y + 6))
    out = work / "SPECIAL-TABLE.pdf"
    doc.save(out)
    return {"table_gold_rows": gold_rows, "table_md": table_md}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="corpus")
    ap.add_argument("--pdf", default="corpus-pdf")
    ap.add_argument("--work", default="runs/scan-work")
    ap.add_argument("--out", default="runs/scan-quality.json")
    ap.add_argument("--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    args = ap.parse_args()

    import fitz
    from rapidocr_onnxruntime import RapidOCR
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        DocumentConverter = None

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    special = build_table_pdf(work, Path(args.md) / "facts.jsonl", args.font)
    gold_rows = special["table_gold_rows"]

    man_md = Path(args.md) / "manual" / "MAN-018.md"
    man_text = man_md.read_text(encoding="utf-8")
    man_probes = re.findall(PROBE_RE, man_text)
    table_probes = re.findall(PROBE_RE, special["table_md"])

    engine = RapidOCR()
    converter = DocumentConverter() if DocumentConverter is not None else None

    def rapidocr_text(arrays) -> str:
        texts = []
        for arr in arrays:
            result, _ = engine(arr)
            if result:
                items = sorted(result, key=lambda r: (min(p[1] for p in r[0]) // 20, min(p[0] for p in r[0])))
                texts.append("\n".join(r[1] for r in items))
        return "\n".join(texts)

    docs = {"MAN-018": Path(args.pdf) / "MAN-018.pdf", "SPECIAL-TABLE": work / "SPECIAL-TABLE.pdf"}
    tiers = ("clear_300dpi", "tilt_200dpi", "lowres_120dpi_blur")
    result = {"probes": {"MAN-018": man_probes, "SPECIAL-TABLE_count": len(table_probes)},
              "table_rows": len(gold_rows), "tiers": {}}
    man_doc = fitz.open(docs["MAN-018"])
    man_ref = "\n".join(p.get_text() for p in man_doc)

    for tier in tiers:
        result["tiers"][tier] = {}
        for name, src in docs.items():
            scan_pdf = work / f"{name}-{tier}.pdf"
            arrays = make_scan_pdf(src, tier, scan_pdf)
            texts = {}
            d = fitz.open(scan_pdf)
            texts["pymupdf_text"] = "\n".join(p.get_text() for p in d)
            texts["rapidocr"] = rapidocr_text(arrays)
            if converter is None:
                texts["docling"] = ""
                result["tiers"][tier][name + "_docling_error"] = "docling not installed"
            else:
                try:
                    texts["docling"] = converter.convert(str(scan_pdf)).document.export_to_markdown()
                except Exception as exc:
                    texts["docling"] = ""
                    result["tiers"][tier][name + "_docling_error"] = str(exc)[:300]
            entry = {}
            gold = man_probes if name == "MAN-018" else table_probes
            for parser, text in texts.items():
                e = {"probe_recall": probe_recall(text, gold), "chars": len(flat(text))}
                if name == "SPECIAL-TABLE":
                    e["row_fidelity"] = row_fidelity(text, gold_rows)
                if name == "MAN-018" and parser != "pymupdf_text":
                    e["cer_vs_text_layer"] = cer(man_ref, text)
                entry[parser] = e
            result["tiers"][tier][name] = entry

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

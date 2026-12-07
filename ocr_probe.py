#!/usr/bin/env python3
"""OCR 探针：把原生文本 PDF 渲染为图像后走 OCR，与文本层提取对照。

形态三档：300 dpi 清晰扫描、200 dpi 清晰扫描、200 dpi 加 2 度倾斜。
指标：探针命中率（数值加单位）、字符错误率（与文本层原文比对）、
高信息量短串（故障码、型号、扭矩值）的逐个命中情况。

用法：python ocr_probe.py --pdf corpus-pdf/MAN-018.pdf --md corpus/manual/MAN-018.md --out runs/ocr-probe.json
依赖：pymupdf、rapidocr-onnxruntime、numpy、pillow。
"""
import argparse
import json
import re
from pathlib import Path

PROBE_RE = r"\d+(?:\.\d+)?\s?(?:小时|个月|N·m|MPa|Ω|mm|mg/m³|kW|dB\(A\))"


def cer(ref: str, hyp: str) -> float:
    """字符错误率（编辑距离/参考长度），空白先归一化去除。"""
    r = re.sub(r"\s+", "", ref)
    h = re.sub(r"\s+", "", hyp)
    import numpy as np
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return round(float(d[len(r), len(h)]) / max(1, len(r)), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="corpus-pdf/MAN-018.pdf")
    ap.add_argument("--md", default="corpus/manual/MAN-018.md")
    ap.add_argument("--out", default="runs/ocr-probe.json")
    args = ap.parse_args()

    import fitz
    import numpy as np
    from PIL import Image
    from rapidocr_onnxruntime import RapidOCR

    original = Path(args.md).read_text(encoding="utf-8")
    gold = re.findall(PROBE_RE, original)
    doc = fitz.open(args.pdf)
    text_layer = "\n".join(p.get_text() for p in doc)
    engine = RapidOCR()

    def ocr_page(pix, rotate: float = 0.0) -> str:
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if rotate:
            img = img.rotate(rotate, expand=True, fillcolor=(255, 255, 255))
        result, _ = engine(np.array(img))
        if not result:
            return ""
        # 按阅读顺序（y 再 x）拼接识别行
        items = sorted(result, key=lambda r: (min(p[1] for p in r[0]) // 20, min(p[0] for p in r[0])))
        return "\n".join(r[1] for r in items)

    variants = {}
    for name, dpi, rot, blur in (("scan_300dpi", 300, 0.0, 0), ("scan_200dpi", 200, 0.0, 0),
                                 ("scan_200dpi_tilt2", 200, 2.0, 0), ("scan_150dpi_blur", 150, 0.0, 1)):
        texts = []
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            if rot:
                img = img.rotate(rot, expand=True, fillcolor=(255, 255, 255))
            if blur:
                from PIL import ImageFilter
                img = img.filter(ImageFilter.GaussianBlur(blur))
            result, _ = engine(np.array(img))
            if result:
                items = sorted(result, key=lambda r: (min(p[1] for p in r[0]) // 20, min(p[0] for p in r[0])))
                texts.append("\n".join(r[1] for r in items))
            else:
                texts.append("")
        text = "\n".join(texts)
        variants[name] = {
            "probe_hits": {g: (g.replace(" ", "") in text.replace(" ", "")) for g in gold},
            "probe_recall": round(sum(1 for g in gold if g.replace(" ", "") in text.replace(" ", "")) / max(1, len(gold)), 4),
            "cer_vs_text_layer": cer(text_layer, text),
            "text": text,
        }
    summary = {
        "doc": Path(args.pdf).stem,
        "probes": gold,
        "text_layer_probe_recall": round(sum(1 for g in gold if g in text_layer) / max(1, len(gold)), 4),
        "variants": {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in variants.items()},
        "sample_ocr_text_200dpi": variants["scan_200dpi"]["text"][:900],
        "sample_ocr_text_150dpi_blur": variants["scan_150dpi_blur"]["text"][:900],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("sample")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

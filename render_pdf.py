#!/usr/bin/env python3
"""把语料 Markdown 渲染为 PDF，供第 2 章的解析对照实验使用。

渲染保留标题层级与表格：手册类文档额外注入一张参数表，模拟真实手册中
「正文加表格」的常见版式，解析器对表格的处理差异由此显形。

用法：python render_pdf.py --corpus corpus --out corpus-pdf --count 12
依赖：weasyprint、markdown（见配套仓库 requirements）。
"""
import argparse
import random
from pathlib import Path

import markdown
import weasyprint

CSS = """
@page { size: A4; margin: 2cm; }
body { font-family: "Noto Sans CJK SC", sans-serif; font-size: 11pt; line-height: 1.6; }
h1 { font-size: 16pt; } h2 { font-size: 13pt; }
table { border-collapse: collapse; } td, th { border: 1px solid #666; padding: 2px 8px; }
"""

TABLE = """

| 参数 | 数值 | 单位 |
|---|---|---|
| 额定功率 | 55 | kW |
| 排气压力 | 0.8 | MPa |
| 噪声 | 72 | dB(A) |
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--out", default="corpus-pdf")
    ap.add_argument("--count", type=int, default=12)
    args = ap.parse_args()
    src = sorted(Path(args.corpus).rglob("*.md"))
    rng = random.Random(20261206)
    picks = rng.sample(src, min(args.count, len(src)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in picks:
        text = p.read_text(encoding="utf-8")
        if p.parent.name == "manual":
            text += TABLE
        html = markdown.markdown(text, extensions=["tables"])
        doc = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>"
        weasyprint.HTML(string=doc).write_pdf(out / (p.stem + ".pdf"))
    print(f"rendered={len(picks)} -> {out}")


if __name__ == "__main__":
    main()

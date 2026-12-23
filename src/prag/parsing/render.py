"""把 Markdown 语料渲染成 PDF，供解析对照使用。

渲染出四种版式：单栏原生 PDF、带网格表格的 PDF、双栏 PDF（可选两种
内容写入顺序）与扫描件（整页图像、无文本层，可选成像质量）。字号固定为
一级标题 16 pt、节标题 13 pt、正文 11 pt，字体嵌入 Noto Sans CJK，保证
渲染成图像时中文字形完整。
"""

from __future__ import annotations

import io
import os
import random
from dataclasses import dataclass
from pathlib import Path

import pymupdf

FONT_CANDIDATES = [
    os.environ.get("PRAG_CJK_FONT", ""),
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
PAGE_W, PAGE_H, MARGIN = 595, 842, 56
SIZES = {"h1": 16.0, "h2": 13.0, "body": 11.0}


def find_cjk_font() -> str:
    for path in FONT_CANDIDATES:
        if path and Path(path).exists():
            return path
    raise FileNotFoundError("未找到中文字体，请用环境变量 PRAG_CJK_FONT 指定一个 CJK 字体文件")


@dataclass
class Block:
    kind: str          # h1 | h2 | body | table
    text: str = ""
    rows: list[list[str]] | None = None


def parse_markdown(md: str) -> list[Block]:
    """把语料 Markdown 解析成渲染块：标题、段落与表格。"""
    blocks: list[Block] = []
    table: list[list[str]] = []
    for raw in md.splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(set(c) <= {"-", ":"} for c in cells):
                table.append(cells)
            continue
        if table:
            blocks.append(Block("table", rows=table))
            table = []
        if line.startswith("# "):
            blocks.append(Block("h1", line[2:]))
        elif line.startswith("## "):
            blocks.append(Block("h2", line[3:]))
        elif line.strip():
            blocks.append(Block("body", line.strip()))
    if table:
        blocks.append(Block("table", rows=table))
    return blocks


class _Writer:
    """逐行排版写入器：按字宽自动折行，满页自动换页。"""

    def __init__(self, doc: pymupdf.Document, font_path: str, x0: float, x1: float):
        self.doc, self.font_path = doc, font_path
        self.font = pymupdf.Font(fontfile=font_path)
        self.x0, self.x1 = x0, x1
        self.page = None
        self.y = PAGE_H

    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.page.insert_font(fontname="cjk", fontfile=self.font_path)
        self.y = MARGIN

    def _wrap(self, text: str, size: float, width: float) -> list[str]:
        lines, cur = [], ""
        for ch in text:
            if self.font.text_length(cur + ch, fontsize=size) > width:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        if cur:
            lines.append(cur)
        return lines

    def write(self, text: str, size: float, gap_after: float) -> None:
        for line in self._wrap(text, size, self.x1 - self.x0):
            if self.page is None or self.y + size * 1.6 > PAGE_H - MARGIN:
                self._new_page()
            self.y += size * 1.4
            self.page.insert_text((self.x0, self.y), line, fontname="cjk", fontsize=size)
        self.y += gap_after

    def table(self, rows: list[list[str]], size: float = SIZES["body"]) -> None:
        ncol = max(len(r) for r in rows)
        col_w = (self.x1 - self.x0) / ncol
        row_h = size * 2.0
        for r in rows:
            if self.page is None or self.y + row_h > PAGE_H - MARGIN:
                self._new_page()
            for j in range(ncol):
                rect = pymupdf.Rect(self.x0 + j * col_w, self.y, self.x0 + (j + 1) * col_w, self.y + row_h)
                self.page.draw_rect(rect, color=(0, 0, 0), width=0.6)
                cell = r[j] if j < len(r) else ""
                self.page.insert_text((rect.x0 + 4, rect.y0 + size * 1.35), cell, fontname="cjk", fontsize=size)
            self.y += row_h
        self.y += size


def render_pdf(md: str, out_path: str | Path, font_path: str | None = None) -> Path:
    """单栏渲染：标题、段落与网格表格。"""
    font_path = font_path or find_cjk_font()
    doc = pymupdf.open()
    w = _Writer(doc, font_path, MARGIN, PAGE_W - MARGIN)
    for b in parse_markdown(md):
        if b.kind == "table":
            w.table(b.rows or [])
        else:
            w.write(b.text, SIZES[b.kind], gap_after=SIZES[b.kind] * (0.8 if b.kind != "body" else 0.6))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


def render_two_column(md: str, out_path: str | Path, write_order: str = "column",
                      font_path: str | None = None) -> Path:
    """双栏渲染。标题通栏，正文段落一半放左栏、一半放右栏。

    write_order="column"：先写完左栏再写右栏（内容流顺序即阅读顺序）；
    write_order="row"：按纵坐标逐行交替写左右栏（内容流顺序与阅读顺序不同）。
    两种文件在阅读器里外观完全相同，差别只在内容流的写入次序。
    """
    if write_order not in ("column", "row"):
        raise ValueError("write_order 只能是 column 或 row")
    font_path = font_path or find_cjk_font()
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_font(fontname="cjk", fontfile=font_path)
    font = pymupdf.Font(fontfile=font_path)
    blocks = parse_markdown(md)
    y = MARGIN
    body = []
    for b in blocks:
        if b.kind == "h1":
            y += SIZES["h1"] * 1.4
            page.insert_text((MARGIN, y), b.text, fontname="cjk", fontsize=SIZES["h1"])
            y += SIZES["h1"]
        elif b.kind == "body" or b.kind == "h2":
            body.append(b.text if b.kind == "body" else "【" + b.text + "】")
    gutter = 24
    col_w = (PAGE_W - 2 * MARGIN - gutter) / 2
    size = SIZES["body"]

    def wrap(text: str) -> list[str]:
        lines, cur = [], ""
        for ch in text:
            if font.text_length(cur + ch, fontsize=size) > col_w:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        return lines + ([cur] if cur else [])

    half = (len(body) + 1) // 2
    left = [l for p in body[:half] for l in wrap(p)]
    right = [l for p in body[half:] for l in wrap(p)]
    xl, xr = MARGIN, MARGIN + col_w + gutter
    step = size * 1.5
    if write_order == "column":
        for i, l in enumerate(left):
            page.insert_text((xl, y + (i + 1) * step), l, fontname="cjk", fontsize=size)
        for i, l in enumerate(right):
            page.insert_text((xr, y + (i + 1) * step), l, fontname="cjk", fontsize=size)
    else:
        for i in range(max(len(left), len(right))):
            if i < len(left):
                page.insert_text((xl, y + (i + 1) * step), left[i], fontname="cjk", fontsize=size)
            if i < len(right):
                page.insert_text((xr, y + (i + 1) * step), right[i], fontname="cjk", fontsize=size)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


QUALITY = {  # 成像质量档位：（分辨率 dpi, 旋转角度上限, 噪点比例）
    "good": (200, 0.0, 0.0),
    "fair": (150, 0.8, 0.01),
    "poor": (110, 1.5, 0.03),
}


def render_scanned(pdf_path: str | Path, out_path: str | Path, quality: str = "good", seed: int = 7) -> Path:
    """把原生 PDF 转成「扫描件」：每页渲染成灰度图像，加倾斜与噪点后重新封装，不保留文本层。"""
    from PIL import Image, ImageFilter

    dpi, max_angle, noise = QUALITY[quality]
    rng = random.Random(seed)
    out_doc = pymupdf.open()
    with pymupdf.open(pdf_path) as src:
        for page in src:
            pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csGRAY)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
            if max_angle:
                img = img.rotate(rng.uniform(-max_angle, max_angle), expand=False, fillcolor=255)
            if noise:
                px = img.load()
                for _ in range(int(img.width * img.height * noise)):
                    px[rng.randrange(img.width), rng.randrange(img.height)] = rng.choice((0, 255))
                img = img.filter(ImageFilter.MedianFilter(1))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            new = out_doc.new_page(width=page.rect.width, height=page.rect.height)
            new.insert_image(new.rect, stream=buf.getvalue())
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(out)
    return out

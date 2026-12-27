"""按栏间空白分栏后再排序，用于恢复双栏正文的阅读顺序。"""

from __future__ import annotations

from typing import Sequence

import pymupdf

Box = tuple[float, float, float, float, str]          # x0, y0, x1, y1, 文本


def find_gutter(lines: Sequence[Box], page_width: float, min_gap: float = 12.0) -> float | None:
    """在页面中部寻找没有任何行穿过的竖直空白带，返回其中线。跨栏的行（标题）不参与判断。"""
    narrow = [b for b in lines if b[2] - b[0] < 0.6 * page_width]
    if len(narrow) < 6:
        return None
    lefts = [b for b in narrow if (b[0] + b[2]) / 2 < page_width / 2]
    rights = [b for b in narrow if (b[0] + b[2]) / 2 >= page_width / 2]
    if len(lefts) < 3 or len(rights) < 3:
        return None
    lo, hi = max(b[2] for b in lefts), min(b[0] for b in rights)
    return (lo + hi) / 2 if hi - lo >= min_gap else None


def reading_order(lines: Sequence[Box], page_width: float) -> list[str]:
    """通栏行把页面分成若干横带，每一带内先左栏后右栏，栏内自上而下。"""
    x = find_gutter(lines, page_width)
    ordered = sorted(lines, key=lambda b: (round(b[1], 1), b[0]))
    if x is None:
        return [b[4] for b in ordered]
    out: list[str] = []
    band: list[Box] = []

    def flush() -> None:
        out.extend(b[4] for b in band if b[2] <= x)
        out.extend(b[4] for b in band if b[0] >= x)
        band.clear()

    for b in ordered:
        if b[0] < x < b[2]:
            flush()
            out.append(b[4])
        else:
            band.append(b)
    flush()
    return out


def extract_by_column(pdf_path: str) -> str:
    out = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            lines = [(*ln["bbox"], "".join(s["text"] for s in ln["spans"]))
                     for bl in page.get_text("dict")["blocks"] if bl["type"] == 0 for ln in bl["lines"]]
            out.append("\n".join(reading_order([b for b in lines if b[4].strip()], page.rect.width)))
    return "\n".join(out)

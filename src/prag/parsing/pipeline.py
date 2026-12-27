"""PDF 入库管线：分级路由、提取、规范化与入库检查。

路由依据四个可执行信号（与正文 2.5.4 节一致）：
  1. 文本层为空或过短 -> OCR；
  2. 页面中检测到表格 -> 版面分析；
  3. 文本块横坐标分布呈双栏 -> 版面分析；
  4. 其余 -> 文本层。
提取之后统一做字符规范化与入库检查，检查不通过的文档进入人工队列，
不进入切分。每篇文档的路由理由与检查结果都写入入库记录。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pymupdf

from .pdf_text import normalize_text


@dataclass
class RouteDecision:
    route: str                       # text | layout | ocr
    reasons: list[str] = field(default_factory=list)


@dataclass
class IngestRecord:
    path: str
    route: str
    reasons: list[str]
    chars: int
    status: str                      # accepted | review
    problems: list[str] = field(default_factory=list)
    text: str = ""


def _two_column(page: pymupdf.Page) -> bool:
    """文本行的左边界一部分靠近左页边、一部分接近页面中线，判为双栏。

    按行而不是按块统计：同一栏的连续行常被合并成一个块，块数太少，统计不稳定。
    """
    lines = [l["bbox"] for b in page.get_text("dict")["blocks"] for l in b.get("lines", [])
             if (l["bbox"][2] - l["bbox"][0]) < page.rect.width * 0.6]
    if len(lines) < 6:
        return False
    mid = page.rect.width / 2
    right = sum(1 for x0, *_ in lines if x0 > mid - 20)
    return 0.25 <= right / len(lines) <= 0.75


def route_pdf(path: str, min_chars: int = 50) -> RouteDecision:
    reasons: list[str] = []
    with pymupdf.open(path) as doc:
        text = "".join(p.get_text() for p in doc)
        if len(text.strip()) < min_chars:
            return RouteDecision("ocr", [f"text layer has {len(text.strip())} characters, below {min_chars}"])
        for page in doc:
            if page.find_tables().tables:
                reasons.append(f"table detected on page {page.number + 1}")
            if _two_column(page):
                reasons.append(f"two-column layout on page {page.number + 1}")
    return RouteDecision("layout" if reasons else "text", reasons or ["native single column, no tables"])


def ingest_pdf(path: str, extractors: dict[str, Callable[[str], str]],
               min_chars: int = 50, ocr_review: Callable[[str], list[int]] | None = None) -> IngestRecord:
    """按路由结果调用对应的提取函数，做规范化与检查，返回入库记录。

    extractors 形如 {"text": ..., "layout": ..., "ocr": ...}，由调用方注入，便于替换实现与单元测试。
    """
    decision = route_pdf(path, min_chars)
    text = normalize_text(extractors[decision.route](path))
    problems = []
    if len(text.strip()) < min_chars:
        problems.append(f"提取结果仅 {len(text.strip())} 字符")
    if decision.route == "ocr" and ocr_review is not None:
        pages = ocr_review(path)
        if pages:
            problems.append(f"OCR 低置信度页：{pages}")
    return IngestRecord(path=path, route=decision.route, reasons=decision.reasons,
                        chars=len(text), status="review" if problems else "accepted",
                        problems=problems, text=text)

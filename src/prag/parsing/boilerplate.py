"""跨页重复行的识别：页眉、页脚与页码。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

Line = tuple[float, str]            # （纵坐标占页高的比例, 文本）
_DIGITS = re.compile(r"\d+")


def _key(text: str) -> str:
    """数字归一：「第 3 页 共 12 页」与「第 4 页 共 12 页」视为同一行。"""
    return _DIGITS.sub("#", re.sub(r"\s+", "", text))


def find_running_lines(pages: Sequence[Sequence[Line]], min_ratio: float = 0.6, edge: float = 0.1) -> set[str]:
    """位于页面上下边缘、并且在至少 min_ratio 的页上重复出现的行。只看重复而不看位置，会误删正文中的固定条款。"""
    seen: Counter[str] = Counter()
    for page in pages:
        seen.update({_key(t) for y, t in page if t.strip() and (y <= edge or y >= 1 - edge)})
    return {k for k, n in seen.items() if len(pages) >= 3 and n / len(pages) >= min_ratio}


def strip_running_lines(pages: Sequence[Sequence[Line]], keys: set[str], edge: float = 0.1) -> list[list[str]]:
    return [[t for y, t in page if not ((y <= edge or y >= 1 - edge) and _key(t) in keys)] for page in pages]

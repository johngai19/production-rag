"""改动影响面：同一文档修改前后，切分产物中有多少块需要重新嵌入。"""

from __future__ import annotations

import hashlib
from typing import Callable, Sequence

Span = tuple[int, int]


def _hashes(text: str, split: Callable[[str], Sequence[Span]]) -> list[str]:
    return [hashlib.sha256(text[a:b].strip().encode()).hexdigest()[:16] for a, b in split(text)]


def reembed_ratio(old: str, new: str, split: Callable[[str], Sequence[Span]]) -> tuple[int, int]:
    """返回（需要重新嵌入的块数, 新版块数）。内容哈希在旧版中出现过的块可以复用向量。"""
    before, after = set(_hashes(old, split)), _hashes(new, split)
    return sum(h not in before for h in after), len(after)


def cut_probability(span: int, size: int, overlap: int = 0) -> float:
    """长度为 span 的连续片段在固定切分下不能完整落入任何一块的比例（片段起点均匀分布）。"""
    if span > size:
        return 1.0
    return max(0.0, min(1.0, (span - 1 - overlap) / (size - overlap)))

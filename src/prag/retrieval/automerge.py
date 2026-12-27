"""自动合并：同一父文档有足够多的子块入选时，用父文档整体替换这些子块。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence


def auto_merge(hits: Sequence[tuple[str, str]], n_children: Mapping[str, int], ratio: float = 0.5, min_hits: int = 2) -> list[tuple[str, str]]:
    """hits 为按名次排列的（父编号, 子编号）。同一父文档入选的子块数达到 min_hits、且占其子块总数的比例不低于 ratio 时合并。
    返回（类型, 编号）列表，类型为 parent 或 child，位置取该父文档最靠前的子块。"""
    groups: dict[str, list[str]] = defaultdict(list)
    for p, c in hits:
        groups[p].append(c)
    merged = {p for p, cs in groups.items() if len(cs) >= min_hits and len(cs) / n_children[p] >= ratio}
    out, done = [], set()
    for p, c in hits:
        if p in merged:
            if p not in done:
                out.append(("parent", p))
                done.add(p)
        else:
            out.append(("child", c))
    return out

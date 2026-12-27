"""子块分数聚合到父块的四种方式。"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence


def aggregate(scores: Sequence[float], parents: Sequence[str], how: str = "max", top: int = 3) -> list[tuple[str, float]]:
    """how: max 取最高分；mean 取全部平均；sum 取总和；topk 取前 top 个的平均（不足时按实际个数）。"""
    groups: dict[str, list[float]] = defaultdict(list)
    for s, p in zip(scores, parents):
        groups[p].append(float(s))
    fn = {"max": max, "sum": sum, "mean": lambda xs: sum(xs) / len(xs),
          "topk": lambda xs: sum(sorted(xs, reverse=True)[:top]) / min(top, len(xs)),
          "logsum": lambda xs: math.log(sum(math.exp(20 * x) for x in xs)) / 20}[how]
    return sorted(((p, fn(xs)) for p, xs in groups.items()), key=lambda x: (-x[1], x[0]))

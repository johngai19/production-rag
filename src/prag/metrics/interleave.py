"""团队选秀式交错（team-draft interleaving）：把两套系统的结果合成一个列表，由用户的选择判断优劣。"""

from __future__ import annotations

import random
from typing import Sequence


def team_draft(a: Sequence[str], b: Sequence[str], k: int, rng: random.Random) -> tuple[list[str], dict[str, str]]:
    """每一轮抛硬币决定谁先选，双方各放入自己尚未出现的最高名次文档。返回列表与每篇文档的归属。"""
    out: list[str] = []
    team: dict[str, str] = {}
    while len(out) < k:
        before = len(out)
        for name in rng.sample(["A", "B"], 2):
            src = a if name == "A" else b
            d = next((x for x in src if x not in team), None)
            if d is not None and len(out) < k:
                out.append(d)
                team[d] = name
        if len(out) == before:
            break
    return out, team


def credit(team: dict[str, str], used: Sequence[str], a: Sequence[str] | None = None, b: Sequence[str] | None = None) -> int:
    """被采用的文档中 A 多记 +1，B 多记 −1，相等记 0。

    传入两套系统的原始排序时，双方名次相同的文档不计：它归谁只取决于抛硬币，计入只会增加噪声。
    """
    if a is not None and b is not None:
        pos = lambda xs, d: xs.index(d) if d in xs else len(xs)
        used = [d for d in used if pos(a, d) != pos(b, d)]
    s = sum(1 if team.get(d) == "A" else -1 if team.get(d) == "B" else 0 for d in used)
    return (s > 0) - (s < 0)

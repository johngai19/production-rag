"""预算内的证据选取：按次序贪心与 0/1 背包两种做法。"""

from __future__ import annotations

from typing import Sequence

from .pipeline import Block, approx_tokens


def greedy(blocks: Sequence[Block], budget: int, skip: bool = True) -> list[Block]:
    """按给定次序累加。skip=True 时放不下的块跳过、继续试后面的；False 时遇到第一个放不下的块就停止。"""
    out, used = [], 0
    for b in blocks:
        c = approx_tokens(b.title + b.text)
        if used + c > budget:
            if skip:
                continue
            break
        out.append(b)
        used += c
    return out


def knapsack(blocks: Sequence[Block], budget: int, unit: int = 10) -> list[Block]:
    """总分最大的组合。词元数按 unit 向上取整以缩小状态表；返回结果保持输入次序。"""
    cap = budget // unit
    best = [(0.0, ())] * (cap + 1)
    for i, b in enumerate(blocks):
        c = -(-approx_tokens(b.title + b.text) // unit)
        for w in range(cap, c - 1, -1):
            cand = best[w - c][0] + b.score
            if cand > best[w][0]:
                best[w] = (cand, best[w - c][1] + (i,))
    return [blocks[i] for i in max(best, key=lambda x: x[0])[1]]

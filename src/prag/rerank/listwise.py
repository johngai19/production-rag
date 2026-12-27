"""生成式模型的列表式重排：滑动窗口与输出校验。

模型一次看一个窗口内的若干候选，输出编号的排列。窗口从列表尾部向头部滑动，相邻窗口重叠
window - step 个候选，好的候选可以一路上移。输出必须是窗口内编号的一个排列，缺号、重号、越界
都要处理，不能直接拿来重排。
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

PROMPT = """下面有 {n} 段资料，编号 [1] 到 [{n}]。请按与问题的相关程度从高到低排列全部编号。
只输出一行：编号之间用 > 连接，每个编号恰好出现一次，不要解释。

问题：{q}

{passages}

排序："""


def parse_permutation(text: str, n: int) -> tuple[list[int], bool]:
    """返回 0 起始的排列，以及模型输出本身是否已经是合法排列。缺失的编号按原次序补在末尾。"""
    seen: list[int] = []
    raw = [int(x) for x in re.findall(r"\[(\d+)\]", text)]
    for x in raw:
        if 1 <= x <= n and x - 1 not in seen:
            seen.append(x - 1)
    valid = sorted(raw) == list(range(1, n + 1))
    return seen + [i for i in range(n) if i not in seen], valid


def listwise_rerank(query: str, candidates: Sequence[tuple[str, str]], llm: Callable[[str], str],
                    window: int = 5, step: int = 3) -> tuple[list[str], dict]:
    order = list(candidates)
    calls = invalid = 0
    end = len(order)
    while end > 0:
        start = max(0, end - window)
        part = order[start:end]
        passages = "\n\n".join(f"[{i}] {t}" for i, (_, t) in enumerate(part, 1))
        perm, ok = parse_permutation(llm(PROMPT.format(n=len(part), q=query, passages=passages)), len(part))
        order[start:end] = [part[i] for i in perm]
        calls += 1
        invalid += not ok
        if start == 0:
            break
        end -= step
    return [cid for cid, _ in order], {"calls": calls, "invalid": invalid}

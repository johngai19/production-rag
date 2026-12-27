"""句子窗口的合并。

同一节内相邻的命中句各自展开成窗口后会相互重叠，前五名可能是同一段文字的三个窗口。
合并规则：同一节内区间相交（或首尾相接）即合并，分数取较高者，合并之后再截前 k。
先按起点排序再一趟扫描，链式重叠（A 与 B 相交、B 与 C 相交、A 与 C 不相交）也会并成一段；
按命中顺序单趟比对的写法在命中顺序不利时会漏并。
"""

from __future__ import annotations


def merge_windows(hits: list[tuple[str, int, int, float]], k: int | None = None) -> list[tuple[str, int, int, float]]:
    """hits are (section ID, start sentence index, end sentence index (exclusive), score); returns the merged windows by descending score."""
    out: list[list] = []
    for sec, lo, hi, score in sorted(hits, key=lambda h: (h[0], h[1], h[2])):
        if out and out[-1][0] == sec and lo <= out[-1][2]:
            out[-1][2] = max(out[-1][2], hi)
            out[-1][3] = max(out[-1][3], score)
        else:
            out.append([sec, lo, hi, score])
    merged = sorted((tuple(x) for x in out), key=lambda x: -x[3])
    return merged[:k] if k else merged

"""各种切分算法。所有函数返回（起点, 终点）字符偏移列表，偏移相对于传入的文本。

偏移由切分过程中的位置变量直接给出，不在事后用文本搜索反推：重复段落
多的文档里，文本搜索会把块定位到错误的位置。
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

import numpy as np

Span = tuple[int, int]
CN_SEPARATORS = ["\n\n", "\n", "。", "；", "，", "、", " "]


def split_whole(text: str) -> list[Span]:
    return [(0, len(text))] if text.strip() else []


def split_fixed(text: str, size: int = 400, overlap: int = 0, min_tail: int = 40) -> list[Span]:
    """固定长度滑窗。步长 = size - overlap。

    末块短于 min_tail 时并入前一块（合并后可能略超 size，size 约束的是步长而不是硬上限）；
    文档长度不超过 size 时只产生一个块，不会因为浮点或边界问题多出一个冗余尾块。
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("要求 size > 0 且 0 <= overlap < size")
    n = len(text)
    if n <= size:
        return split_whole(text)
    step = size - overlap
    spans, start = [], 0
    while start < n:
        end = min(start + size, n)
        spans.append((start, end))
        if end == n:
            break
        start += step
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < min_tail:
        last = spans.pop()
        spans[-1] = (spans[-1][0], last[1])
    return [s for s in spans if text[s[0]:s[1]].strip(" \n。，；")]


def split_recursive(text: str, size: int = 400, separators: Sequence[str] = CN_SEPARATORS,
                    stats: dict | None = None) -> list[Span]:
    """递归切分：按分隔符优先级逐级尝试，切开的片段按顺序合并到接近 size。

    分隔符保留在前一片末尾，保证块文本拼回去与原文逐字一致；最后一级仍超长时硬切，
    硬切次数记入 stats["hard"]，各级命中次数记入 stats[分隔符]，用于判断分隔符序列
    是否适配语料。
    """
    stats = stats if stats is not None else {}

    def rec(lo: int, hi: int, level: int) -> list[Span]:
        if hi - lo <= size:
            return [(lo, hi)]
        if level >= len(separators):
            stats["hard"] = stats.get("hard", 0) + 1
            return [(s, min(s + size, hi)) for s in range(lo, hi, size)]
        sep = separators[level]
        cuts, pos = [lo], lo
        while True:
            i = text.find(sep, pos, hi)
            if i < 0:
                break
            pos = i + len(sep)
            if pos < hi:
                cuts.append(pos)
        cuts.append(hi)
        if len(cuts) == 2:
            return rec(lo, hi, level + 1)
        stats[sep] = stats.get(sep, 0) + len(cuts) - 2
        pieces = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
        merged: list[Span] = []
        for a, b in pieces:
            if merged and b - merged[-1][0] <= size:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        out: list[Span] = []
        for a, b in merged:
            out.extend(rec(a, b, level + 1) if b - a > size else [(a, b)])
        return out

    return [s for s in rec(0, len(text), 0) if text[s[0]:s[1]].strip()]


_HEADING = re.compile(r"^(#{2,3}) (.+)$", re.M)


def split_sections(text: str) -> list[tuple[Span, str]]:
    """按二级标题切分，返回（偏移, 节标题）列表。文首（一级标题与元数据行）单独成为「文首」节。"""
    marks = [(m.start(), m.group(2).strip()) for m in _HEADING.finditer(text)]
    out: list[tuple[Span, str]] = []
    if not marks:
        return [((0, len(text)), "")]
    if text[:marks[0][0]].strip():
        out.append(((0, marks[0][0]), "文首"))
    for (start, title), nxt in zip(marks, marks[1:] + [(len(text), "")]):
        out.append(((start, nxt[0]), title))
    return out


_SENT = re.compile(r"[^。；！？\n]+[。；！？]?")


def split_sentences(text: str) -> list[Span]:
    """按中文句末标点与换行切句，返回句子偏移。"""
    return [(m.start(), m.end()) for m in _SENT.finditer(text) if m.group().strip()]


def split_semantic(text: str, embed: Callable[[list[str]], np.ndarray], threshold: float,
                   max_size: int = 800) -> list[Span]:
    """语义切分：相邻句向量余弦相似度低于阈值处落刀，块长超过 max_size 时强制落刀。

    embed 接收句子列表，返回已归一化的向量矩阵。标题行与元数据行同样作为「句子」参与，
    但它们与正文句的相似度往往偏低，这是语义切分在结构化文档上的固有弱点。
    """
    sents = split_sentences(text)
    if len(sents) <= 1:
        return split_whole(text)
    vecs = embed([text[a:b] for a, b in sents])
    sims = (vecs[:-1] * vecs[1:]).sum(axis=1)
    spans, start = [], sents[0][0]
    for i in range(1, len(sents)):
        cur_len = sents[i - 1][1] - start
        if sims[i - 1] < threshold or cur_len + (sents[i][1] - sents[i][0]) > max_size:
            spans.append((start, sents[i - 1][1]))
            start = sents[i][0]
    spans.append((start, sents[-1][1]))
    return spans

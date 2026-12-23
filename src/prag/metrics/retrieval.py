"""检索指标：文档级与块级两套。

文档级：块的排序按所属文档聚合（文档得分取其块的最高分），看金标文档的名次，
回答「能不能找到对的文档」。
块级：看第一个金标块的名次。金标块 = 出自金标文档、且块文本（去空白后）包含
标准答案（去空白后）的块，回答「进入上下文的第一个块里有没有答案」。
文档找对而首块不含答案时，生成照样会出错，文档级指标看不出这一点。
"""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

_WS = re.compile(r"\s+")


def _n(s: str) -> str:
    return _WS.sub("", s)


def is_gold_chunk(chunk_doc: str, chunk_text: str, gold_docs: Sequence[str], answer: str) -> bool:
    return chunk_doc in gold_docs and _n(answer) in _n(chunk_text)


def doc_ranking(ranked_doc_ids: Iterable[str]) -> list[str]:
    """把块级排序（按分数降序的块所属文档编号）去重成文档排序：文档名次取其最高块的名次。"""
    seen, out = set(), []
    for d in ranked_doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def first_gold_rank(ranked: Sequence[bool]) -> int | None:
    """返回第一个命中的名次（从 1 开始），没有命中返回 None。"""
    for i, hit in enumerate(ranked, 1):
        if hit:
            return i
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: Sequence[int | None], cutoff: int | None = None) -> float:
    return sum(1.0 / r for r in ranks if r is not None and (cutoff is None or r <= cutoff)) / len(ranks)


def ndcg_at_k(gains: Sequence[float], ideal: Sequence[float], k: int) -> float:
    """gains 为按排序位置给出的增益（如强相关 2、弱相关 1、无关 0）。"""
    def dcg(g):
        return sum(x / math.log2(i + 2) for i, x in enumerate(list(g)[:k]))
    best = dcg(sorted(ideal, reverse=True))
    return dcg(gains) / best if best > 0 else 0.0


def summarize(ranks: Sequence[int | None], ks: Sequence[int] = (1, 5), cutoff: int | None = None) -> dict:
    out = {f"R@{k}": round(recall_at_k(ranks, k), 4) for k in ks}
    out["MRR"] = round(mrr(ranks, cutoff), 4)
    out["n"] = len(ranks)
    return out

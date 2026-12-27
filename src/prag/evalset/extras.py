"""评估集维护的三个工具：按切分策略重算块级金标、检查泄漏、构造无答案问题并核实。"""

from __future__ import annotations

import re
from collections import Counter

from ..chunking.base import chunk_document
from ..corpus.loader import Document
from .builder import EvalItem

_WS = re.compile(r"\s+")


def rechunk_gold(items: list[EvalItem], docs: dict[str, Document], strategy: str, **kw) -> tuple[dict[str, list[str]], Counter]:
    """返回（qid -> 含答案原文的块编号, 统计）。统计含三类：唯一、多块、没有任何块含完整答案。"""
    gold, stat = {}, Counter()
    for it in items:
        ans = _WS.sub("", it.answer)
        hit = [c.chunk_id for g in it.gold for c in chunk_document(docs[g], strategy, **kw) if ans in _WS.sub("", c.text)]
        gold[it.qid] = hit
        stat["无" if not hit else "唯一" if len(hit) == 1 else "多块"] += 1
    return gold, stat


def grams(text: str, n: int = 3) -> set[str]:
    t = _WS.sub("", text)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def leaks(items: list[EvalItem], used: dict[str, str], threshold: float = 0.8) -> list[tuple[str, str, float, str]]:
    """used 为 {来源标识: 文本}，例如提示示例、训练样本、规则的调试样例。

    返回（qid, 来源, 相似度, 类别）：含原句（问题全文出现在来源中）；同一事实（标识符与答案都出现在来源中）；仅措辞相近。
    """
    out = []
    for it in items:
        a, q = grams(it.q), _WS.sub("", it.q)
        model = re.search(r"[A-Z]{2}-[A-Z]+\d+", it.q)
        for name, text in used.items():
            b, t = grams(text), _WS.sub("", text)
            sim = len(a & b) / len(a)                              # 问题的片段有多少出现在来源中
            if q in t:
                out.append((it.qid, name, 1.0, "含原句"))
            elif model and model[0] in t and it.answer and _WS.sub("", it.answer) in t and sim >= threshold / 2:
                out.append((it.qid, name, round(sim, 2), "同一事实"))
            elif sim >= threshold:
                out.append((it.qid, name, round(sim, 2), "措辞相近"))
    return out


def absent(docs: dict[str, Document], required: list[list[str]]) -> list[str]:
    """核实事实不存在。required 为若干组同义词，返回同时命中每一组的文档编号；为空才能进入无答案集。"""
    return [i for i, d in docs.items() if all(any(w in d.text for w in group) for group in required)]

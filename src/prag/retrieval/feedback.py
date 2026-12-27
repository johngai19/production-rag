"""伪相关反馈：把首轮前几篇文档中的高权重词加入查询，再检索一次。"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence


def expand_terms(query_tokens: Sequence[str], feedback: Sequence[Sequence[str]], df: Counter, n_docs: int, k: int = 10) -> list[str]:
    """按「在反馈文档中的平均词频 × IDF」取前 k 个不在原查询中的词。"""
    tf: Counter = Counter()
    for toks in feedback:
        for t, c in Counter(toks).items():
            tf[t] += c / len(toks)
    score = {t: v * math.log((n_docs + 1) / (df[t] + 0.5)) for t, v in tf.items() if t not in set(query_tokens)}
    return [t for t, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:k]]


def prf_query(q: str, search: Callable[[str, int], Sequence[int]], docs_tokens: Sequence[Sequence[str]], tokenize: Callable[[str], list[str]],
              df: Counter, feedback_docs: int = 3, terms: int = 10, repeat: int = 1) -> str:
    """返回扩展后的查询文本。原查询重复 repeat 次，用来提高原词的相对权重。"""
    top = search(q, feedback_docs)
    extra = expand_terms(tokenize(q), [docs_tokens[i] for i in top], df, len(docs_tokens), terms)
    return " ".join([q] * repeat + extra)

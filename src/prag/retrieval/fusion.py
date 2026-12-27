"""多路检索结果的融合：倒数排名融合（RRF）与归一化加权融合。

所有排序都使用同一条并列规则：分数相同时按文档编号升序。不固定并列规则时，
同分文档的先后取决于字典或集合的迭代顺序，融合的「增益」可能只是并列顺序的偶然。
"""

from __future__ import annotations

from typing import Mapping

import numpy as np


def rank_key(item: tuple[str, float]) -> tuple[float, str]:
    return (-item[1], item[0])


def ranked(scores: Mapping[str, float]) -> list[str]:
    return [d for d, _ in sorted(scores.items(), key=rank_key)]


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Each retriever contributes 1 / (k + rank), with ranks starting at 1."""
    out: dict[str, float] = {}
    for r in rankings:
        for pos, doc in enumerate(r, 1):
            out[doc] = out.get(doc, 0.0) + 1.0 / (k + pos)
    return out


def minmax(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    v = np.array(list(scores.values()), dtype=np.float64)
    lo, hi = v.min(), v.max()
    return {d: (s - lo) / (hi - lo + 1e-12) for d, s in scores.items()}


def zscore(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    v = np.array(list(scores.values()), dtype=np.float64)
    mu, sd = v.mean(), v.std() + 1e-12
    return {d: (s - mu) / sd for d, s in scores.items()}


def weighted(a: Mapping[str, float], b: Mapping[str, float], w: float, norm: str = "minmax",
             missing: float | None = 0.0) -> dict[str, float]:
    """fused = w · norm(a) + (1 - w) · norm(b). A document missing from one retriever takes the value of missing (None means the lowest score of that retriever)."""
    f = minmax if norm == "minmax" else zscore
    na, nb = f(a), f(b)
    lo_a = min(na.values()) if na else 0.0
    lo_b = min(nb.values()) if nb else 0.0
    docs = set(na) | set(nb)
    ma = lo_a if missing is None else missing
    mb = lo_b if missing is None else missing
    return {d: w * na.get(d, ma) + (1 - w) * nb.get(d, mb) for d in docs}

"""最大边际相关（MMR）：在相关度与已选内容的重复度之间折中。"""

from __future__ import annotations

import numpy as np


def mmr(query_vec: np.ndarray, doc_vecs: np.ndarray, k: int, lam: float = 0.7) -> list[int]:
    """每一步选 lam · sim(q, d) − (1 − lam) · max sim(d, 已选) 最大的文档。向量须已归一化。"""
    rel = doc_vecs @ query_vec
    chosen: list[int] = []
    max_sim = np.zeros(len(doc_vecs))
    for _ in range(min(k, len(doc_vecs))):
        score = lam * rel - (1 - lam) * (max_sim if chosen else 0)
        score[chosen] = -np.inf
        i = int(np.argmax(score))
        chosen.append(i)
        max_sim = np.maximum(max_sim, doc_vecs @ doc_vecs[i]) if len(chosen) > 1 else doc_vecs @ doc_vecs[i]
    return chosen

"""内存索引：用于实验与小规模语料。生产规模的向量库见 prag.stores。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .tokenize import tokenize


@dataclass
class Hit:
    idx: int
    score: float


class DenseIndex:
    """精确内积检索（向量已归一化，内积即余弦）。千到万级块数时直接矩阵乘法即可。"""

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, query_vec: np.ndarray, k: int = 10, mask: np.ndarray | None = None) -> list[Hit]:
        scores = self.vectors @ query_vec.astype(np.float32)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        k = min(k, int(np.isfinite(scores).sum()))
        top = np.argpartition(-scores, k - 1)[:k] if k else []
        return sorted((Hit(int(i), float(scores[i])) for i in top), key=lambda h: (-h.score, h.idx))


class BM25Index:
    """BM25（Okapi）。k1、b 取常用默认值 1.5、0.75。"""

    def __init__(self, texts: Sequence[str], tokenizer: Callable[[str], list[str]] = tokenize,
                 k1: float = 1.5, b: float = 0.75):
        self.tokenizer = tokenizer
        self.bm25 = BM25Okapi([tokenizer(t) for t in texts], k1=k1, b=b)

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(self.tokenizer(query)), dtype=np.float32)

    def search(self, query: str, k: int = 10, mask: np.ndarray | None = None) -> list[Hit]:
        s = self.scores(query)
        if mask is not None:
            s = np.where(mask, s, -np.inf)
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))[:k]
        return [Hit(i, float(s[i])) for i in order if np.isfinite(s[i])]


class LexicalWeightIndex:
    """bge-m3 稀疏输出的检索：查询与块的共有词元权重乘积之和。"""

    def __init__(self, weights: Sequence[dict]):
        self.weights = list(weights)

    def search(self, query_weights: dict, k: int = 10, mask: np.ndarray | None = None) -> list[Hit]:
        s = np.array([sum(w * d.get(t, 0.0) for t, w in query_weights.items()) for d in self.weights],
                     dtype=np.float32)
        if mask is not None:
            s = np.where(mask, s, -np.inf)
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))[:k]
        return [Hit(i, float(s[i])) for i in order if np.isfinite(s[i])]

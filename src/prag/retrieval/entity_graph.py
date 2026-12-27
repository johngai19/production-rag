"""实体图与个性化随机游走：文档与实体构成二部图，从问题中的实体出发扩散，取分数最高的文档。"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np

_ID = re.compile(r"HY-[A-Z]\d+|E[KBD]\d{2}")


class EntityGraph:
    """entities: 文档编号 -> 实体集合。边权为 1/该实体的文档数，降低常见实体的影响。"""

    def __init__(self, entities: Mapping[str, Iterable[str]]):
        self.docs = sorted(entities)
        self.ents = sorted({e for es in entities.values() for e in es})
        di, ei = {d: i for i, d in enumerate(self.docs)}, {e: i for i, e in enumerate(self.ents)}
        self.ei = ei
        A = np.zeros((len(self.docs), len(self.ents)))
        for d, es in entities.items():
            for e in es:
                A[di[d], ei[e]] = 1.0
        A = A / A.sum(0, keepdims=True)
        self.d2e = A / A.sum(1, keepdims=True)                 # 文档 -> 实体的转移概率
        self.e2d = (A / A.sum(0, keepdims=True)).T             # 实体 -> 文档的转移概率

    def search(self, seeds: Iterable[str], k: int = 5, restart: float = 0.3, steps: int = 20) -> list[tuple[str, float]]:
        idx = [self.ei[s] for s in seeds if s in self.ei]
        if not idx:
            return []
        r = np.zeros(len(self.ents))
        r[idx] = 1 / len(idx)
        e, d = r.copy(), np.zeros(len(self.docs))
        for _ in range(steps):
            d = e @ self.e2d
            e = restart * r + (1 - restart) * (d @ self.d2e)
        order = sorted(range(len(self.docs)), key=lambda i: (-d[i], self.docs[i]))[:k]
        return [(self.docs[i], float(d[i])) for i in order if d[i] > 0]


def extract_entities(text: str, vocabulary: Iterable[str]) -> set[str]:
    """标识符用正则，部件与事项用名录逐字匹配。"""
    return set(_ID.findall(text)) | {t for t in vocabulary if t in text}

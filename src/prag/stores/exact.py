"""精确检索（全量内积），用作近似索引与各系统召回的参照。"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import Filter, SearchHit, VectorStore


class ExactStore(VectorStore):
    def __init__(self, dim: int):
        self.dim = dim
        self.ids: list[str] = []
        self.metas: list[dict] = []
        self.vecs = np.zeros((0, dim), dtype=np.float32)
        self._pos: dict[str, int] = {}

    def upsert(self, ids, vectors, metas):
        for i, v, m in zip(ids, np.asarray(vectors, dtype=np.float32), metas):
            if i in self._pos:
                p = self._pos[i]
                self.vecs[p], self.metas[p] = v, m
            else:
                self._pos[i] = len(self.ids)
                self.ids.append(i)
                self.metas.append(m)
                self.vecs = np.vstack([self.vecs, v[None, :]])

    def bulk_load(self, ids: Sequence[str], vectors: np.ndarray, metas: Sequence[dict]) -> None:
        self.ids, self.metas = list(ids), list(metas)
        self.vecs = np.asarray(vectors, dtype=np.float32)
        self._pos = {i: p for p, i in enumerate(self.ids)}

    def search(self, vector, k=10, flt=None):
        scores = self.vecs @ np.asarray(vector, dtype=np.float32)
        if flt is not None and not flt.is_empty():
            mask = np.array([flt.matches(m) for m in self.metas])
            scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [SearchHit(self.ids[i], float(scores[i]), self.metas[i]) for i in top if np.isfinite(scores[i])]

    def delete(self, ids):
        keep = [p for p, i in enumerate(self.ids) if i not in set(ids)]
        self.bulk_load([self.ids[p] for p in keep], self.vecs[keep], [self.metas[p] for p in keep])

    def count(self, flt=None):
        return sum(1 for m in self.metas if flt is None or flt.matches(m))

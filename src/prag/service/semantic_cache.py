"""语义缓存：向量相似度达到阈值才返回，并且标识符、版本、数值必须逐字一致。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

_GUARD = re.compile(r"HY-[A-Z]\d+|V\d+\.\d+|E[KBD]\d{2}|\d+(?:\.\d+)?\s*(?:小时|N·m|MPa|mg/m³|%)")


def guard_key(q: str) -> tuple[str, ...]:
    return tuple(sorted(set(_GUARD.findall(q))))


@dataclass
class SemanticCache:
    threshold: float
    guard: bool = True
    scope: str = ""                                   # 索引版本与权限域，变化即换一个缓存
    rows: list[tuple[np.ndarray, str, str]] = field(default_factory=list)

    def get(self, vec: np.ndarray, q: str) -> tuple[str, str, float] | None:
        """返回（命中的原问题, 答案, 相似度）。"""
        best = None
        for v, cq, a in self.rows:
            if self.guard and guard_key(cq) != guard_key(q):
                continue
            s = float(v @ vec)
            if s >= self.threshold and (best is None or s > best[2]):
                best = (cq, a, s)
        return best

    def put(self, vec: np.ndarray, q: str, answer: str) -> None:
        self.rows.append((vec, q, answer))

"""向量存储的统一接口。

过滤条件用一个与具体系统无关的小结构表达（等值、集合包含、范围），由各适配器
翻译成自己的过滤语法；过滤必须在检索调用中执行，而不是在应用层对结果事后筛选。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass
class Filter:
    equals: dict[str, Any] = field(default_factory=dict)       # field = value
    any_of: dict[str, Sequence[Any]] = field(default_factory=dict)  # field in set
    gte: dict[str, float] = field(default_factory=dict)          # field >= value

    def matches(self, meta: dict) -> bool:
        return (all(meta.get(k) == v for k, v in self.equals.items())
                and all(meta.get(k) in set(v) for k, v in self.any_of.items())
                and all(meta.get(k) is not None and meta[k] >= v for k, v in self.gte.items()))

    def is_empty(self) -> bool:
        return not (self.equals or self.any_of or self.gte)


@dataclass
class SearchHit:
    id: str
    score: float
    meta: dict = field(default_factory=dict)


class VectorStore(ABC):
    """写入语义统一为 upsert：同一 id 再次写入即覆盖。"""

    @abstractmethod
    def upsert(self, ids: Sequence[str], vectors: np.ndarray, metas: Sequence[dict]) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int = 10, flt: Filter | None = None) -> list[SearchHit]: ...

    @abstractmethod
    def delete(self, ids: Sequence[str]) -> None: ...

    @abstractmethod
    def count(self, flt: Filter | None = None) -> int: ...

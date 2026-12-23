"""金丝雀查询：用一组固定查询监控生产索引是否「可读但结果不对」。

索引损坏（断电后图结构不完整、升级后格式不兼容、部分分片错乱）通常不会触发
任何错误，只是检索结果悄悄变差。做法是从评估集中取一组固定查询，在确认健康的
索引上保存每条查询的前十名作为基线，之后定时在生产索引上重跑，比较前十名的
重合度，低于阈值即告警并转入重建流程。
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

SearchFn = Callable[[np.ndarray, int], list[str]]


@dataclass
class CanaryResult:
    mean_overlap: float
    worst: list[tuple[int, float]]
    alarm: bool


def save_baseline(path: str | Path, query_vecs: np.ndarray, search: SearchFn, k: int = 10) -> None:
    base = [search(q, k) for q in query_vecs]
    Path(path).write_text(json.dumps({"k": k, "topk": base}, ensure_ascii=False), encoding="utf-8")


def check(path: str | Path, query_vecs: np.ndarray, search: SearchFn, threshold: float = 0.95) -> CanaryResult:
    base = json.loads(Path(path).read_text(encoding="utf-8"))
    k = base["k"]
    overlaps = []
    for i, (q, expect) in enumerate(zip(query_vecs, base["topk"])):
        got = search(q, k)
        overlaps.append((i, len(set(got) & set(expect)) / max(1, len(expect))))
    mean = statistics.mean(o for _, o in overlaps)
    worst = sorted(overlaps, key=lambda x: x[1])[:3]
    return CanaryResult(round(mean, 4), worst, mean < threshold)


def overlap_of(a: Sequence[str], b: Sequence[str]) -> float:
    return len(set(a) & set(b)) / max(1, len(b))

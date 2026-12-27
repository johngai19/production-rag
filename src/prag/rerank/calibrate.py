"""把模型分数校准成「相关的概率」：保序回归（相邻违例合并，PAV）。"""

from __future__ import annotations

import bisect
from typing import Sequence


class IsotonicCalibrator:
    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "IsotonicCalibrator":
        blocks: list[list[float]] = []                        # [标签和, 数量, 该段最高分]
        for s, y in sorted(zip(scores, labels)):
            blocks.append([float(y), 1, s])
            while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
                y2, n2, s2 = blocks.pop()
                blocks[-1][0] += y2
                blocks[-1][1] += n2
                blocks[-1][2] = s2
        self.edges = [b[2] for b in blocks]
        self.probs = [b[0] / b[1] for b in blocks]
        self.counts = [int(b[1]) for b in blocks]
        return self

    def __call__(self, score: float) -> float:
        return self.probs[min(bisect.bisect_left(self.edges, score), len(self.probs) - 1)]


def expected_calibration_error(probs: Sequence[float], labels: Sequence[int], bins: int = 10) -> float:
    total, err = len(probs), 0.0
    for b in range(bins):
        idx = [i for i, p in enumerate(probs) if b / bins <= p < (b + 1) / bins or (b == bins - 1 and p == 1.0)]
        if idx:
            err += len(idx) / total * abs(sum(probs[i] for i in idx) / len(idx) - sum(labels[i] for i in idx) / len(idx))
    return err

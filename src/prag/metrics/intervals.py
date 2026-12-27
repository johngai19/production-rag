"""比例的 BCa 自助区间，以及区间实际覆盖率的模拟核对。"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Sequence

import numpy as np

_N = NormalDist()


def bca_interval(x: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean, n: int = 5000, alpha: float = 0.05,
                 seed: int = 20261228) -> tuple[float, float]:
    """偏差校正与加速的自助区间（Efron, 1987）。全部取值相同时区间退化为一点，应改用 Wilson 区间。"""
    a = np.asarray(x, dtype=float)
    theta = float(stat(a))
    if np.all(a == a[0]):
        return theta, theta
    rng = np.random.default_rng(seed)
    boot = np.sort([stat(a[rng.integers(0, len(a), len(a))]) for _ in range(n)]) if stat is not np.mean else \
        np.sort(a[rng.integers(0, len(a), (n, len(a)))].mean(axis=1))
    prop = float(((boot < theta).sum() + 0.5 * (boot == theta).sum()) / n)
    z0 = _N.inv_cdf(min(max(prop, 1 / n), 1 - 1 / n))
    jack = np.array([stat(np.delete(a, i)) for i in range(len(a))])
    d = jack.mean() - jack
    denom = 6 * (d ** 2).sum() ** 1.5
    acc = float((d ** 3).sum() / denom) if denom else 0.0

    def q(p: float) -> float:
        z = z0 + _N.inv_cdf(p)
        return _N.cdf(z0 + z / (1 - acc * z))

    lo, hi = q(alpha / 2), q(1 - alpha / 2)
    return float(boot[max(0, math.floor(lo * n))]), float(boot[min(n - 1, math.ceil(hi * n) - 1)])


def coverage(method: Callable[[int, int], tuple[float, float]], p: float, n: int) -> float:
    """对二项分布的全部可能结果求和，得到区间实际包含真值 p 的概率（精确计算，不抽样）。"""
    tot = 0.0
    for k in range(n + 1):
        lo, hi = method(k, n)
        if lo - 1e-12 <= p <= hi + 1e-12:
            tot += math.comb(n, k) * p ** k * (1 - p) ** (n - k)
    return tot

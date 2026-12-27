"""评估统计：区间、配对比较、一致性与样本量。

所有比较都在逐题结果上进行：评估脚本必须保存每一条问题的名次与指标，聚合分数
只是逐题结果的平均。配对 bootstrap 对同一批问题上两种方法的逐题差值重抽样，
比独立样本的区间窄，因为题目本身的难度差异在差值里被抵消了。
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 区间。p 接近 0 或 1、样本小时，正态近似会越界，Wilson 不会。"""
    if n == 0:
        raise ValueError("n 必须大于 0")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return round(center - half, 4), round(center + half, 4)


def binomial_halfwidth(p: float, n: int, z: float = 1.96) -> float:
    return round(z * math.sqrt(p * (1 - p) / n), 4)


def bootstrap_mean(x: Sequence[float], n: int = 10000, seed: int = 20261206) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = len(x)
    means = sorted(sum(x[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return round(sum(x) / m, 4), round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10000,
                     seed: int = 20261206) -> dict:
    """a and b are the per-question metrics of two methods on the same questions; returns the mean of a−b and its 95% interval."""
    if len(a) != len(b):
        raise ValueError("两组逐题结果长度不同")
    d = [x - y for x, y in zip(a, b)]
    mean, lo, hi = bootstrap_mean(d, n, seed)
    return {"mean_diff": mean, "ci95_lo": lo, "ci95_hi": hi, "significant": lo > 0 or hi < 0,
            "wins_a": sum(x > 0 for x in d), "wins_b": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d)}


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("两组标注长度不同或为空")
    labels = set(a) | set(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((list(a).count(l) / n) * (list(b).count(l) / n) for l in labels)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def two_proportion_sample_size(p1: float, p2: float, alpha_z: float = 1.96, power_z: float = 0.8416) -> int:
    """两比例检验每组所需样本量（双侧 α=0.05、功效 0.8 为默认）。"""
    pbar = (p1 + p2) / 2
    num = (alpha_z * math.sqrt(2 * pbar * (1 - pbar)) + power_z * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)


def average_precision(ranked_rel: Sequence[bool], n_relevant: int) -> float:
    hits, total = 0, 0.0
    for i, r in enumerate(ranked_rel, 1):
        if r:
            hits += 1
            total += hits / i
    return total / n_relevant if n_relevant else 0.0


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def familywise_error(m: int, alpha: float = 0.05) -> float:
    """m 个独立检验各用 alpha 时，至少一个偶然显著的概率。"""
    return round(1 - (1 - alpha) ** m, 4)

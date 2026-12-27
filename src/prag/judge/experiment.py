"""受控实验的两项检查：样本比例失配，以及多次查看数据时的误报。"""

from __future__ import annotations

import math

import numpy as np


def srm_p_value(n_a: int, n_b: int, ratio: float = 0.5) -> float:
    """样本比例失配（SRM）的卡方检验 p 值：分流比例是否与设定一致。"""
    n = n_a + n_b
    ea, eb = n * ratio, n * (1 - ratio)
    chi2 = (n_a - ea) ** 2 / ea + (n_b - eb) ** 2 / eb
    return math.erfc(math.sqrt(chi2 / 2))


def peeking_false_positive(looks: int, n_per_arm: int, p: float = 0.2, z: float = 1.96, trials: int = 4000, seed: int = 1) -> float:
    """两组没有差别时，在 looks 个等距时点各检验一次、任何一次越线就停，误报的概率。"""
    rng = np.random.default_rng(seed)
    step = n_per_arm // looks
    a = rng.binomial(step, p, (trials, looks)).cumsum(1)
    b = rng.binomial(step, p, (trials, looks)).cumsum(1)
    n = step * np.arange(1, looks + 1)
    pool = (a + b) / (2 * n)
    zs = np.abs(a - b) / n / np.sqrt(2 * pool * (1 - pool) / n)
    return float((zs > z).any(1).mean())

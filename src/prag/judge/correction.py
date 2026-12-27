"""裁判误差的修正：由灵敏度与特异度把裁判给出的合格率还原成真实合格率。"""

from __future__ import annotations

import numpy as np


def rogan_gladen(observed: float, sens: float, spec: float) -> float:
    """sens：真合格被判合格的比例；spec：真不合格被判不合格的比例。结果截断到 [0, 1]。"""
    d = sens + spec - 1
    if d <= 0:
        raise ValueError("裁判不比随机判断好，无法修正")
    return min(1.0, max(0.0, (observed + spec - 1) / d))


def corrected_interval(k: int, n: int, sens_hits: int, sens_n: int, spec_hits: int, spec_n: int, draws: int = 20000,
                       seed: int = 1) -> tuple[float, float, float]:
    """三个比例各用 Beta 后验抽样，传播校准样本带来的不确定性。返回点估计与 95% 区间。"""
    rng = np.random.default_rng(seed)
    o = rng.beta(k + 1, n - k + 1, draws)
    se = rng.beta(sens_hits + 1, sens_n - sens_hits + 1, draws)
    sp = rng.beta(spec_hits + 1, spec_n - spec_hits + 1, draws)
    d = se + sp - 1
    ok = d > 0.05
    t = np.clip((o[ok] + sp[ok] - 1) / d[ok], 0, 1)
    return rogan_gladen(k / n, sens_hits / sens_n, spec_hits / spec_n), float(np.quantile(t, .025)), float(np.quantile(t, .975))

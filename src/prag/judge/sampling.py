"""人工抽检的样本量与分层分配。"""

from __future__ import annotations

import math


def sample_size_proportion(p: float = 0.5, margin: float = 0.05, z: float = 1.96) -> int:
    """估计一个比例、要求误差不超过 margin 时的样本量（无限总体）。"""
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


def finite_population(n0: int, population: int) -> int:
    """有限总体修正：总体不大时，所需样本量可以减少。"""
    return math.ceil(n0 / (1 + (n0 - 1) / population))


def stratified_allocation(total: int, strata: dict[str, int], min_per_stratum: int = 0) -> dict[str, int]:
    """按各层规模比例分配样本，每层至少 min_per_stratum（高风险层可单独提高下限）。"""
    pop = sum(strata.values())
    alloc = {k: max(min_per_stratum, round(total * v / pop)) for k, v in strata.items()}
    return alloc

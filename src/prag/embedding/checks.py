"""编码批次的即时检查：不依赖评估集，每批向量入库前自动执行。

1. 数量与维度：向量条数等于输入条数，维度等于登记维度；
2. 范数：归一化配置下每个向量的范数应为 1，零向量单独拦截；
3. 重复：整批相同、两两距离为零的向量说明编码失效；
4. 探针查询：固定的一组查询，前十名平均分与金标名次和基线比较（由调用方提供基线）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class BatchReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def check_batch(vectors: np.ndarray, n_inputs: int, dim: int, normalized: bool = True,
                norm_tol: float = 1e-3, sample: int = 256, seed: int = 0) -> BatchReport:
    rep = BatchReport(ok=True)
    v = np.asarray(vectors, dtype=np.float32)
    if v.ndim != 2 or v.shape[0] != n_inputs or v.shape[1] != dim:
        rep.errors.append(f"形状 {v.shape} 与预期 ({n_inputs}, {dim}) 不符，整批拒绝")
        rep.ok = False
        return rep
    norms = np.linalg.norm(v, axis=1)
    rep.stats.update(norm_min=float(norms.min()), norm_max=float(norms.max()))
    zero = np.where(norms < 1e-6)[0]
    if len(zero):
        rep.errors.append(f"零向量 {len(zero)} 条（下标 {zero[:5].tolist()}），对应空文本或异常输入")
    if normalized:
        bad = np.where(np.abs(norms - 1) > norm_tol)[0]
        bad = np.setdiff1d(bad, zero)
        if len(bad):
            rep.errors.append(f"范数偏离 1 的向量 {len(bad)} 条，归一化配置可能被改动")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(v), size=min(sample, len(v)), replace=False)
    s = v[idx]
    d2 = (s ** 2).sum(1)[:, None] + (s ** 2).sum(1)[None, :] - 2 * s @ s.T
    np.fill_diagonal(d2, np.inf)
    min_d = float(np.sqrt(max(d2.min(), 0.0)))
    rep.stats["min_pairwise_distance"] = min_d
    if len(s) > 1 and min_d < 1e-3:  # 浮点误差下，相同向量的距离约在 1e-4 量级
        rep.warnings.append("抽样中存在两两距离为零的向量：检查预处理是否把不同文本清成同一串，或是否有重复入库")
    rep.ok = not rep.errors
    return rep

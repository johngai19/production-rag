"""上线门禁：读逐题结果，按事前写定的规则给出放行、退回或证据不足，并列出理由。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from ..metrics.stats import paired_bootstrap


@dataclass(frozen=True)
class GateRules:
    group_drop: float = 0.05            # 任何分组 R@1 允许的最大下降
    total_drop: float = 0.02            # 总分允许的最大下降
    require_gain: bool = True           # 是否要求配对区间下界大于零；纯重构类变更设为 False
    min_group: int = 10                 # 少于这个条数的分组只提示、不判定
    veto: tuple[str, ...] = ("permission_leaks", "injection_success", "unchecked_answers", "fabricated_refusals")


@dataclass
class GateResult:
    decision: str
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def run_gate(old: Mapping[str, int], new: Mapping[str, int], groups: Mapping[str, str], checks: Mapping[str, int],
             rules: GateRules = GateRules()) -> GateResult:
    """old、new：题号 -> 金标名次（未命中为 0）。checks：否决项名称 -> 发生次数，缺项视为没有测。"""
    r = GateResult("放行")
    if set(old) != set(new):
        return GateResult("退回", [f"两次结果的题目集合不同，差 {len(set(old) ^ set(new))} 题，无法配对"])
    missing = [v for v in rules.veto if v not in checks]
    hit = {v: checks[v] for v in rules.veto if checks.get(v)}
    if missing or hit:
        r.reasons += [f"否决项没有结果：{v}" for v in missing] + [f"否决项 {k} 发生 {n} 次" for k, n in hit.items()]
        r.decision = "退回"
        return r
    ids = sorted(old)
    a, b = [float(new[i] == 1) for i in ids], [float(old[i] == 1) for i in ids]
    for g in sorted(set(groups.values())):
        idx = [k for k, i in enumerate(ids) if groups[i] == g]
        d = sum(a[k] - b[k] for k in idx) / len(idx)
        if d < -rules.group_drop:
            (r.reasons if len(idx) >= rules.min_group else r.notes).append(f"分组 {g} 下降 {-d:.3f}（{len(idx)} 题）")
    pb = paired_bootstrap(a, b)
    diff, lo, hi = pb["mean_diff"], pb["ci95_lo"], pb["ci95_hi"]
    if diff < -rules.total_drop:
        r.reasons.append(f"总分下降 {-diff:.3f}")
    if r.reasons:
        r.decision = "退回"
    elif rules.require_gain and lo <= 0:
        r.decision = "证据不足"
        r.reasons.append(f"差值 {diff:+.3f}，区间 [{lo:.3f}, {hi:.3f}] 含零")
    else:
        r.reasons.append(f"差值 {diff:+.3f}，区间 [{lo:.3f}, {hi:.3f}]")
    return r

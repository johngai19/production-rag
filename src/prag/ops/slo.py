"""错误预算的消耗速率与告警判断。"""

from __future__ import annotations


def burn_rate(errors: int, total: int, slo: float) -> float:
    """窗口内的失败率除以允许的失败率；1 表示恰好在统计周期末用完预算。"""
    return (errors / total) / (1 - slo) if total else 0.0


def budget_used(rate: float, window_hours: float, period_days: int = 30) -> float:
    return rate * window_hours / (period_days * 24)


def should_page(long: tuple[int, int], short: tuple[int, int], slo: float, threshold: float) -> bool:
    """长窗口确认问题的规模，短窗口确认问题仍在发生，两者同时越线才呼叫。"""
    return burn_rate(*long, slo) >= threshold and burn_rate(*short, slo) >= threshold

"""自动扩容的模拟：到达率阶跃上升时，扩容判断周期与实例启动时间怎样影响响应时间。"""

from __future__ import annotations

import heapq
import math
import random

from .queueing import percentile


def simulate_autoscale(rate_before: float, rate_after: float, start_delay: float, *, step_at: float = 300.0, horizon: float = 1500.0,
                       service: float = 1.0, servers: int = 4, target: float = 0.7, check: float = 15.0, max_servers: int = 40, seed: int = 1) -> dict[str, float]:
    """单队列、先到先服务。每 check 秒按最近一个周期的到达率算出所需实例数，不足就启动新实例，start_delay 秒后可用；只扩不缩。"""
    rng = random.Random(seed)
    t, arr = 0.0, []
    while t < horizon:
        t += rng.expovariate(rate_after if t >= step_at else rate_before)
        arr.append(t)
    free = [0.0] * servers
    heapq.heapify(free)
    planned, next_check, seen = servers, check, 0
    waits, peak = [], servers
    for i, a in enumerate(arr):
        while next_check <= a:
            seen_now = sum(1 for x in arr[max(0, i - 2000):i] if next_check - check <= x < next_check)
            need = min(max_servers, math.ceil(seen_now / check * service / target))
            for _ in range(max(0, need - planned)):
                heapq.heappush(free, next_check + start_delay)
                planned += 1
            next_check += check
        f = heapq.heappop(free)
        begin = max(a, f)
        end = begin + max(0.05, rng.gauss(service, service * 0.3))
        heapq.heappush(free, end)
        if a >= step_at:
            waits.append((a, end - a))
    peak = planned
    lat = [w for _, w in waits]
    slow = [a for a, w in waits if w > 3 * service]
    return {"p50": percentile(lat, 50), "p95": percentile(lat, 95), "超过三倍服务时间的时长": (max(slow) - step_at) if slow else 0.0, "最终实例数": float(peak)}

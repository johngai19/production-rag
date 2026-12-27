"""多租户限流与调度：令牌桶，以及先到先服务与按租户轮转两种排队方式的模拟。"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

from .queueing import percentile


@dataclass
class TokenBucket:
    rate: float                     # 每秒补充的令牌
    burst: float                    # 桶容量，即允许的突发
    tokens: float = field(default=-1.0)
    at: float = 0.0

    def allow(self, now: float) -> bool:
        if self.tokens < 0:
            self.tokens = self.burst
        self.tokens = min(self.burst, self.tokens + (now - self.at) * self.rate)
        self.at = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


def simulate_tenants(rates: dict[str, float], service: float, servers: int, policy: str = "fifo", horizon: float = 3600.0,
                     burst: dict[str, tuple[float, float, float]] | None = None, limits: dict[str, tuple[float, float]] | None = None,
                     seed: int = 1) -> dict[str, dict[str, float]]:
    """rates：租户 -> 每秒请求数。burst：租户 ->（开始, 结束, 期间的到达率）。limits：租户 ->（令牌速率, 桶容量）。
    policy：fifo 为一个公共队列；rr 为每租户一个队列、轮流取一条。返回每个租户的响应时间分位数与被拒比例。"""
    rng = random.Random(seed)
    arrivals = []
    for name, r in rates.items():
        t = 0.0
        while t < horizon:
            now = r
            if burst and name in burst and burst[name][0] <= t < burst[name][1]:
                now = burst[name][2]
            t += rng.expovariate(now)
            arrivals.append((t, name))
    arrivals.sort()
    buckets = {n: TokenBucket(*v) for n, v in (limits or {}).items()}
    queues: dict[str, deque] = {n: deque() for n in rates}
    order, common = deque(rates), deque()
    free = [0.0] * servers
    out = {n: [] for n in rates}
    rejected = {n: 0 for n in rates}
    total = {n: 0 for n in rates}
    i = 0
    while i < len(arrivals) or common or any(queues.values()):
        k = min(range(servers), key=free.__getitem__)
        now = free[k]
        if not common and not any(queues.values()):
            if i >= len(arrivals):
                break
            now = max(now, arrivals[i][0])
        while i < len(arrivals) and arrivals[i][0] <= now:
            t, n = arrivals[i]
            i += 1
            total[n] += 1
            if n in buckets and not buckets[n].allow(t):
                rejected[n] += 1
            elif policy == "fifo":
                common.append((t, n))
            else:
                queues[n].append((t, n))
        if policy == "fifo":
            if not common:
                free[k] = now
                continue
            t, n = common.popleft()
        else:
            for _ in range(len(order)):
                n = order[0]
                order.rotate(-1)
                if queues[n]:
                    break
            else:
                free[k] = now
                continue
            t, n = queues[n].popleft()
        free[k] = max(now, t) + service * rng.uniform(0.6, 1.4)
        out[n].append(free[k] - t)
    return {n: {"p50": percentile(v, 50), "p95": percentile(v, 95), "rejected": rejected[n] / max(1, total[n])} for n, v in out.items() if v}

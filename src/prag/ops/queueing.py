"""排队、批处理窗口与对冲请求的离散事件模拟。只用于理解形态，不代替目标机器上的压测。"""

from __future__ import annotations

import heapq
import random
from typing import Callable


def percentile(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(p / 100 * len(s)))]


def simulate_queue(rate: float, service: Callable[[random.Random], float], servers: int, n: int = 40_000,
                   seed: int = 1, max_queue: int | None = None) -> dict[str, float]:
    """到达间隔服从指数分布，先到先服务。返回响应时间分位数、利用率与拒绝比例。"""
    rng = random.Random(seed)
    free = [0.0] * servers
    t = busy = 0.0
    resp: list[float] = []
    waiting: list[float] = []                 # 已入队请求的开始服务时刻
    rejected = 0
    for _ in range(n):
        t += rng.expovariate(rate)
        s = service(rng)
        while waiting and waiting[0] <= t:
            heapq.heappop(waiting)
        if max_queue is not None and len(waiting) >= max_queue and free[0] > t:
            rejected += 1
            continue
        start = max(t, heapq.heappop(free))
        heapq.heappush(free, start + s)
        if start > t:
            heapq.heappush(waiting, start)
        busy += s
        resp.append(start + s - t)
    warm = resp[len(resp) // 10:]
    return {"p50": percentile(warm, 50), "p95": percentile(warm, 95), "p99": percentile(warm, 99),
            "util": busy / (servers * max(free)), "rejected": rejected / n}


def simulate_batching(rate: float, window: float, max_batch: int, fixed: float, per_item: float,
                      n: int = 20_000, seed: int = 1) -> dict[str, float]:
    """单设备微批：队首请求等满 window 或攒够 max_batch 就发出，一批耗时 fixed + per_item × 条数。"""
    rng = random.Random(seed)
    arr, t = [], 0.0
    for _ in range(n):
        t += rng.expovariate(rate)
        arr.append(t)
    i, free, resp, sizes = 0, 0.0, [], []
    while i < n:
        ready = max(arr[i], free)
        close = max(ready, arr[i] + window)
        j = i
        while j < n and j - i < max_batch and arr[j] <= close:
            j += 1
        start = max(ready, arr[j - 1]) if j - i == max_batch else close
        free = start + fixed + per_item * (j - i)
        resp += [free - a for a in arr[i:j]]
        sizes.append(j - i)
        i = j
    return {"p50": percentile(resp, 50), "p95": percentile(resp, 95), "batch": n / len(sizes),
            "util": sum(fixed + per_item * s for s in sizes) / free}


def simulate_hedge(latency: Callable[[random.Random], float], after: float | None, n: int = 50_000,
                   seed: int = 1) -> dict[str, float]:
    """超过 after 仍未返回就发第二个请求，取先返回者。返回分位数与额外调用比例。"""
    rng = random.Random(seed)
    out, extra = [], 0
    for _ in range(n):
        a = latency(rng)
        if after is not None and a > after:
            extra += 1
            a = min(a, after + latency(rng))
        out.append(a)
    return {"p50": percentile(out, 50), "p95": percentile(out, 95), "p99": percentile(out, 99), "extra": extra / n}

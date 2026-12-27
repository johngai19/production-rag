"""增量通道的优先级调度模拟：批量导入与紧急通告共用处理能力时，各类任务要等多久。"""

from __future__ import annotations

import random
from collections import deque

from .queueing import percentile


def simulate_ingest(bulk: int, per_hour: dict[str, float], capacity_per_hour: float, policy: str, reserve: float = 0.1,
                    hours: float = 24.0, seed: int = 1) -> dict[str, dict[str, float]]:
    """bulk 篇批量导入在 0 时刻一次到达；per_hour 为其余各类每小时到达数，字典次序即优先级。
    policy：fifo；strict（高优先级先做，批量最低）；reserve（同 strict，但保留一定比例的处理次数给批量）。返回各类等待时间（分钟）。"""
    rng = random.Random(seed)
    jobs = [(0.0, "批量导入")] * bulk
    for name, r in per_hour.items():
        t = 0.0
        while (t := t + rng.expovariate(r)) < hours:
            jobs.append((t, name))
    jobs.sort(key=lambda x: x[0])
    order = [*per_hour, "批量导入"]
    q = {n: deque() for n in order}
    fifo: deque = deque()
    wait: dict[str, list[float]] = {n: [] for n in order}
    now, i, n_done, step = 0.0, 0, 0, 1.0 / capacity_per_hour
    while i < len(jobs) or any(q.values()) or fifo:
        while i < len(jobs) and jobs[i][0] <= now:
            (fifo if policy == "fifo" else q[jobs[i][1]]).append(jobs[i])
            i += 1
        if not fifo and not any(q.values()):
            now = jobs[i][0]
            continue
        if policy == "fifo":
            a, name = fifo.popleft()
        else:
            pick = next(n for n in order if q[n])
            if policy == "reserve" and q["批量导入"] and n_done % round(1 / reserve) == 0:
                pick = "批量导入"
            a, name = q[pick].popleft()
        now += step
        n_done += 1
        wait[name].append((now - a) * 60)
    return {n: {"p50": percentile(w, 50), "p95": percentile(w, 95), "最长": max(w), "条数": len(w)} for n, w in wait.items() if w}

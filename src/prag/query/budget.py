"""查询加工的执行器：缓存、超时预算与失败放行。

每项加工给出名称、触发条件与函数；加工失败或超时不影响主链，按未加工继续。缓存键由加工名、
提示版本、模型版本与规范化后的问题组成，任一变化都不会误用旧结果。
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Step:
    name: str
    run: Callable[[str], Any]
    trigger: Callable[[str], bool]
    timeout: float
    version: str                       # 提示与模型的版本


@dataclass
class QueryProcessor:
    steps: list[Step]
    total_budget: float = 1.0
    cache: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def key(step: Step, q: str) -> str:
        norm = " ".join(unicodedata.normalize("NFKC", q).split())
        return hashlib.sha256(f"{step.name}|{step.version}|{norm}".encode()).hexdigest()

    def __call__(self, q: str) -> tuple[dict[str, Any], list[dict]]:
        results, log = {}, []
        deadline = time.monotonic() + self.total_budget
        pool = cf.ThreadPoolExecutor(max_workers=max(1, len(self.steps)))
        futures = {}
        for s in self.steps:
            if not s.trigger(q):
                log.append({"step": s.name, "status": "not_triggered"})
            elif (k := self.key(s, q)) in self.cache:
                results[s.name] = self.cache[k]
                log.append({"step": s.name, "status": "cache"})
            else:
                futures[s.name] = (s, k, pool.submit(s.run, q), time.monotonic())
        for name, (s, k, fut, t0) in futures.items():
            left = min(t0 + s.timeout, deadline) - time.monotonic()
            try:
                results[name] = self.cache[k] = fut.result(timeout=max(0.0, left))
                log.append({"step": name, "status": "ok"})
            except cf.TimeoutError:
                log.append({"step": name, "status": "timeout"})
            except Exception as err:  # noqa: BLE001
                log.append({"step": name, "status": f"error:{type(err).__name__}"})
        pool.shutdown(wait=False, cancel_futures=True)
        return results, log

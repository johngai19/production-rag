"""同一个键的并发请求只执行一次计算，其余等待并共享结果。"""

from __future__ import annotations

import threading
from concurrent.futures import Future
from typing import Any, Callable


class SingleFlight:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[str, Future] = {}

    def do(self, key: str, fn: Callable[[], Any], timeout: float | None = None) -> tuple[Any, bool]:
        """返回（结果, 是否由本次调用执行）。执行失败时，等待者得到同一个异常，下一次调用会重新执行。"""
        with self._lock:
            fut = self._running.get(key)
            leader = fut is None
            if leader:
                fut = self._running[key] = Future()
        if not leader:
            return fut.result(timeout), False
        try:
            value = fn()
        except BaseException as err:
            with self._lock:
                self._running.pop(key, None)
            fut.set_exception(err)
            raise
        with self._lock:
            self._running.pop(key, None)
        fut.set_result(value)
        return value, True

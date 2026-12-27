"""带哈希链的审计日志：每条记录包含上一条的摘要，改动、删除、插入任何一条都会使其后的链断开。"""

from __future__ import annotations

import hashlib
import hmac
import json


class AuditLog:
    def __init__(self, key: bytes):
        self._key = key
        self.rows: list[dict] = []

    def _mac(self, body: dict, prev: str) -> str:
        raw = json.dumps(body, ensure_ascii=False, sort_keys=True).encode() + prev.encode()
        return hmac.new(self._key, raw, hashlib.sha256).hexdigest()

    def append(self, actor: str, action: str, target: str, at: str) -> str:
        prev = self.rows[-1]["mac"] if self.rows else "0" * 64
        body = {"seq": len(self.rows) + 1, "at": at, "actor": actor, "action": action, "target": target}
        self.rows.append({**body, "mac": self._mac(body, prev)})
        return self.rows[-1]["mac"]

    def verify(self, anchor: str | None = None, anchor_seq: int | None = None) -> tuple[bool, int | None, str]:
        """返回（是否完好, 首个异常的序号, 原因）。anchor 是另行保存的某一条摘要，用于发现尾部被截断。"""
        prev = "0" * 64
        for i, r in enumerate(self.rows, 1):
            body = {k: r[k] for k in ("seq", "at", "actor", "action", "target")}
            if r["seq"] != i or not hmac.compare_digest(self._mac(body, prev), r["mac"]):
                return False, i, "内容或次序被改动"
            prev = r["mac"]
        if anchor is not None and (len(self.rows) < anchor_seq or self.rows[anchor_seq - 1]["mac"] != anchor):
            return False, anchor_seq, "与外部锚点不符，尾部可能被截断"
        return True, None, ""

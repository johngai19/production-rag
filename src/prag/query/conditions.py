"""从问题中抽取可计算的条件：时间点与区间、数值比较、否定与排除。规则优先，抽不出就返回空。"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

_DATE = re.compile(r"(\d{4})\s*年\s*(?:(\d{1,2})\s*月)?\s*(?:(\d{1,2})\s*[日号])?")
_NUM = re.compile(r"(\d+(?:\.\d+)?)\s*(mg/m³|℃|°C|小时|MPa|N·m|mm)")
_CMP = [("≥", re.compile(r"(?:不低于|不少于|至少|大于等于|以上)")), ("≤", re.compile(r"(?:不超过|不高于|至多|小于等于|以下|以内)")),
        (">", re.compile(r"(?:高于|超过|大于|多于)")), ("<", re.compile(r"(?:低于|小于|不到|少于)"))]
_NEG = re.compile(r"(?:不含|不包括|不要|除了|除)\s*(HY-[A-Z]\d+|V\d+\.\d+|E[KBD]\d{2})")


@dataclass
class Conditions:
    valid_from: str | None = None             # 生效日期不早于
    valid_at: str | None = None               # 查询时点
    numbers: list[tuple[str, float, str]] = field(default_factory=list)      # （比较符, 数值, 单位）
    exclude: list[str] = field(default_factory=list)


def extract_conditions(q: str) -> Conditions:
    c = Conditions()
    m = _DATE.search(q)
    if m:
        y, mo, d = int(m[1]), int(m[2] or 1), int(m[3] or 1)
        try:
            day = dt.date(y, mo, d).isoformat()
        except ValueError:
            day = None
        tail = q[m.end():m.end() + 6]
        if day and re.match(r"\s*(之后|以后|起|以来|后)", tail):
            c.valid_from = day
        elif day and m[2]:
            c.valid_at = day
    for n in _NUM.finditer(q):
        around = q[max(0, n.start() - 5):n.start()] + "|" + q[n.end():n.end() + 3]
        op = next((s for s, p in _CMP if p.search(around)), "=")
        c.numbers.append((op, float(n[1]), n[2]))
    c.exclude = _NEG.findall(q)
    return c

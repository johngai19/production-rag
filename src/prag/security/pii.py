"""个人信息的识别与脱敏。能用校验位确认的先确认，减少把订单号、文档编号误当成证件号。"""

from __future__ import annotations

import re
from typing import Callable


def _id_ok(s: str) -> bool:
    w, c = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2], "10X98765432"
    return "1900" <= s[6:10] <= "2099" and "01" <= s[10:12] <= "12" and "01" <= s[12:14] <= "31" and c[sum(int(a) * b for a, b in zip(s, w)) % 11] == s[17].upper()


def _luhn_ok(s: str) -> bool:
    d = [int(c) for c in s][::-1]
    return (sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0


RULES: list[tuple[str, re.Pattern, Callable[[str], bool], Callable[[str], str]]] = [
    ("证件号", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), _id_ok, lambda s: s[:3] + "*" * 11 + s[-4:]),
    ("银行卡号", re.compile(r"(?<!\d)[3-6]\d{14,18}(?!\d)"), _luhn_ok, lambda s: s[:4] + "*" * (len(s) - 8) + s[-4:]),
    ("手机号", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), lambda s: True, lambda s: s[:3] + "****" + s[-4:]),
    ("电子邮箱", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"), lambda s: True, lambda s: s[0] + "***" + s[s.index("@"):]),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for name, pat, ok, mask in RULES:
        def sub(m: re.Match, name=name, ok=ok, mask=mask) -> str:
            if not ok(m.group(0)):
                return m.group(0)
            counts[name] = counts.get(name, 0) + 1
            return mask(m.group(0))
        text = pat.sub(sub, text)
    return text, counts

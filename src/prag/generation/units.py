"""数值与单位的归一比较：同一个量的不同写法视为相等，换算须有明确的换算关系。"""

from __future__ import annotations

import re
import unicodedata
from fractions import Fraction

_ALIAS = {"n·m": "N·m", "n.m": "N·m", "nm": "N·m", "牛米": "N·m", "牛·米": "N·m", "h": "小时", "小时": "小时", "hr": "小时", "min": "分钟", "分钟": "分钟",
          "mpa": "MPa", "兆帕": "MPa", "kpa": "kPa", "bar": "bar", "ω": "Ω", "欧": "Ω", "欧姆": "Ω", "mω": "MΩ", "兆欧": "MΩ", "mm": "mm", "毫米": "mm",
          "cm": "cm", "厘米": "cm", "mg/m3": "mg/m³", "毫克每立方米": "mg/m³", "%": "%", "天": "天", "日": "天", "个月": "个月", "月": "个月"}
_FACTOR = {("kPa", "MPa"): Fraction(1, 1000), ("bar", "MPa"): Fraction(1, 10), ("cm", "mm"): Fraction(10), ("分钟", "小时"): Fraction(1, 60), ("天", "小时"): Fraction(24)}
_QTY = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(" + "|".join(sorted((re.escape(k) for k in _ALIAS), key=len, reverse=True)) + r")(?![a-z])", re.I)


def quantities(text: str) -> list[tuple[Fraction, str]]:
    s = unicodedata.normalize("NFKC", text).replace("Ω", "Ω").lower()
    return [(Fraction(n.replace(",", "")), _ALIAS[u.lower()]) for n, u in _QTY.findall(s)]


def same_quantity(a: tuple[Fraction, str], b: tuple[Fraction, str]) -> bool:
    if a[1] == b[1]:
        return a[0] == b[0]
    for x, y in ((a, b), (b, a)):
        f = _FACTOR.get((x[1], y[1]))
        if f is not None:
            return x[0] * f == y[0]
    return False


def supported(claim: str, evidence: str) -> list[tuple[str, bool]]:
    ev = quantities(evidence)
    return [(f"{float(n):g} {u}", any(same_quantity((n, u), e) for e in ev)) for n, u in quantities(claim)]

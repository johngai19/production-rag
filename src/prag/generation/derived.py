"""派生值：证据里没有、由证据中的数值经算式得到的数值。

答案中的数值分三类：原文值（证据中逐字出现）、派生值（带固定格式的算式标记，
基值与系数都在证据中，算术正确）、无出处值（其余一切）。判定在校验层由程序完成。
固定标记格式：数值 单位（派生值，算式：基值 单位 × 分数，依据 [E编号]）
"""

from __future__ import annotations

import re
from fractions import Fraction

# Matches the marker in Chinese: (derived value, formula: BASE UNIT × COEFFICIENT, based on [En])
DERIVED_RE = re.compile(r"（派生值，算式：([\d.]+)\s*([^\s×]+)\s*×\s*([\d/]+)，依据 \[E(\d+)\]）")
_CN_FRAC = {"三分之二": "2/3", "二分之一": "1/2", "三分之一": "1/3", "四分之三": "3/4"}


def classify_value(answer_num: str, answer_sent: str, cited_text: str) -> str:
    compact = cited_text.replace(" ", "")
    # 按完整数值匹配：「2000小时」不能在「12000小时」里被找到
    if re.search(r"(?<![\d.])" + re.escape(answer_num.replace(" ", "")), compact):
        return "原文值"
    m = DERIVED_RE.search(answer_sent)
    if not m:
        return "无出处值"
    base, unit, frac = m.group(1), m.group(2), m.group(3)
    base_in_ctx = (base + unit) in compact
    frac_in_ctx = frac in compact or any(cn in compact and f == frac for cn, f in _CN_FRAC.items())
    try:
        value = float(re.sub(r"[^\d.]", "", answer_num))
        exact = float(Fraction(frac) * Fraction(base))
        ok = abs(exact - value) <= max(1e-9, 0.005 * abs(exact))   # 允许按四舍五入写出的近似值（如 333 或 333.3）
    except (ValueError, ZeroDivisionError):
        ok = False
    return "派生值" if (base_in_ctx and frac_in_ctx and ok) else "无出处值"

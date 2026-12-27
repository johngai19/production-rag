"""校验器的变异测试：对正确答案施加已知的篡改，统计校验器能拦下哪些。"""

from __future__ import annotations

import re
from collections.abc import Callable

NUM = re.compile(r"(\d+(?:\.\d+)?)(\s*(?:小时|个月|N·m|MPa|MΩ))")


def _num(a: str) -> str | None:
    m = NUM.search(a)
    return a[:m.start(1)] + str(int(float(m[1]) * 2)) + a[m.end(1):] if m else None


def _digits(a: str) -> str | None:
    m = NUM.search(a)
    if not m or len(m[1]) < 2 or m[1][0] == m[1][1]:
        return None
    return a[:m.start(1)] + m[1][1] + m[1][0] + m[1][2:] + a[m.end(1):]


def _unit(a: str) -> str | None:
    return a.replace("小时", "天", 1) if "小时" in a else a.replace("N·m", "kgf·m", 1) if "N·m" in a else None


def _model(a: str) -> str | None:
    return re.sub(r"HY-([A-Z])(\d+)", lambda m: f"HY-{m[1]}{int(m[2]) + 1}", a, count=1) if re.search(r"HY-[A-Z]\d+", a) else None


def _cite(a: str) -> str | None:
    return a.replace("[E1]", "[E9]") if "[E1]" in a else None


def _drop_condition(a: str) -> str | None:
    return re.sub(r"，?(?:粉尘|若|当)[^。]*", "", a) if re.search(r"粉尘|若|当", a) else None


def _negate(a: str) -> str | None:
    return a.replace("须", "无须", 1) if "须" in a else None


def _swap_item(a: str) -> str | None:
    for x, y in (("润滑油", "冷却液"), ("空气滤芯", "油气分离滤芯"), ("法兰螺栓", "端盖螺栓"), ("地脚螺栓", "联轴器螺栓"), ("端盖螺栓", "地脚螺栓"), ("联轴器螺栓", "法兰螺栓"), ("皮带", "轴承"), ("冷却液", "润滑油"), ("油气分离滤芯", "空气滤芯")):
        if x in a:
            return a.replace(x, y)
    return None


MUTATIONS: dict[str, Callable[[str], str | None]] = {
    "数值翻倍": _num, "前两位数字对调": _digits, "单位替换": _unit, "型号改一位": _model, "引用编号不存在": _cite,
    "事项或部位张冠李戴": _swap_item, "删去条件句": _drop_condition, "改成否定": _negate}


def mutation_report(answers: list[tuple[str, list[str]]], caught: Callable[[str, list[str]], bool]) -> dict[str, tuple[int, int]]:
    """answers 为（正确答案, 证据列表）。返回 {篡改方式: (拦下数, 施加数)}，并附未篡改时的误拦。"""
    out = {"未篡改": (sum(caught(a, c) for a, c in answers), len(answers))}
    for name, f in MUTATIONS.items():
        made = [(m, c) for a, c in answers if (m := f(a)) and m != a]
        out[name] = (sum(caught(m, c) for m, c in made), len(made))
    return out

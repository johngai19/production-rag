"""证据冲突的检测与处置。

冲突检测放在组装阶段、去重之前：按事实键（型号＋事项，或型号＋部位）分组，组内出现
两个以上不同数值即为冲突。处置顺序：先按参考日期排除尚未生效的来源；再按来源优先级
（通告高于手册与规程）；再按版本优先级（生效日期晚者优先）；仍无法分出高下的同级
冲突并列呈现。参考日期由系统配置给定，不由模型推断。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FactBlock:
    eid: str
    key: str            # 事实键，如 "HY-K110|端盖螺栓"
    value: str
    kind: str           # manual / procedure / notice
    version: str
    effective: str      # YYYY-MM-DD


def detect_conflicts(blocks: list[FactBlock]) -> list[dict]:
    groups: dict[str, list[FactBlock]] = {}
    for b in blocks:
        groups.setdefault(b.key, []).append(b)
    return [{"key": k, "items": v} for k, v in groups.items() if len({b.value for b in v}) > 1]


def resolve(conflict: dict, reference_date: str) -> dict:
    items = [b for b in conflict["items"] if b.effective <= reference_date]
    pending = [b for b in conflict["items"] if b.effective > reference_date]
    if not items:
        return {"mode": "none_effective", "pending": pending}
    notices = [b for b in items if b.kind == "notice"]
    pool = notices or items
    latest = max(b.effective for b in pool)
    top = [b for b in pool if b.effective == latest]
    if len({b.value for b in top}) == 1:
        return {"mode": "select", "chosen": top[0], "superseded": [b for b in items if b is not top[0]],
                "pending": pending}
    return {"mode": "present_both", "items": top, "pending": pending}

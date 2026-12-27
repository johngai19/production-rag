"""冲突处置的补充：用户指定版本时按所问版本作答；同级冲突由程序写出并列文本。"""

from __future__ import annotations

import re

from .conflicts import FactBlock, resolve

_VER = re.compile(r"V\d+\.\d+")


def resolve_for_question(conflict: dict, question: str, reference_date: str) -> dict:
    """问题写明版本且冲突组中有该版本的手册或规程时选它，另附现行值供提示；否则退回 resolve。"""
    asked = _VER.search(question)
    base = resolve(conflict, reference_date)
    if not asked:
        return base
    hit = [b for b in conflict["items"] if b.version == asked.group(0) and b.kind != "notice"]
    if not hit:
        return {**base, "note": f"资料中没有 {asked.group(0)} 版的记载"}
    current = base.get("chosen")
    return {"mode": "select_requested", "chosen": hit[0], "current": current if current and current.value != hit[0].value else None,
            "pending": base.get("pending", [])}


def render(result: dict, unit_name: str) -> str:
    """把处置结果写成答案文本，不经过生成模型。"""
    def src(b: FactBlock) -> str:
        return f"{b.version}，{b.effective} 生效 [{b.eid}]"
    if result["mode"] == "present_both":
        parts = "；".join(f"{b.value}（{src(b)}）" for b in result["items"])
        return f"{unit_name}在两份同级资料中的记载不一致：{parts}。请联系技术支持确认后再执行。"
    if result["mode"] == "select_requested":
        c = result["chosen"]
        tail = f"现行要求为 {result['current'].value}（{src(result['current'])}）。" if result.get("current") else ""
        return f"按 {c.version} 版，{unit_name}为 {c.value}（{src(c)}）。{tail}"
    if result["mode"] == "select":
        return f"{unit_name}为 {result['chosen'].value}（{src(result['chosen'])}）。"
    return f"{unit_name}的记载均未生效，暂无现行值。"

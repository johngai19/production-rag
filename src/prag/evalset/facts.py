"""由语料规格派生事实表。

事实表的一行对应语料中的一条可核查断言：维护周期（maint）、
紧固扭矩（torque）或故障处置（fault）。每行都能定位到唯一的来源
文档与节，评估集的金标由事实行直接给出，不需要人工回查正文。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def _fact_from_record(rec: dict) -> dict:
    base = {"doc_id": rec["doc_id"], "product": rec["model"], "version": rec["version"],
            "effective": rec["effective"]}
    if rec["type"] == "manual":
        return {**base, "kind": "maint", "item": rec["item"], "value": rec["period"],
                "unit": rec["unit"], "breakin": rec["breakin"],
                "section": f"第 {rec['section']} 节 {rec['item']}"}
    if rec["type"] == "notice":
        return {**base, "kind": "torque", "part": rec["part"], "value": rec["torque"],
                "unit": "N·m", "section": "新要求"}
    if rec["type"] == "procedure":
        return {**base, "kind": "fault", "code": rec["code"], "fault": rec["fault"],
                "cause": rec["cause"], "fix": rec["steps"], "section": "处理步骤"}
    raise ValueError(f"未知记录类型：{rec['type']}")


def build_facts(spec_path: str | Path) -> list[dict]:
    """读取语料规格，返回事实表（每篇文档一条主事实）。"""
    with open(spec_path, encoding="utf-8") as fh:
        records = json.load(fh)["documents"]
    return [_fact_from_record(r) for r in records]


def write_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    """写出 JSON Lines，返回行数。"""
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

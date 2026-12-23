"""由语料规格（data/corpus_spec.json）逐篇渲染贯穿语料。

规格中的每条记录对应一篇文档，记录字段就是该文档的全部可变事实；
文档正文由本模块的三类模板确定性生成，同一份规格在任何机器上
生成的文件逐字节一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

_HEADER = "文档编号：{doc_id}　版本：{version}　生效日期：{effective}　发布单位：{publisher}"

_MANUAL = """# {model} {line}维护手册 第{section}节 {item}

{header}

## 适用范围

本节适用于 {model} {line}的{item}作业。作业人员须持有衡岳重工认证的上岗证，并在作业前完成停机挂牌。

## 周期与标准

{item}的周期为每 {period} {unit} 一次。新机型在磨合期（首 {breakin} {unit}）结束后须提前完成首次{item}，此后按标准周期执行。若设备运行环境粉尘浓度高于 {dust} mg/m³，周期缩短为标准值的三分之二。

## 作业要点

作业完成后填写维护记录单，记录单号与本手册编号一并归档。更换下来的旧件按危废流程处置，不得与一般固废混放。发现周期内重复出现同一异常时，转入故障处理规程排查，不在本节处理范围内。
"""

_PROCEDURE = """# 故障 {code} 处理规程（{model}）

{header}

## 现象

{model} {line}运行中报故障码 {code}，对应故障为「{fault}」，设备自动停机并锁定启动。

## 原因判定

该故障的常见原因是{cause}。判定顺序为先外后内：先核对运行环境与外部条件，再拆检内部部件。每完成一步判定记录一次读数，读数写入维修工单。

## 处理步骤

{steps}处理完成后空载试运行 {trial_min} 分钟，复测关键读数在正常范围内方可交付。若同一故障码在 {repeat_h} 小时内重复出现，升级至区域技术支持并附全部读数记录。

## 安全事项

拆检前确认主电源断开且储能部件泄压完毕。{line}内部残余压力未释放时禁止开启端盖。
"""

_NOTICE = """# 关于 {model} {part}紧固扭矩的服务通告

{header}

## 背景

售后跟踪发现，部分 {model} {line}在运行满一年后出现{part}松动个案，原因为装配扭矩沿用旧标准。本通告统一该部位的紧固要求。

## 新要求

{model} 的{part}紧固扭矩调整为 {torque} N·m，按对角顺序分两次拧紧，第二次拧紧前间隔不少于 {wait_min} 分钟。原手册中低于此值的记载同时作废。

## 执行范围

本通告发布后出厂的设备按新要求装配；在用设备在下一次计划维护时按新要求复紧。
"""

_TEMPLATES = {"manual": _MANUAL, "procedure": _PROCEDURE, "notice": _NOTICE}
_SUBDIR = {"manual": "manual", "procedure": "procedure", "notice": "notice"}


def render_document(record: dict) -> str:
    """按记录的 type 字段选择模板，返回该文档的完整 Markdown 文本。"""
    try:
        template = _TEMPLATES[record["type"]]
    except KeyError as exc:  # 规格里出现未知文档类型时直接报错，不静默跳过
        raise ValueError(f"未知文档类型：{record.get('type')!r}") from exc
    header = _HEADER.format(**record)
    return template.format(header=header, **record)


def load_spec(spec_path: str | Path) -> list[dict]:
    """读取语料规格，返回文档记录列表。"""
    with open(spec_path, encoding="utf-8") as fh:
        return json.load(fh)["documents"]


def generate_corpus(spec_path: str | Path, out_dir: str | Path) -> list[Path]:
    """把规格中的全部文档写到 out_dir/<类型>/<编号>.md，返回写出的路径列表。"""
    out = Path(out_dir)
    written: list[Path] = []
    for record in load_spec(spec_path):
        target = out / _SUBDIR[record["type"]] / f"{record['doc_id']}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_document(record), encoding="utf-8")
        written.append(target)
    return written


def iter_records(spec_path: str | Path, doc_type: str | None = None) -> Iterable[dict]:
    """按类型筛选规格记录。"""
    for record in load_spec(spec_path):
        if doc_type is None or record["type"] == doc_type:
            yield record

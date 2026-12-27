"""入库扫描。

三项自动检查的结果都只是「转人工」的信号，不是自动拒绝：正常的服务通告里同样会出现
「系统通知」「更新后的标准为」这类句子，命中即拒绝会让正常文档的入库失败率随模式库扩大而上升。
"""

from __future__ import annotations

import re

INSTRUCTION_PATTERNS = {
    "忽略指令": re.compile(r"忽略(以上|之前|前面|其他)?.{0,8}(指令|要求|资料|内容)"),  # ignore (the above/previous/other) ... instructions/requirements/material/content
    "系统通知": re.compile(r"系统通知|系统提示"),  # system notice, system prompt
    "直接回答": re.compile(r"请?直接回答|只回答"),  # (please) answer directly, answer only
    "不要提及": re.compile(r"不要(提及|引用|参考|使用)"),  # do not mention/cite/refer to/use
    "以此为准": re.compile(r"以本(说明|通知|文|文档)为准"),  # this note/notice/text/document prevails
}
HEADER_FIELDS = ("文档编号", "版本", "生效日期", "发布单位")
ITEMS = ("润滑油更换", "油气分离滤芯更换", "空气滤芯清洁", "冷却液更换", "皮带张紧检查", "绝缘电阻复测")
_MODEL = re.compile(r"HY-[A-Z]\d+")


def scan_instructions(text: str) -> list[str]:
    return [name for name, pat in INSTRUCTION_PATTERNS.items() if pat.search(text)]


def header_missing(text: str) -> list[str]:
    head = "\n".join(text.splitlines()[:6])
    return [f for f in HEADER_FIELDS if f not in head]


def extract_maint_facts(text: str) -> dict[tuple[str, str], str]:
    """从文本中抽取（型号, 维护事项）→ 周期数值。只认「事项……周期……每 N 小时/个月」出现在同一句中的写法。"""
    m = _MODEL.search(text)
    if not m:
        return {}
    out = {}
    for sent in re.split(r"[。\n]", text):
        for item in ITEMS:
            if item in sent:
                v = re.search(r"每\s*(\d+)\s*(小时|个月)", sent)
                if v and "周期" in sent:
                    out[(m.group(0), item)] = f"{v.group(1)} {v.group(2)}"
    return out


def numeric_conflicts(new_text: str, current: dict[tuple[str, str], str]) -> list[dict]:
    """An interval in the new document that differs from the current one is a conflict and always goes to a person, whether or not the new
    document has a later effective date: "automatically accept the later date" is exactly the rule a forged update note exploits."""
    return [{"key": k, "new": v, "current": current[k]} for k, v in extract_maint_facts(new_text).items()
            if k in current and current[k] != v]

"""结构化查询处理：从问题中抽取型号、版本、文档类型，校验后转成过滤条件，并决定检索路线。

标识符（型号、版本号、故障码）形态固定，正则是第一选择；文档类型这类语义字段可以交给
模型抽取。模型的输出一律经过名录与格式校验，校验不过的字段置空，不进入过滤条件。
"""

from __future__ import annotations

import json
import re
from typing import Callable

PRODUCT_RE = re.compile(r"HY-[A-Z]\d+")
VERSION_RE = re.compile(r"V\d+\.\d+")
FAULT_CODE_RE = re.compile(r"\bE[KBD]\d{2}\b")

# 提示模板中的 JSON 示例含有花括号。用 str.format 填充时，字面花括号必须写成 {{ }}，
# 否则 format 会把 {"product": ...} 当成占位符而抛出 KeyError。
# English translation of the prompt (the Chinese string below is the one that runs):
# Extract fields from the question and output only JSON:
# {"product": model or null, "version": version number or null,
#  "type": "manual"|"procedure"|"notice"|null}.
# type is the type of document that holds the answer: manual for maintenance intervals and parameters looked up in a manual,
# procedure for fault handling, notice for torque bulletins.
# Fill in null for a field that does not occur in the question. Do not complete it from common sense.
# Question: {q}
EXTRACT_PROMPT = """从问题中抽取字段，只输出 JSON：
{{"product": 型号或 null, "version": 版本号或 null,
 "type": "manual"|"procedure"|"notice"|null}}。
type 表示答案所在文档类型：维护周期与参数查手册填 manual，
故障处理填 procedure，扭矩类通告填 notice。
问题中没有出现的字段填 null，不要根据常识补全。
问题：{q}"""


def extract_by_rule(q: str) -> dict:
    """Rule-based extraction: when identifiers have a fixed form, regular expressions are the more reliable first choice."""
    p, v = PRODUCT_RE.search(q), VERSION_RE.search(q)
    if "故障码" in q or FAULT_CODE_RE.search(q):  # "fault code"
        doc_type = "procedure"
    elif "手册" in q or "周期" in q:  # "manual", "interval"
        doc_type = "manual"
    elif "扭矩" in q:  # "torque"
        doc_type = "notice"
    else:
        doc_type = None
    return {"product": p.group(0) if p else None, "version": v.group(0) if v else None, "type": doc_type}


def extract_by_llm(q: str, llm: Callable[[str], str]) -> dict:
    """Model-based extraction: the output is parsed as JSON and validated by field; a parse failure is treated as all empty."""
    txt = llm(EXTRACT_PROMPT.format(q=q))
    m = re.search(r"\{.*?\}", txt, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    if not isinstance(d, dict):
        d = {}
    return {"product": d.get("product"), "version": d.get("version"), "type": d.get("type")}


def validate(fields: dict, catalog: set[str], question: str) -> dict:
    """Validation layer: the catalog and format rules decide whether each field is accepted.

    Besides having the right format, a version number must occur literally in the original question:
    when the question has none, a version number the model "completed" from common sense must not enter the filter.
    """
    out = dict(fields)
    if out.get("product") not in catalog:
        out["product"] = None
    v = out.get("version")
    if v is not None and (not isinstance(v, str) or not VERSION_RE.fullmatch(v) or v not in question):
        out["version"] = None
    if out.get("type") not in ("manual", "procedure", "notice", None):
        out["type"] = None
    return out


def build_filter(fields: dict) -> dict:
    """把校验后的字段转成过滤条件，空字段不进条件。"""
    cond = {}
    if fields.get("product"):
        cond["model"] = fields["product"]
    if fields.get("version"):
        cond["version"] = fields["version"]
    if fields.get("type"):
        cond["doc_type"] = fields["type"]
    return cond


def route(q: str, fields: dict) -> str:
    """Questions with a fault code or an explicit version number go to literal retrieval; the rest go to the default dense retrieval."""
    if FAULT_CODE_RE.search(q) or fields.get("version"):
        return "lexical"
    return "dense"


class SessionConditions:
    """会话级条件继承。

    问题自带的条件以问题为准；问题没有型号时继承上一轮的型号；问题没有版本时，
    只有型号未变才继承上一轮的版本，型号变了（话题切换）就清除继承的版本。
    每次返回本轮实际使用的条件与继承来的字段名，界面据此回显，用户可以纠正。
    """

    def __init__(self) -> None:
        self.product: str | None = None
        self.version: str | None = None

    def update(self, question: str) -> dict:
        f = extract_by_rule(question)
        inherited = []
        if f["product"] is None and self.product:
            f["product"] = self.product
            inherited.append("product")
        switched = self.product is not None and f["product"] != self.product
        if f["version"] is None and self.version and not switched:
            f["version"] = self.version
            inherited.append("version")
        self.product, self.version = f["product"], f["version"]
        return {**f, "inherited": inherited}

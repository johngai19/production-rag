"""结构化答案：四个字段与四层校验。

conclusion（直接回答）、evidence_ids（依据的证据编号）、conditions（适用条件）、
uncovered（证据未覆盖的部分）。校验依次检查：能否解析为 JSON；必填字段齐全、类型
正确、没有多余字段；evidence_ids 都在本次送入的编号集合内；conclusion 中的事实实体
都能在 evidence_ids 所指的证据中找到。第四层不能省：前三层只保证形状，不保证内容。
"""

from __future__ import annotations

import json
import re

from .derived import DERIVED_RE, classify_value
from .citations import entities

ANSWER_SCHEMA = {
    "type": "object",
    "required": ["conclusion", "evidence_ids", "conditions", "uncovered"],
    "properties": {
        "conclusion": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "conditions": {"type": "string"},
        "uncovered": {"type": "string"},
    },
    "additionalProperties": False,
}
_TYPES = {"string": str, "array": list, "boolean": bool, "object": dict}


def _extract_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def validate_structured(text: str, ctx_texts: dict[str, str], schema: dict = ANSWER_SCHEMA,
                        optional: set[str] = frozenset()) -> tuple[dict | None, list[str]]:
    """ctx_texts：编号（如 "E1"）到证据文本。返回（对象, 错误列表）。optional 为允许出现的可选字段。"""
    obj = _extract_json(text)
    if not isinstance(obj, dict):
        return None, ["parse:不是合法的 JSON 对象"]
    errs = []
    for f in schema["required"]:
        if f not in obj:
            errs.append(f"missing:{f}")
        elif not isinstance(obj[f], _TYPES[schema["properties"][f]["type"]]):
            errs.append(f"type:{f}")
    extra = set(obj) - set(schema["properties"]) - set(optional)
    if extra and schema.get("additionalProperties") is False:
        errs.append("extra:" + ",".join(sorted(extra)))
    ids = obj.get("evidence_ids") if isinstance(obj.get("evidence_ids"), list) else []
    bad = [i for i in ids if i not in ctx_texts]
    if bad:
        errs.append("ids:" + ",".join(map(str, bad)))
    if not errs:
        cited = " ".join(ctx_texts[i] for i in ids)
        for f in ("conclusion", "conditions"):                  # 结论与适用条件中的实体都要有出处
            if isinstance(obj.get(f), str):
                bare = DERIVED_RE.sub("", obj[f])                   # 算式标记中的基值与系数由 classify_value 核对
                missing = {e for e in entities(bare) - entities(cited)
                           if classify_value(e, obj[f], cited) != "派生值"}   # 带算式标记且核对通过的派生值放行
                if missing:
                    errs.append("unsupported:" + ",".join(sorted(missing)))
    return obj, errs


def retry_prompt(errors: list[str], ctx: str, question: str) -> str:
    # English translation of the retry message built below (the Chinese strings are the ones that run):
    # "The previous output failed validation with these errors: " + "; ".join(errors) +
    # ". Output one JSON object again, with the following fields: "
    # "conclusion (the conclusion, a string), evidence_ids (an array of the evidence IDs relied on, e.g. ["E1"]), "
    # "conditions (applicable conditions, a string, empty if none), "
    # "uncovered (the part the evidence does not cover, a string, empty if none). "
    # "Answer only from the evidence below, and output only JSON with no other text.\n\nEvidence:\n" + ctx + "\n\nQuestion: {question}"
    return ("上一次输出未通过校验，错误为：" + "；".join(errors) +
            "。请重新输出一个 JSON 对象，字段如下："
            "conclusion（结论，字符串）、evidence_ids（所依据的证据编号数组，如 [\"E1\"]）、"
            "conditions（适用条件，字符串，无则空字符串）、"
            "uncovered（证据未覆盖的部分，字符串，无则空字符串）。"
            "只能依据下列证据回答，只输出 JSON，不要输出其他文字。\n\n证据：\n"
            + ctx + f"\n\n问题：{question}")

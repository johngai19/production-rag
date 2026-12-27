"""模型裁判（LLM-as-a-judge）与规则判分。

裁判分两项：忠实度（答案中的断言是否都被证据支持）与正确性（答案是否回答了问题、
与标准答案一致）。裁判提示中的 JSON 示例用双花括号转义，str.format 才不会把它当成
占位符。裁判输出解析失败时记为 None，不当作「不通过」计数。
"""

from __future__ import annotations

import json
import re
from typing import Callable

# English translation of the prompt (the Chinese string below is the one that runs):
# You are an evaluator. Judge two qualities of the answer from the evidence and the standard answer, and output only JSON:
# {"faithful": true or false, "correct": true or false}.
# faithful: every value and conclusion in the answer can be found to have a basis in the evidence.
# correct: the answer responds to the question and agrees with the standard answer in its values and main points.
# Evidence:
# Question: {question}
# Standard answer: {reference}
# Answer to be judged: {answer}
JUDGE_PROMPT = """你是评估员。根据证据与标准答案，判断待评答案的两项质量，只输出 JSON：
{{"faithful": true 或 false, "correct": true 或 false}}。
faithful：待评答案中的每一个数值与结论，都能在证据中找到依据。
correct：待评答案回答了问题，并且与标准答案在数值和要点上一致。

证据：
{evidence}

问题：{question}
标准答案：{reference}
待评答案：{answer}"""

_WS = re.compile(r"\s+")


def parse_verdict(text: str) -> dict | None:
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    raw = m.group(0).replace("True", "true").replace("False", "false")
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(d.get("faithful"), bool) or not isinstance(d.get("correct"), bool):
        return None
    return {"faithful": d["faithful"], "correct": d["correct"]}


def judge_answer(llm: Callable[[str], str], evidence: str, question: str, reference: str, answer: str) -> dict | None:
    return parse_verdict(llm(JUDGE_PROMPT.format(evidence=evidence, question=question, reference=reference,
                                                 answer=answer)))


def rule_correct(answer: str, reference: str) -> bool:
    """规则判分：去空白后答案包含标准答案字符串。对数值类答案可靠，对步骤类答案偏严。"""
    return _WS.sub("", reference) in _WS.sub("", answer)

"""生成类查询处理：改写、多查询扩展、HyDE、问题分解。

所有生成结果都另开一路，原问题的检索结果始终保留；生成结果在使用前过两道检查：
从模型的回答中取出真正的查询文本（小模型常在前后附加解释），以及标识符校验
（原问题中的型号、故障码、版本号必须原样出现在生成结果里）。
"""

from __future__ import annotations

import re
from typing import Callable

from .extract import FAULT_CODE_RE, PRODUCT_RE, VERSION_RE

# English translation of the prompt (the Chinese string below is the one that runs):
# Rewrite the colloquial question below as one formal, self-contained question for searching an equipment knowledge base.
# Keep the model number, fault code, and version number, and replace colloquial wording with the standard wording of the manuals
# (for example, rewrite "how often do you change it" as "what is the replacement interval," and "how tight" as "what should the tightening torque be").
# Output only the rewritten question. Do not explain, and do not answer the question.
# Question: {q}
REWRITE_PROMPT = """把下面这句口语化的问题改写成一句书面、自包含的设备知识库检索问题：
保留型号、故障码与版本号，把口语说法换成手册里的标准说法
（例如「多久换一次」改写为「更换周期是多少」、「要拧多紧」改写为「紧固扭矩应为多少」）。
只输出改写后的问题，不要解释，不要回答问题。
问题：{q}"""

# English translation of the prompt (the Chinese string below is the one that runs):
# Generate 3 search queries for the question below, rewording it from three angles: synonyms, broader or narrower concepts,
# and the side of the part or the item. Keep the model number and fault code. One query per line. Output only the queries, without numbering, and do not answer the question.
# Question: {q}
EXPAND_PROMPT = """为下面这个问题生成 3 条检索查询，分别从同义说法、上下位概念、部件与事项的
侧面改写，保留型号与故障码。每行一条，只输出查询本身，不要编号，不要回答问题。
问题：{q}"""

# English translation of the prompt (the Chinese string below is the one that runs):
# Writing as the author of an equipment maintenance manual, write about 80 characters of manual text for the question below.
# State the practice and the values directly. Do not say that this is hypothetical, and do not ask questions.
# Question: {q}
HYDE_PROMPT = """以设备维护手册编写者的口吻，为下面的问题写一段约 80 字的手册正文，
直接陈述做法与数值，不要说明这是假设，不要提问。
问题：{q}"""

# English translation of the prompt (the Chinese string below is the one that runs):
# Split the question below into several self-contained subquestions. Split only parallel objects and items.
# Each subquestion must carry its model and item and be searchable by itself. Do not split a question with a conditional clause; return it unchanged.
# One subquestion per line. Output only the subquestions.
# Question: {q}
DECOMPOSE_PROMPT = """把下面这个问题拆成若干个自包含的子问题：只拆并列的对象与事项，
每个子问题带上型号与事项、能独立检索；带条件从句的问题不要拆，原样返回。
每行一个子问题，只输出子问题本身。
问题：{q}"""

_MARKUP = re.compile(r"[*`“”\"「」]|^\s*[-•\d.、)）]+\s*")


def identifiers(text: str) -> set[str]:
    return set(PRODUCT_RE.findall(text)) | set(FAULT_CODE_RE.findall(text)) | set(VERSION_RE.findall(text))


def keeps_identifiers(original: str, generated: str) -> bool:
    """All identifiers of the original question must appear unchanged in the generated result."""
    return identifiers(original) <= identifiers(generated)


def _clean(line: str) -> str:
    return _MARKUP.sub("", line).strip(" ：:")


def _question_lines(text: str) -> list[str]:
    lines = [_clean(l) for l in text.splitlines() if l.strip()]
    qs = [l for l in lines if l.endswith(("？", "?")) and len(l) < 120]
    return qs or [l for l in lines if 4 < len(l) < 120]


def rewrite(q: str, llm: Callable[[str], str]) -> str | None:
    """返回改写后的问题；取不出问题或标识符校验不过时返回 None（调用方只用原问题）。"""
    cands = _question_lines(llm(REWRITE_PROMPT.format(q=q)))
    out = cands[-1] if cands else None
    return out if out and keeps_identifiers(q, out) else None


def expand(q: str, llm: Callable[[str], str], n: int = 3) -> list[str]:
    """返回通过标识符校验、且与原问题不重复的扩展查询，至多 n 条。"""
    seen, out = {q}, []
    for line in _question_lines(llm(EXPAND_PROMPT.format(q=q))):
        if line not in seen and keeps_identifiers(q, line):
            seen.add(line)
            out.append(line)
    return out[:n]


def hyde(q: str, llm: Callable[[str], str], max_chars: int = 150) -> str:
    """返回假设文档，截断到 max_chars 个字符。"""
    return llm(HYDE_PROMPT.format(q=q)).strip()[:max_chars]


def decompose(q: str, llm: Callable[[str], str]) -> list[str]:
    """拆分子问题，输出经三道校验，任何一道不过都退回原问题。

    1. 原问题有多个并列型号时，同时包含全部型号的子问题是对原问题的复述，丢弃；
    2. 每个子问题都必须带型号，子问题的型号集合必须与原问题一致；
    3. 去重之后至少两条子问题。
    """
    subs = _question_lines(llm(DECOMPOSE_PROMPT.format(q=q)))
    models = set(PRODUCT_RE.findall(q))
    if len(models) > 1:
        subs = [s for s in subs if not models <= set(PRODUCT_RE.findall(s))]
    subs = list(dict.fromkeys(subs))
    if len(subs) < 2:
        return [q]
    got = set().union(*(set(PRODUCT_RE.findall(s)) for s in subs))
    if models and got != models or any(not PRODUCT_RE.search(s) for s in subs if models):
        return [q]
    return subs


def merge_interleave(rankings: list[list[str]], top_k: int) -> list[str]:
    """Interleaved merging: take the results of the subquestions in turn by rank, so that every subquestion is represented in the window."""
    merged, seen = [], set()
    depth = max((len(r) for r in rankings), default=0)
    for rank in range(depth):
        for r in rankings:
            if rank < len(r) and r[rank] not in seen:
                seen.add(r[rank])
                merged.append(r[rank])
                if len(merged) == top_k:
                    return merged
    return merged

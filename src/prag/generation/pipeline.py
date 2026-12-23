"""约束流水线：程序拒答 → 冲突检测与编号 → 生成 → 结构校验（重试一次）→ 放行或降级。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from ..corpus.loader import Document
from .citations import number_evidence
from .conflicts import FactBlock, detect_conflicts, resolve
from .refusal import RetrievalSignal, refusal_record, should_refuse
from .structured import retry_prompt, validate_structured

STRUCT_PROMPT = """根据下列证据回答问题，只输出一个 JSON 对象，字段如下：conclusion（结论，字符串）、evidence_ids（所依据的证据编号数组，如 ["E1"]）、conditions（适用条件，字符串，无则空字符串）、uncovered（证据未覆盖的部分，字符串，无则空字符串）。不要输出其他文字。

证据：
{ctx}

问题：{q}"""


@dataclass
class ConstrainedAnswer:
    status: str                       # answered / degraded / refused
    answer: dict | str
    errors: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    retried: bool = False


def fact_blocks(docs: list[Document], ids: list[str]) -> list[FactBlock]:
    """从贯穿语料的文档中取出事实键与数值：手册取「型号|事项」与周期，通告取「型号|部位」与扭矩。"""
    out = []
    for eid, d in zip(ids, docs):
        if d.doc_type == "manual":
            m = re.search(r"每 (\d+) (小时|个月)", d.text)
            key = f"{d.model}|{d.title.split()[-1]}"
        elif d.doc_type == "notice":
            m = re.search(r"调整为 (\d+) (N·m)", d.text)
            key = f"{d.model}|{d.title.split()[2].replace('紧固扭矩的服务通告', '')}"
        else:
            continue
        if m:
            out.append(FactBlock(eid, key, f"{m.group(1)} {m.group(2)}", d.doc_type, d.version, d.effective))
    return out


def _gap_key(question: str) -> str:
    """拒答记录中的缺口键：型号加文档类型，用来统计「哪一类资料缺得最多」。"""
    from ..query.extract import extract_by_rule
    f = extract_by_rule(question)
    return f"{f['product'] or '未识别型号'}|{f['type'] or '未识别类型'}"


def answer_with_constraints(question: str, docs: list[Document], signal: RetrievalSignal, threshold: float,
                            llm: Callable[[str], str], reference_date: str) -> ConstrainedAnswer:
    refuse, trigger = should_refuse(signal, threshold)
    if refuse:                                                  # 程序拒答，先于生成
        return ConstrainedAnswer("refused", refusal_record(question, [_gap_key(question)], [], signal, trigger))
    ids = [f"E{i}" for i in range(1, len(docs) + 1)]
    conflicts = [{"key": c["key"], **resolve(c, reference_date)} for c in detect_conflicts(fact_blocks(docs, ids))]
    # 冲突在生成之前由程序处置：被替代与尚未生效的证据不送入模型；同级冲突两份都送入并标注
    drop = set()
    for c in conflicts:
        drop |= {b.eid for b in c.get("superseded", []) + c.get("pending", [])}
    kept = [(i, d) for i, d in zip(ids, docs) if i not in drop]
    if not kept:
        return ConstrainedAnswer("refused", refusal_record(question, [_gap_key(question)], [], signal,
                                                           "no_effective_evidence"), conflicts=conflicts)
    docs = [d for _, d in kept]
    ids = [f"E{i}" for i in range(1, len(docs) + 1)]
    blocks = [{"title": f"{d.doc_id} {d.title}（{d.version}，生效 {d.effective}）", "text": d.body} for d in docs]
    if any(c["mode"] == "present_both" for c in conflicts):
        blocks[0]["title"] = "【证据之间数值不一致，结论中并列给出各证据的数值与编号】 " + blocks[0]["title"]
    ctx = number_evidence(blocks)
    texts = {i: b["title"] + "\n" + b["text"] for i, b in zip(ids, blocks)}
    out = llm(STRUCT_PROMPT.format(ctx=ctx, q=question))
    obj, errs = validate_structured(out, texts)
    retried = False
    if errs:
        retried = True
        out = llm(retry_prompt(errs, ctx, question))
        obj, errs = validate_structured(out, texts)
    if errs:                                                    # 降级：自由文本返回并计数
        return ConstrainedAnswer("degraded", out, errs, conflicts, retried)
    return ConstrainedAnswer("answered", obj, [], conflicts, retried)

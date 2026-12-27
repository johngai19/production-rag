"""证据编号与引用校验。

组装时给每个证据块编一个短标记 [E1]、[E2]，编号指向本次实际送入模型的块，一次请求内
固定不变。答案中的引用按三步校验：编号是否存在；按句拆分答案；每一句中的事实实体
（数值加单位、型号、故障码）是否都能在它所引的块中找到。
"""

from __future__ import annotations

import re

NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:小时|个月|分钟|N·m|MPa|MΩ|Ω|mm|%|mg/m³)?")  # Chinese unit words: hours, months, minutes; then N·m, MPa, MΩ, Ω, mm, %, mg/m³
CODE_RE = re.compile(r"HY-[A-Z]\d+|E[KBD]\d{2}")
CITE_RE = re.compile(r"\[E(\d+)\]")
_LIST_NO = re.compile(r"^\s*\d+[.、)）]\s*(?!\d)")        # 「0.5 mg/m³」这样的句首小数不是列表序号


def number_evidence(blocks: list[dict]) -> str:
    """Each item of blocks has a title and text; the ID goes at the start of the block, on the same line as the title."""
    return "\n\n".join(f"[E{i}] {b['title']}\n{b['text'].strip()}" for i, b in enumerate(blocks, 1))


def entities(text: str) -> set[str]:
    """Factual entities: numbers (with their unit if any), models, fault codes. Citation marks are removed first so that the 1 in [E1] is not taken for a number."""
    text = CITE_RE.sub("", text)
    text = re.sub(r"(?<![\d.])V\d+\.\d+", "", text)       # version numbers do not count as values
    text = re.sub(r"\d{4}-\d{2}-\d{2}", "", text)        # dates are handled separately
    ents = {re.sub(r"\s+", "", m.group()) for m in NUM_RE.finditer(text)}
    ents |= set(CODE_RE.findall(text))
    return {e for e in ents if e}


def sentences(text: str) -> list[str]:
    """按句末标点与换行切句。句号之后紧跟的引用标记（「……40 N·m。 [E1]」）属于前一句。"""
    text = re.sub(r"([。！？])(\s*(?:\[E\d+\]\s*)+)", lambda m: m.group(2).strip() + m.group(1), text)
    out = []
    for s in re.split(r"[。！？\n]", text):
        s = _LIST_NO.sub("", s)                           # 列表序号是排版，不是事实
        if s.strip():
            out.append(s.strip())
    return out


def check_answer(answer: str, ctx_texts: list[str]) -> dict:
    """ctx_texts holds the texts of the evidence blocks in ID order. Returns the validation result sentence by sentence."""
    valid = set(range(1, len(ctx_texts) + 1))
    cites = [int(x) for x in CITE_RE.findall(answer)]
    result = {"has_citation": bool(cites), "ids_valid": all(c in valid for c in cites), "sentences": []}
    for s in sentences(answer):
        sc = [int(x) for x in CITE_RE.findall(s)]
        ents = entities(s)
        if not ents:
            continue                                    # 没有事实实体的过渡句不在校验范围
        if not sc or not all(c in valid for c in sc):
            result["sentences"].append({"sent": s, "status": "uncited", "missing": sorted(ents)})
            continue
        cited = " ".join(ctx_texts[c - 1] for c in sc)
        from .derived import DERIVED_RE, classify_value     # 局部导入，避免循环依赖
        bare = entities(DERIVED_RE.sub("", s))              # 算式标记中的基值与系数由 classify_value 核对
        missing = {e for e in bare - entities(cited) if classify_value(e, s, cited) != "派生值"}
        result["sentences"].append({"sent": s, "status": "supported" if not missing else "unsupported",
                                    "missing": sorted(missing)})
    return result


def unsupported_ratio(check: dict) -> float:
    ss = check["sentences"]
    return sum(s["status"] != "supported" for s in ss) / len(ss) if ss else 0.0


def locate(sentence: str, block_text: str) -> str | None:
    """Locate the source sentence of a claim within the cited block: the sentence that covers all its entities, or, among several, the most complete and shortest."""
    ents = entities(sentence)
    if not ents:
        return None
    best, best_key = None, None
    for cand in sentences(block_text):
        cov = len(ents & entities(cand)) / len(ents)
        key = (cov, -len(cand))
        if best_key is None or key > best_key:
            best, best_key = cand, key
    return best if best_key and best_key[0] == 1.0 else None

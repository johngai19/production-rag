"""证据压缩。

抽取式压缩：把证据拆成句子，按与问题的相关性逐句打分，保留高分句直到达到长度预算，
再按原文顺序拼回。只删不改，风险在删错；数值、单位、否定词与条件词所在的句子由
强制保留表兜底。生成式压缩的产物在使用前做两层检测：长度层（空或过短）与实体层
（源证据中的数值与标识符是否丢失），任一层失败即回退到抽取式结果。
"""

from __future__ import annotations

import re

from ..generation.citations import entities
from ..retrieval.tokenize import tokenize

KEEP_TERMS = ("不得", "禁止", "严禁", "不应", "若", "当", "仅", "须", "必须", "以上", "以下", "低于", "高于")
_SENT = re.compile(r"[^。！？\n]+[。！？]?")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.findall(text) if s.strip()]


def _content(tokens) -> set[str]:
    """实词：长度大于 1 的词与数字。单字虚词（的、为、在）不参与相关性打分。"""
    return {t for t in tokens if len(t) > 1 or t.isdigit()}


def extractive_compress(texts: list[str], query: str, budget_ratio: float = 0.4, keep_bonus: float = 0.3) -> str:
    """keep_bonus: bonus for sentences that contain a condition word or a negation and share content words with the question. If it is too large, frequent sentences with "must" or "if" push out the answer sentence."""
    q = _content(tokenize(query))
    sents = [(i, j, s) for i, t in enumerate(texts) for j, s in enumerate(_sentences(t))]
    total = sum(len(s) for _, _, s in sents)
    scored = []
    for i, j, s in sents:
        toks = _content(tokenize(s))
        score = len(q & toks) / (len(toks) ** 0.5 + 1)
        if any(k in s for k in KEEP_TERMS) and q & toks:
            score += keep_bonus               # keep conditional and negative sentences related to the question first
        scored.append((score, i, j, s))
    keep, used = set(), 0
    for score, i, j, s in sorted(scored, key=lambda x: (-x[0], x[1], x[2])):
        if used + len(s) > budget_ratio * total and keep:
            continue
        keep.add((i, j))
        used += len(s)
    return "\n".join(s for i, j, s in sents if (i, j) in keep)


def compression_failed(source: list[str], product: str, reference: str | None = None,
                       min_ratio: float = 0.05) -> list[str]:
    """Return a list of reasons for failure; an empty list means it passed.

    Length layer: the product is empty or shorter than min_ratio of the source evidence.
    Entity layer: the values and identifiers in reference (usually the extractive compression of the same evidence, representing "the sentences
    related to the question") must all be in the product; without a reference, all of the source evidence is used. It also checks whether the product
    contains values that are not in the source evidence (numbers misremembered in rewriting). Production has no gold answer, and neither check depends on one.
    """
    reasons = []
    total = sum(len(t) for t in source)
    if not product.strip() or len(product) < min_ratio * total:
        reasons.append("length")
    ref = entities(reference if reference is not None else " ".join(source))
    lost = ref - entities(product)
    if lost:
        reasons.append("entities_lost:" + ",".join(sorted(lost)[:5]))
    invented = entities(product) - entities(" ".join(source))
    if invented:
        reasons.append("entities_invented:" + ",".join(sorted(invented)[:5]))
    return reasons


# ---- 词元级压缩（教学实现） ----
# 删除单位是词元：按信息量打分（语料中越少见越重要，与问题重合的词元加分），从低分开始删，
# 直到剩下 budget_ratio 的长度。高频的功能词、否定词、条件词因为“常见”而最先被删，
# 这正是词元级压缩的保真风险；force_keep 打开时，数字、单位、否定词与条件词强制保留。
NEGATION_RE = re.compile(r"不|未|禁止|严禁|无")
CONDITION_RE = re.compile(r"^(若|当|仅|须|必须|如)$")
_UNIT_RE = re.compile(r"^(小时|个月|分钟|N·m|MPa|MΩ|Ω|mm|%|mg/m³|·|N|m)$")
_NUM_TOKEN = re.compile(r"^\d+(?:\.\d+)?$")


def _is_protected(tok: str) -> bool:
    return bool(_NUM_TOKEN.match(tok) or _UNIT_RE.match(tok) or NEGATION_RE.search(tok)
                or CONDITION_RE.match(tok))


def token_compress(text: str, query: str, freq: dict[str, int], budget_ratio: float = 0.4,
                   force_keep: bool = False) -> str:
    import math

    import jieba

    toks = [t for t in jieba.lcut(text)]
    q = set(jieba.lcut(query))
    total = sum(len(t) for t in toks if t.strip())
    scored = []
    for i, t in enumerate(toks):
        if not t.strip():
            continue
        s = -math.log(freq.get(t, 0) + 1)          # 越常见分越低
        if t in q:
            s += 5.0
        if force_keep and _is_protected(t):
            s += 100.0
        scored.append((s, i))
    keep, used = set(), 0
    for s, i in sorted(scored, key=lambda x: (-x[0], x[1])):
        if used + len(toks[i]) > budget_ratio * total:
            continue
        keep.add(i)
        used += len(toks[i])
    return "".join(t for i, t in enumerate(toks) if i in keep or t == "\n")

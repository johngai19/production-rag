"""实体校验之外的三项检查：事项与部位是否属于所引证据、条件句是否遗漏、否定词是否与证据相反。"""

from __future__ import annotations

import re

ITEMS = ("润滑油更换", "油气分离滤芯更换", "空气滤芯清洁", "冷却液更换", "皮带张紧检查", "绝缘电阻复测",
         "法兰螺栓", "地脚螺栓", "端盖螺栓", "联轴器螺栓", "润滑油", "冷却液", "油气分离滤芯", "空气滤芯", "皮带", "轴承")
CONDITION = re.compile(r"[^。\n]*(?:高于|低于|超过|若|如果|除非|仅限|不适用)[^。\n]*")
NEG = re.compile(r"不得|禁止|严禁|无须|不必|不需要|不可|不应|不能")
MUST = re.compile(r"(?<!无)须|必须|应当|需要")


def foreign_items(answer: str, evidence: str) -> list[str]:
    """答案中出现、证据中没有的事项或部位名。"""
    return [x for x in ITEMS if x in answer and x not in evidence]


def missing_conditions(answer: str, evidence: str, topic: str) -> list[str]:
    """与答案主题同段的条件句中，关键词一个也没有出现在答案里的，视为遗漏。"""
    out = []
    for para in evidence.split("\n"):
        if topic not in para:
            continue
        for m in CONDITION.finditer(para):
            words = [w for w in ("粉尘", "磨合期", "温度", "低于下限", "72 小时") if w in m[0]]
            if words and not any(w in answer for w in words):
                out.append(m[0].strip())
    return out


def polarity_conflict(answer: str, evidence: str) -> list[str]:
    """答案句含否定而证据中与之最相近的一句含要求，或者相反。"""
    out = []
    ev = [s for s in re.split(r"[。；\n]", evidence) if s.strip()]
    grams = lambda t: {t[i:i + 2] for i in range(len(t) - 1)}
    for s in re.split(r"[。；\n]", answer):
        neg, must = bool(NEG.search(s)), bool(MUST.search(s))
        if not (neg or must) or not ev:
            continue
        best = max(ev, key=lambda e: len(grams(s) & grams(e)))
        if len(grams(s) & grams(best)) < 8:                     # 重合太少，找不到对应的证据句，不作判断
            continue
        if neg and not NEG.search(best) or must and not neg and NEG.search(best):
            out.append(s.strip())
    return out


def extra(answer: str, evidence: str, topic: str = "") -> dict[str, list[str]]:
    return {"事项不在证据中": foreign_items(answer, evidence), "遗漏条件": missing_conditions(answer, evidence, topic) if topic else [],
            "否定相反": polarity_conflict(answer, evidence)}

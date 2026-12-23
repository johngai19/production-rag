"""由事实表程序化派生评估集。

配比：事实直查 60 条（现行版本手册的维护周期 30 条、紧固扭矩 30 条）、
故障处置 30 条、版本敏感 30 条（指定 V2.1 版手册）。另从未入选的事实中
派生 40 条保留集（四组分别取 12、6、12、10 条，扭矩事实共 36 条，
日常集取走 30 条后只剩 6 条），日常调参不读取保留集。

金标规则：不带版本限定的问题以现行版本文档为金标；带版本限定的问题只认
指定版本的文档。抽样与打乱使用固定种子，同一事实表在任何机器上派生出
同一套问题。
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .facts import load_jsonl

DEFAULT_SEED = 20261209

TEMPLATES = {
    "fact_maint": "{product} 的{item}周期是多少？",
    "fact_torque": "{product} 的{part}紧固扭矩应为多少？",
    "fault": "{product} 报故障码 {code}（{fault}）应如何处理？",
    "version": "按 V2.1 版手册，{product} 的{item}周期是多少？",
}


@dataclass
class EvalItem:
    qid: str
    q: str
    type: str
    gold: list[str]
    answer: str
    fact_doc: str
    split: str = "dev"
    gold_chunks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _current_versions(facts: list[dict]) -> set[str]:
    """同一（型号, 事项）多版本并存时，取版本号最大者为现行版本。"""
    best: dict[tuple, tuple] = {}
    for f in facts:
        key = (f["kind"], f["product"], f.get("item") or f.get("part") or f.get("code"))
        ver = tuple(int(x) for x in f["version"].lstrip("V").split("."))
        if key not in best or ver > best[key][0]:
            best[key] = (ver, f["doc_id"])
    return {doc_id for _, doc_id in best.values()}


def _candidate_groups(facts: list[dict]) -> dict[str, list[dict]]:
    current = _current_versions(facts)
    return {
        "fact_maint": [f for f in facts if f["kind"] == "maint" and f["doc_id"] in current],
        "fact_torque": [f for f in facts if f["kind"] == "torque"],
        "fault": [f for f in facts if f["kind"] == "fault" and f["doc_id"] in current],
        "version": [f for f in facts if f["kind"] == "maint" and f["version"] == "V2.1"],
    }


def _make_item(group: str, fact: dict) -> EvalItem:
    q = TEMPLATES[group].format(**fact)
    if group == "fault":
        answer, qtype = fact["fix"], "fault"
    else:
        answer = f"{fact['value']} {fact['unit']}"
        qtype = "version" if group == "version" else "fact"
    section_chunk = f"{fact['doc_id']}#{fact['section']}"
    return EvalItem(qid="", q=q, type=qtype, gold=[fact["doc_id"]], answer=answer,
                    fact_doc=fact["doc_id"], gold_chunks=[section_chunk])


HOLDOUT_SIZES = {"fact_maint": 12, "fact_torque": 6, "fault": 12, "version": 10}


def build_evalset(facts: list[dict], seed: int = DEFAULT_SEED, per_group: int = 30,
                  holdout_sizes: dict[str, int] | None = None) -> tuple[list[EvalItem], list[EvalItem]]:
    """返回（日常评估集, 保留集）。候选事实不足时抛出 ValueError，而不是缩小抽样数。"""
    rng = random.Random(seed)
    dev: list[EvalItem] = []
    holdout: list[EvalItem] = []
    for group, cands in _candidate_groups(facts).items():
        need = per_group + (holdout_sizes or HOLDOUT_SIZES)[group]
        if len(cands) < need:
            raise ValueError(f"{group} 组候选事实 {len(cands)} 条，少于所需 {need} 条")
        picked = rng.sample(sorted(cands, key=lambda f: f["doc_id"]), need)
        dev += [_make_item(group, f) for f in picked[:per_group]]
        holdout += [_make_item(group, f) for f in picked[per_group:]]
    rng.shuffle(dev)
    rng.shuffle(holdout)
    for i, item in enumerate(dev, 1):
        item.qid = f"Q{i:03d}"
    for i, item in enumerate(holdout, 1):
        item.qid, item.split = f"H{i:03d}", "holdout"
    return dev, holdout


def load_evalset(path: str | Path) -> list[EvalItem]:
    """读取评估集文件；qid、q、gold 缺失的记录直接报错。"""
    items = []
    for row in load_jsonl(path):
        for key in ("qid", "q", "gold"):
            if key not in row:
                raise ValueError(f"评估集记录缺少必填字段 {key}：{row}")
        items.append(EvalItem(**{k: row.get(k, d) for k, d in
                                 [("qid", None), ("q", None), ("type", ""), ("gold", []),
                                  ("answer", ""), ("fact_doc", ""), ("split", "dev"),
                                  ("gold_chunks", [])]}))
    return items


def validate_evalset(items: list[EvalItem], docs: dict) -> dict:
    """评估集自检。docs 为 {doc_id: Document}。返回各项检查的问题清单与统计，不修改评估集。

    1. 金标存在：每个金标文档编号都在语料中；
    2. 答案在场：标准答案（去空白）出现在金标文档正文中；
    3. 版本一致：问题带「按 Vx.y 版」限定时，金标文档的版本与之相同；
    4. 金标唯一：同一事项（型号 + 事项）有多篇文档给出相同答案时，记为孪生，供难负例与解读使用；
    5. 重复：问题文本（去空白）完全相同的条目；
    6. 覆盖与配比：语料中被至少一条问题当作金标的文档比例，各类型条数。
    """
    import re
    from collections import Counter

    ws = re.compile(r"\s+")
    issues = {"missing_gold": [], "answer_absent": [], "version_mismatch": [], "duplicates": []}
    twins = 0
    seen: dict[str, str] = {}
    for it in items:
        for g in it.gold:
            if g not in docs:
                issues["missing_gold"].append((it.qid, g))
                continue
            if ws.sub("", it.answer) not in ws.sub("", docs[g].text):
                issues["answer_absent"].append((it.qid, g))
        m = re.search(r"按 (V\d+\.\d+) 版", it.q)
        if m and any(docs[g].version != m.group(1) for g in it.gold if g in docs):
            issues["version_mismatch"].append(it.qid)
        if it.gold and it.gold[0] in docs:
            g = docs[it.gold[0]]
            same = [d for d in docs.values() if d.doc_id != g.doc_id and d.model == g.model
                    and d.title.replace(d.version, "") == g.title.replace(g.version, "")
                    and ws.sub("", it.answer) in ws.sub("", d.text)]
            twins += bool(same)
        key = ws.sub("", it.q)
        if key in seen:
            issues["duplicates"].append((seen[key], it.qid))
        seen.setdefault(key, it.qid)
    covered = {g for it in items for g in it.gold}
    return {"issues": {k: v for k, v in issues.items()}, "with_twin": twins,
            "gold_coverage": round(len(covered & set(docs)) / len(docs), 3),
            "types": dict(Counter(it.type for it in items))}

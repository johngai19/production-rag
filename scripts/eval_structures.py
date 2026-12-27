"""进阶检索结构对照（bge-m3 稠密检索，120 条日常集）。

结构：
  section         按节切分（标题前缀），命中单元 = 证据单元 = 节；
  whole           整篇成块（本语料单篇约 330 字，固定 400 字切分与整篇相同）；
  parent_child    子块 = 句子（嵌入时前缀所属文档标题与节标题），父块 = 节，子块命中后返回父块；
  sentence_window 索引单元 = 句子，命中后返回同一节内前后各一句。

指标：文档级 R@1 与 MRR（命中单元映射回文档，按首次出现去重）；单元级 MRR（返回的证据单元
本身是否含答案原文，且属于金标文档）。另输出：相对 section 的文档级 MRR 配对 bootstrap、
section 单元级失败的金标名次分布、粒度长度统计、两跳走查名次、口语改写子集上的结果。

用法：python scripts/eval_structures.py --out runs/structures.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.chunking.splitters import split_sentences  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics.stats import paired_bootstrap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_WS = re.compile(r"\s+")


def n(s: str) -> str:
    return _WS.sub("", s)


def build_units(docs):
    """返回 {结构名: [单元]}，单元为 dict：doc_id、embed（嵌入文本）、evidence（返回给组装的证据文本）、key（证据单元身份）。"""
    units = defaultdict(list)
    for d in docs:
        for c in chunk_document(d, "whole"):
            units["whole"].append({"doc_id": d.doc_id, "embed": c.embed_text, "evidence": c.text, "key": c.chunk_id})
        secs = chunk_document(d, "section", title_prefix=True)
        for c in secs:
            units["section"].append({"doc_id": d.doc_id, "embed": c.embed_text, "evidence": c.text, "key": c.chunk_id})
            body = "\n".join(l for l in c.text.splitlines() if not l.startswith("#") and not l.startswith("文档编号"))
            sents = [body[a:b].strip() for a, b in split_sentences(body)]
            sents = [s for s in sents if s]
            title = d.title + "｜" + (c.section or "")
            for i, s in enumerate(sents):
                units["parent_child"].append({"doc_id": d.doc_id, "embed": title + "｜" + s, "evidence": c.text,
                                              "key": c.chunk_id, "child": s})
                window = "".join(sents[max(0, i - 1): i + 2])
                units["sentence_window"].append({"doc_id": d.doc_id, "embed": s, "evidence": window,
                                                 "key": f"{c.chunk_id}@{max(0, i - 1)}-{min(len(sents), i + 2)}",
                                                 "child": s, "section": c.chunk_id})
    return units


def rank_lists(scores, us):
    """Go through the units by descending score; documents and units of evidence are both deduplicated by first occurrence (max aggregation)."""
    order = np.argsort(-scores, kind="stable")
    docs, ev, seen_d, seen_e = [], [], set(), set()
    for i in order:
        u = us[i]
        if u["doc_id"] not in seen_d:
            seen_d.add(u["doc_id"])
            docs.append(u["doc_id"])
        if u["key"] not in seen_e:
            seen_e.add(u["key"])
            ev.append(u)
        if len(docs) >= 50 and len(ev) >= 50:
            break
    return docs, ev


def rr(rank):
    return 1.0 / rank if rank else 0.0


def first(pred, seq):
    for i, x in enumerate(seq, 1):
        if pred(x):
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/structures.json")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    qs = load_evalset(ROOT / "data/eval.jsonl")
    emb = BgeM3Embedder()
    units = build_units(docs)
    res: dict = {"counts": {k: len(v) for k, v in units.items()}}

    # 长度统计（非空白字数）
    sec_len = [len(n(u["evidence"])) for u in units["section"] if not u["evidence"].startswith("# ")]
    sen_len = [len(n(u["child"])) for u in units["sentence_window"]]
    win_len = [len(n(u["evidence"])) for u in units["sentence_window"]]

    def p95(x):
        return sorted(x)[int(0.95 * (len(x) - 1))]
    res["lengths"] = {"section_body": [round(statistics.mean(sec_len), 1), p95(sec_len), max(sec_len), len(sec_len)],
                      "sentence": [round(statistics.mean(sen_len), 1), p95(sen_len), max(sen_len)],
                      "window1": [round(statistics.mean(win_len), 1), p95(win_len), max(win_len)],
                      "child_parent_ratio": round(len(sen_len) / len(sec_len), 2)}
    print("lengths", res["lengths"], res["counts"], flush=True)

    qv = emb.dense([q.q for q in qs])
    per = {}
    for name in ("section", "whole", "parent_child", "sentence_window"):
        us = units[name]
        dv = emb.dense([u["embed"] for u in us])
        S = dv @ qv.T
        dranks, uranks, rows = [], [], []
        for j, q in enumerate(qs):
            dl, ev = rank_lists(S[:, j], us)
            dr = first(lambda d: d in q.gold, dl)
            ur = first(lambda u: u["doc_id"] in q.gold and n(q.answer) in n(u["evidence"]), ev)
            dranks.append(dr)
            uranks.append(ur)
        per[name] = {"doc": dranks, "unit": uranks}
        summ = {"doc_R@1": round(sum(r == 1 for r in dranks) / len(qs), 4),
                "doc_MRR": round(sum(rr(r) for r in dranks) / len(qs), 4),
                "unit_R@1": round(sum(r == 1 for r in uranks) / len(qs), 4),
                "unit_R@5": round(sum(bool(r) and r <= 5 for r in uranks) / len(qs), 4),
                "unit_MRR": round(sum(rr(r) for r in uranks) / len(qs), 4)}
        by_type = {}
        for t in ("fact", "fault", "version"):
            idx = [i for i, q in enumerate(qs) if q.type == t]
            by_type[t] = {"doc_MRR": round(sum(rr(dranks[i]) for i in idx) / len(idx), 4),
                          "unit_MRR": round(sum(rr(uranks[i]) for i in idx) / len(idx), 4),
                          "unit_R@5": round(sum(bool(uranks[i]) and uranks[i] <= 5 for i in idx) / len(idx), 4)}
        summ["by_type"] = by_type
        res.setdefault("summary", {})[name] = summ
        print(name, json.dumps(summ, ensure_ascii=False), flush=True)

    # 相对 section 的配对比较（文档级 MRR 与单元级 MRR）
    res["paired_vs_section"] = {}
    for name in ("whole", "parent_child", "sentence_window"):
        for level in ("doc", "unit"):
            a = [rr(r) for r in per[name][level]]
            b = [rr(r) for r in per["section"][level]]
            res["paired_vs_section"][f"{name}/{level}"] = paired_bootstrap(a, b)
    print("paired", json.dumps(res["paired_vs_section"], ensure_ascii=False), flush=True)

    # section 单元级失败的金标名次分布（单元级 R@5 未命中者）
    dist = {}
    for t in ("fact", "fault", "version"):
        c = Counter()
        for q, r in zip(qs, per["section"]["unit"]):
            if q.type != t or (r and r <= 5):
                continue
            c["6-10" if r and r <= 10 else "11-20" if r and r <= 20 else ">20"] += 1
        dist[t] = dict(c)
    worst = {t: [r for q, r in zip(qs, per["section"]["unit"]) if q.type == t and (not r or r > 5)] for t in ("fault",)}
    res["section_unit_failures"] = dist
    res["section_fault_failure_ranks"] = {"min": min((r for r in worst["fault"] if r), default=None),
                                          "max": max((r for r in worst["fault"] if r), default=None)}
    print("failures", dist, res["section_fault_failure_ranks"], flush=True)

    # 两跳走查（整篇成块）
    us = units["whole"]
    dv = emb.dense([u["embed"] for u in us])
    ids = [u["doc_id"] for u in us]

    def rank_of(query, target):
        v = emb.dense([query])[0]
        order = [ids[i] for i in np.argsort(-(dv @ v), kind="stable")]
        return order.index(target) + 1, order[:3]
    direct = "HY-K110 报故障码 EK03（振动值超限），处理时要复紧地脚螺栓，地脚螺栓的紧固扭矩应为多少？"
    hop1 = "HY-K110 报故障码 EK03（振动值超限）应如何处理？"
    walk = {"direct": {"PRO-011": rank_of(direct, "PRO-011"), "NOT-003": rank_of(direct, "NOT-003")},
            "hop1": {"PRO-011": rank_of(hop1, "PRO-011")}}
    step = re.search(r"## 处理步骤\s+(.+?)。", by_id["PRO-011"].text, re.S).group(1)
    entity = re.search(r"复紧(.+?)[，,]", step).group(1)
    hop2 = f"HY-K110 {entity}紧固扭矩"
    walk["entity"] = entity
    walk["hop2_query"] = hop2
    walk["hop2"] = {"NOT-003": rank_of(hop2, "NOT-003")}
    res["two_hop"] = walk
    print("two_hop", json.dumps(walk, ensure_ascii=False), flush=True)
    Path(ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

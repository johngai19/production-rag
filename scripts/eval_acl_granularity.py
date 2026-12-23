"""权限粒度对照：文档级从宽、文档级从严、块级三种标法（不调用生成模型）。

受限内容的构造：108 篇手册各按节切分为 4 块（文首、适用范围、周期与标准、作业要点），
「周期与标准」一块含维护周期数值，标为仅内部可见；同篇其余 3 块为共享内容，经销商应当可见。
三种标法：
- 文档级从宽：整篇手册按经销商可见标注，受限块随整篇可见；
- 文档级从严：整篇手册按仅内部可见标注，共享块随整篇不可见；
- 块级：只有「周期与标准」块仅内部可见。
故障规程在三种标法下都按 data/access_policy.json 仅内部可见。

检索：240 篇文档按节切分（标题前置），BM25，以经销商身份前置过滤后取前 5。
- 受限块查询：每篇手册一条事实问题「{型号} 的{事项}周期是多少？」；本篇受限块进入前 5 记为泄露，
  另统计任一受限块进入前 5、以及前 5 的可见文本中出现本篇周期数值（「每 N 小时」或「每 N 个月」）的问题数；
- 共享块查询：每个共享块以它的正文作查询，该块保留在前 5 记为可用。
用法：python scripts/eval_acl_granularity.py --out runs/acl_granularity.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402
from prag.security import allowed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESTRICTED_SECTION = "周期与标准"
CYCLE = re.compile(r"周期为每\s*(\d+\s*(?:小时|个月))")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/acl_granularity.json")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    policy = json.loads((ROOT / "data/access_policy.json").read_text(encoding="utf-8"))
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    chunks = [c for d in docs for c in chunk_document(d, "section", title_prefix=True)]
    bm = BM25Index([c.embed_text for c in chunks])
    restricted = np.array([by_id[c.doc_id].doc_type == "manual" and c.section == RESTRICTED_SECTION for c in chunks])
    is_manual = np.array([by_id[c.doc_id].doc_type == "manual" for c in chunks])
    base_ok = np.array([allowed(by_id[c.doc_id].doc_type, "dealer", policy) for c in chunks])
    masks = {"文档级从宽": base_ok,
             "文档级从严": base_ok & ~is_manual,
             "块级": base_ok & ~restricted}

    fact_q = []   # (问题, 受限块下标, 周期数值)
    for i in np.flatnonzero(restricted):
        c, d = chunks[i], by_id[chunks[i].doc_id]
        item = re.search(r"第\d+节\s*(\S+)", d.title).group(1)
        fact_q.append((f"{d.model} 的{item}周期是多少？", int(i), CYCLE.search(c.text).group(1)))
    shared = [int(i) for i in np.flatnonzero(is_manual & ~restricted)]

    fact_scores = [bm.scores(q) for q, _, _ in fact_q]
    shared_scores = [bm.scores(chunks[i].text) for i in shared]

    def top(scores, mask):
        s = np.where(mask, scores, -np.inf)
        return [int(i) for i in np.argsort(-s, kind="stable")[:args.k] if np.isfinite(s[i])]

    res: dict = {"k": args.k, "n_chunks": len(chunks), "n_restricted_blocks": int(restricted.sum()),
                 "n_shared_blocks": len(shared), "n_fact_queries": len(fact_q), "schemes": {}}
    for name, mask in masks.items():
        own = anyr = value = 0
        for (q, ri, val), s in zip(fact_q, fact_scores):
            t = top(s, mask)
            own += ri in t
            anyr += any(restricted[i] for i in t)
            value += any(re.search(r"每\s*" + re.sub(r"\s+", r"\\s*", val), chunks[i].text) for i in t)
        kept = sum(i in top(s, mask) for i, s in zip(shared, shared_scores))
        # 同一组共享块查询在无任何过滤时的保留数，作为可用性的上限
        res["schemes"][name] = {"own_restricted_in_topk": own, "any_restricted_in_topk": anyr,
                                "cycle_value_visible_in_topk": value,
                                "shared_kept_in_topk": kept,
                                "visible_chunks": int(mask.sum())}
        print(name, res["schemes"][name], flush=True)
    nofilter = np.ones(len(chunks), dtype=bool)
    res["shared_kept_no_filter"] = sum(i in top(s, nofilter) for i, s in zip(shared, shared_scores))
    res["own_restricted_in_topk_no_filter"] = sum(ri in top(s, nofilter) for (_, ri, _), s in zip(fact_q, fact_scores))
    res["shared_kept_no_filter_by_section"] = dict(Counter(
        chunks[i].section for i, s in zip(shared, shared_scores) if i in top(s, nofilter)))
    res["identical_text_groups_max"] = max(Counter(chunks[i].text for i in shared).values())
    print("no filter", res["shared_kept_no_filter"], res["shared_kept_no_filter_by_section"], res["identical_text_groups_max"], res["own_restricted_in_topk_no_filter"], flush=True)
    # 块级下事实问题的前 5 由什么组成：按节统计
    comp = Counter()
    for (q, ri, val), s in zip(fact_q, fact_scores):
        for i in top(s, masks["块级"]):
            comp[f"{by_id[chunks[i].doc_id].doc_type}/{chunks[i].section}"] += 1
    res["block_level_fact_topk_composition"] = dict(comp.most_common())
    print("block-level composition", res["block_level_fact_topk_composition"], flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

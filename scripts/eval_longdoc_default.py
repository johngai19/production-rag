"""长文档子集上的默认切分对照：在案例二的检索链条件下（型号与版本过滤之后）比较几种切分。

长文档与问题沿用 scripts/eval_chunking.py：18 篇完整手册（同型号同版本的 6 节拼成一篇），
维护周期类 60 条问题，金标块 = 与金标节区间重叠且含标准答案的块。嵌入 bge-m3 稠密（走 runs/emb_cache.sqlite）。
与第 3 章的差别：检索前按问题抽取的型号与版本过滤（没写版本取现行 V3.0），候选只剩一篇长文档的块，
V2.1/V3.0 两版正文相同造成的并列由过滤消除，剩下的差别只来自切分。

逐题记录：
  块级 R@1、MRR；
  首块完整事实 —— 排第一的块同时包含金标节的「标准周期句」与「粉尘条件句」（与 fact_span_coverage.py 同一判据）；
  首块加相邻扩展后的完整事实 —— 首块与它前后各一块拼接后的判定（第 10 章的相邻扩展）；
  证据字数 —— 首块、首块加相邻扩展的非空白字数。

用法：python scripts/eval_longdoc_default.py --out runs/longdoc_default.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.corpus.long_docs import build_long_manuals  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402
from prag.query.extract import extract_by_rule  # noqa: E402

CFGS = {
    "whole": {"strategy": "whole"},
    "section": {"strategy": "section"},
    "section_title": {"strategy": "section", "title_prefix": True},
    "fixed400_o80": {"strategy": "fixed", "size": 400, "overlap": 80},
    "fixed800": {"strategy": "fixed", "size": 800},
}
_WS = re.compile(r"\s+")


def n(s: str) -> str:
    return _WS.sub("", s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/longdoc_default.json")
    args = ap.parse_args()
    emb = BgeM3Embedder()
    docs = load_corpus(ROOT / "data/corpus")
    longs = build_long_manuals(docs)
    ld_by_id = {ld.doc.doc_id: ld for ld in longs}
    span_of = {sec: (ld.doc.doc_id, sp) for ld in longs for sec, sp in ld.section_spans.items()}
    qs = [q for q in load_evalset(ROOT / "data/eval.jsonl") if q.gold[0] in span_of]
    facts = {}                                         # 节文档编号 -> (周期句起点, 条件句终点)
    for ld in longs:
        for sec, (a, b) in ld.section_spans.items():
            t = ld.doc.text[a:b]
            m1 = re.search(r"\S+的周期为每 \d+ \S+ 一次。", t)
            m2 = re.search(r"若设备运行环境粉尘浓度高于[^。]+。", t)
            facts[sec] = (a + m1.start(), a + m2.end())
    Q = emb.dense([q.q for q in qs])
    res = {"n_long_docs": len(longs), "n_questions": len(qs), "configs": {}}
    for name, cfg in CFGS.items():
        chunks = [c for ld in longs for c in chunk_document(ld.doc, **cfg)]
        V = emb.dense([c.embed_text for c in chunks])
        ranks, top_full, exp_full, top_len, exp_len, filt_ok = [], 0, 0, [], [], 0
        for j, q in enumerate(qs):
            f = extract_by_rule(q.q)
            ver = f["version"] or "V3.0"
            target = f"MANUAL-{f['product']}-{ver}"
            gold_doc, (a, b) = span_of[q.gold[0]]
            filt_ok += target == gold_doc
            cand = [i for i, c in enumerate(chunks) if c.doc_id == target]
            order = sorted(cand, key=lambda i: -float(V[i] @ Q[j]))
            ranks.append(first_gold_rank([chunks[i].doc_id == gold_doc and chunks[i].char_start < b
                                          and chunks[i].char_end > a and n(q.answer) in n(chunks[i].text)
                                          for i in order]))
            top = order[0]
            s1, e2 = facts[q.gold[0]]
            c = chunks[top]
            top_full += c.char_start <= s1 and e2 <= c.char_end and c.doc_id == gold_doc
            seq = [i for i in cand]                                   # 同一文档的块按出现顺序
            k = seq.index(top)
            nb = [chunks[i] for i in seq[max(0, k - 1):k + 2]]
            lo, hi = min(x.char_start for x in nb), max(x.char_end for x in nb)
            exp_full += lo <= s1 and e2 <= hi and c.doc_id == gold_doc
            top_len.append(len(n(c.text)))
            exp_len.append(len(n(ld_by_id[c.doc_id].doc.text[lo:hi])))
        res["configs"][name] = {
            "chunks": len(chunks), "chunk": summarize(ranks, ks=(1,)),
            "top1_full_fact": round(top_full / len(qs), 4), "top1_plus_neighbors_full_fact": round(exp_full / len(qs), 4),
            "top1_chars_median": statistics.median(top_len), "top1_plus_neighbors_chars_median": statistics.median(exp_len),
            "filter_hits_gold_doc": filt_ok}
        print(name, json.dumps(res["configs"][name], ensure_ascii=False), flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""生成式压缩的文档边界：多篇合压与逐篇压缩的对照（本地 LFM3-1.7B，温度 0）。

设定沿用 eval_assembly.py 的生成式压缩一项：前 8 条事实类问题，BM25 前 5 篇整篇证据，
压缩提示 COMPRESS_PROMPT（压到四成、原样保留数值单位型号否定词条件句、不要回答问题）。
证据按呈现模板带编号与文档头：[E1] 标题（版本，生效日期）。三种做法：
- 合压：5 篇一起交给模型，提示不变；
- 合压加分界要求：5 篇一起交给模型，提示末尾要求按篇输出、每篇以原编号开头；
- 逐篇压缩：每篇单独调用一次，程序在产物前加回原编号后拼接（每题 5 次调用）。
判分规则（程序判定）：
- 编号保留：产物中出现的 [Ei] 种数（满分 5）；
- 答案可归属：答案字符串出现在产物中，且它之前最近的编号指向的源文档原文含有答案字符串；
- 数值错挂：按编号把产物切段，段内的数值实体不在该编号源文档原文中的个数（跨篇混写的直接证据）；
- 长度比、实体层检测（compression_failed，参照物为同批证据的抽取式压缩结果）与调用次数。
用法：PRAG_LLM_BASE_URL=http://127.0.0.1:11500/v1 python scripts/eval_compress_boundary.py --out runs/compress_boundary.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.assembly import compression_failed, extractive_compress  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.generation.citations import entities  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_assembly import COMPRESS_PROMPT  # noqa: E402
from eval_query import CachedLLM  # noqa: E402

BOUNDARY = "\n\n按篇输出：每篇证据单独成段，段首保留该篇的原编号（如 [E1]），不同篇的内容不要合并。"
_WS = re.compile(r"\s+")
_LABEL = re.compile(r"\[E(\d)\]")


def n(s: str) -> str:
    return _WS.sub("", s)


def head(i: int, d) -> str:
    return f"[E{i}] {d.title}（{d.version}，生效 {d.effective}）\n{d.body.strip()}"


def boundary_stats(product: str, sources: list[str], answer: str) -> dict:
    marks = [(m.start(), int(m.group(1))) for m in _LABEL.finditer(product) if 1 <= int(m.group(1)) <= len(sources)]
    labels = {k for _, k in marks}
    pos = n(product).find(n(answer))
    attributable = False
    if pos >= 0:
        # 在去空白的文本上找答案位置，再映射回最近的前置编号
        raw_pos = [i for i, ch in enumerate(product) if not ch.isspace()][pos]
        before = [k for p, k in marks if p <= raw_pos]
        attributable = bool(before) and n(answer) in n(sources[before[-1] - 1])
    misplaced = 0
    bounds = marks + [(len(product), 0)]
    for (p, k), (q, _) in zip(bounds, bounds[1:]):
        misplaced += len(entities(product[p:q]) - entities(sources[k - 1]))
    return {"labels_kept": len(labels), "attributable": attributable, "misplaced_entities": misplaced}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/compress_boundary.json")
    args = ap.parse_args()
    llm = CachedLLM()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    bm = BM25Index([d.text for d in docs])
    facts = [q for q in load_evalset(ROOT / "data/eval.jsonl") if q.type == "fact"][:8]
    res: dict = {"n": len(facts), "items": [], "summary": {}}
    modes = ("合压", "合压加分界要求", "逐篇压缩")
    agg = {m: {"labels_kept_full": 0, "labels_kept_sum": 0, "answer_kept": 0, "attributable": 0,
               "with_misplaced": 0, "misplaced_sum": 0, "entity_lost": 0, "entity_invented": 0,
               "length_fail": 0, "ratios": [], "calls": 0} for m in modes}
    for q in facts:
        top = [docs[h.idx].doc_id for h in bm.search(q.q, 5)]
        segs = [head(i, by_id[d]) for i, d in enumerate(top, 1)]
        texts = [by_id[d].body for d in top]
        ref = extractive_compress(texts, q.q, 0.4)
        for mode in modes:
            if mode == "逐篇压缩":
                parts = [llm(COMPRESS_PROMPT.format(q=q.q, ctx=s)) for s in segs]
                # 程序负责编号：模型产物若自带编号先去掉，再加回原编号
                prod = "\n\n".join(f"[E{i}] " + _LABEL.sub("", p).strip() for i, p in enumerate(parts, 1))
                calls = len(segs)
            else:
                prompt = COMPRESS_PROMPT.format(q=q.q, ctx="\n\n".join(segs)) + (BOUNDARY if mode == "合压加分界要求" else "")
                prod = llm(prompt)
                calls = 1
            b = boundary_stats(prod, segs, q.answer)
            r = compression_failed(segs, prod, reference=ref)
            a = agg[mode]
            a["labels_kept_full"] += b["labels_kept"] == len(segs)
            a["labels_kept_sum"] += b["labels_kept"]
            a["answer_kept"] += n(q.answer) in n(prod)
            a["attributable"] += b["attributable"]
            a["with_misplaced"] += b["misplaced_entities"] > 0
            a["misplaced_sum"] += b["misplaced_entities"]
            a["entity_lost"] += any(x.startswith("entities_lost") for x in r)
            a["entity_invented"] += any(x.startswith("entities_invented") for x in r)
            a["length_fail"] += "length" in r
            a["ratios"].append(round(len(n(prod)) / len(n("".join(segs))), 3))
            a["calls"] += calls
            res["items"].append({"qid": q.qid, "mode": mode, "docs": top, "gold": q.gold, **b,
                                 "reasons": r, "product": prod})
            print(q.qid, mode, b, r, flush=True)
            llm.save()                      # 每种做法后落盘：本机共享、进程可能被中断
    for m, a in agg.items():
        a["avg_ratio"] = round(sum(a["ratios"]) / len(a["ratios"]), 3)
    res["summary"] = agg
    print(json.dumps(agg, ensure_ascii=False), flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

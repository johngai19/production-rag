"""上下文组装中不需要生成模型的测量（全部确定性，几秒内跑完）。

1. 证据量逐档：全部 120 条问题按类型分开，BM25 前 k 篇（k = 1、3、5、10），记录平均近似词元数、
   金标文档入选（gold_doc_in）与答案字符串入选（gold_in）；
2. 去重：节级切分下 BM25 前 10 块，同文档第二块占槽位比例、正文完全相同的块比例，
   以及去掉标题行后块对词集合包含率超过 0.5 的比例；
3. 相邻扩展：节级前 5 块，金标节命中率在扩展同文档相邻节前后的变化；
4. 压缩保真：60 条事实类问题，前 5 篇证据压到四成长度，抽取式与词元级（带与不带强制保留表）
   的长度比、答案保留、金标文档实体保留率与否定词保留率；
5. 压缩失败检测器：在构造的失败产物（空串、删掉一个数值）上测两层检测各自能否检出。

用法：python scripts/assembly_offline.py --out runs/assembly_offline.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import jieba

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.assembly import (NEGATION_RE, approx_tokens, compression_failed, extractive_compress,  # noqa: E402
                           token_compress)
from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.generation.citations import NUM_RE, entities  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402
from prag.retrieval.tokenize import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_WS = re.compile(r"\s+")


def n(s: str) -> str:
    return _WS.sub("", s)


def body(text: str) -> str:
    """去掉标题行与文档头行，只留正文。"""
    return "\n".join(l for l in text.splitlines() if not l.startswith("#") and not l.startswith("文档编号"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/assembly_offline.json")
    args = ap.parse_args()
    jieba.setLogLevel(60)
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    qs = load_evalset(ROOT / "data/eval.jsonl")
    bm = BM25Index([d.text for d in docs])
    res: dict = {}

    # 1. 证据量逐档
    sweep = {}
    for t in ("fact", "fault", "version"):
        sub = [q for q in qs if q.type == t]
        rows = {}
        for k in (1, 3, 5, 10):
            gd = gi = tok = 0
            for q in sub:
                top = [docs[h.idx].doc_id for h in bm.search(q.q, k)]
                ctx = "\n\n".join(by_id[d].text for d in top)
                gd += any(d in q.gold for d in top)
                gi += n(q.answer) in n(ctx)
                tok += approx_tokens(ctx)
            rows[k] = {"n": len(sub), "avg_tokens": round(tok / len(sub)), "gold_doc_in": gd, "gold_in": gi}
        sweep[t] = rows
    res["k_sweep"] = sweep
    print("k_sweep", json.dumps(sweep, ensure_ascii=False))

    # 2. 去重
    sec = [c for d in docs for c in chunk_document(d, "section", title_prefix=True)]
    sbm = BM25Index([c.embed_text for c in sec])
    slots = same_doc = same_text = nonempty = 0
    src_split = Counter()
    pairs = high = 0
    distinct5 = 0
    for q in qs:
        top = [sec[h.idx] for h in sbm.search(q.q, 10)]
        slots += len(top)
        same_doc += len(top) - len({c.doc_id for c in top})
        bodies = [n(body(c.text)) for c in top if n(body(c.text))]       # 文首块去掉标题行后为空，不参与比较
        same_text += len(bodies) - len(set(bodies))
        nonempty += len(bodies)
        first_of: dict[str, str] = {}
        for c in top:                                                     # 逐字相同的块按来源拆分
            k = n(body(c.text))
            if not k:
                continue
            if k in first_of:
                a, b2 = by_id[first_of[k]], by_id[c.doc_id]
                src_split["同型号另一版本" if a.model == b2.model else "不同型号"] += 1
            else:
                first_of[k] = c.doc_id
        distinct5 += len({c.doc_id for c in top[:5]})
        sets = [set(tokenize(body(c.text))) for c in top]
        for a, b in combinations(sets, 2):
            if not a or not b:
                continue
            pairs += 1
            high += len(a & b) / min(len(a), len(b)) > 0.5
    res["dedup"] = {"queries": len(qs), "slots": slots, "same_doc_extra": same_doc, "nonempty_slots": nonempty, "identical_body_extra": same_text, "identical_by_source": dict(src_split),
                    "avg_distinct_docs_top5": round(distinct5 / len(qs), 2),
                    "pairs": pairs, "containment_gt_0.5": high, "containment_rate": round(high / pairs, 3)}
    print("dedup", res["dedup"])

    # 3. 相邻扩展：窗口 1、窗口 2 与整篇（父块）
    seq = {c.chunk_id: i for i, c in enumerate(sec)}
    exp_res = {"n": len(qs), "by_type": {}}
    for t in ("all", "fact", "fault", "version"):
        sub = qs if t == "all" else [q for q in qs if q.type == t]
        row = {"n": len(sub), "top5": 0, "window1": 0, "window2": 0, "parent": 0, "added_tokens_w1": 0, "added_tokens_w2": 0,
               "added_tokens_parent": 0, "base_tokens": 0}
        for q in sub:
            gold_sec = {c.chunk_id for c in sec if c.doc_id in q.gold and n(q.answer) in n(c.text)}
            top = [sec[h.idx] for h in sbm.search(q.q, 5)]
            ids = {c.chunk_id for c in top}
            row["top5"] += bool(ids & gold_sec)
            row["base_tokens"] += sum(approx_tokens(c.text) for c in top)
            for w, key in ((1, "window1"), (2, "window2")):
                exp = set(ids)
                for c in top:
                    i = seq[c.chunk_id]
                    for j in range(i - w, i + w + 1):
                        if 0 <= j < len(sec) and sec[j].doc_id == c.doc_id:
                            exp.add(sec[j].chunk_id)
                row[key] += bool(exp & gold_sec)
                row["added_tokens_w%d" % w] += sum(approx_tokens(sec[seq[x]].text) for x in exp - ids)
            par = {c.chunk_id for c in sec if c.doc_id in {x.doc_id for x in top}}
            row["parent"] += bool(par & gold_sec)
            row["added_tokens_parent"] += sum(approx_tokens(sec[seq[x]].text) for x in par - ids)
        for k in [k for k in row if "tokens" in k]:
            row[k] = round(row[k] / len(sub))
        exp_res["by_type"][t] = row
    res["expansion"] = exp_res
    print("expansion", json.dumps(exp_res, ensure_ascii=False))

    # 4. 压缩保真
    freq = Counter(t for d in docs for t in jieba.lcut(d.text))
    facts = [q for q in qs if q.type == "fact"]
    comp = {}
    examples = []
    for name in ("extractive", "extractive_bonus1", "token", "token+keep"):
        keep = 0
        ratios, ent_kept, ent_total, neg_src, neg_kept, cond_src, cond_kept = [], 0, 0, 0, 0, 0, 0
        for q in facts:
            top = [docs[h.idx].doc_id for h in bm.search(q.q, 5)]
            texts = [body(by_id[d].text) for d in top]
            if name.startswith("extractive"):
                bonus = 1.0 if name.endswith("bonus1") else 0.3
                parts = [extractive_compress([t], q.q, 0.4, keep_bonus=bonus) for t in texts]
            else:
                parts = [token_compress(t, q.q, freq, 0.4, force_keep=(name == "token+keep")) for t in texts]
            ratios.append(len(n("".join(parts))) / len(n("".join(texts))))
            keep += n(q.answer) in n("".join(parts))
            for d, src, out in zip(top, texts, parts):
                if d in q.gold:
                    e_src = entities(src)
                    ent_total += len(e_src)
                    ent_kept += len(e_src & entities(out))
                    neg_src += len(NEGATION_RE.findall(src))
                    neg_kept += len(NEGATION_RE.findall(out))
                    cond_src += "粉尘" in src
                    cond_kept += "粉尘" in out
                    if name == "token" and len(examples) < 3 and NEGATION_RE.search(src):
                        examples.append({"qid": q.qid, "src": src.strip()[-80:], "out": out.strip()[-60:]})
        comp[name] = {"n": len(facts), "length_ratio": round(sum(ratios) / len(ratios), 3), "answer_kept": keep,
                      "gold_entity_retention": round(ent_kept / ent_total, 3),
                      "negation_src": neg_src, "negation_kept": neg_kept,
                      "dust_condition_src": cond_src, "dust_condition_kept": cond_kept}
        print("compression", name, comp[name])
    res["compression"] = comp
    res["token_examples"] = examples

    # 5. 失败检测器：构造样本
    det = {"empty": {"length": 0, "entity": 0}, "drop_number": {"length": 0, "entity": 0}, "n": 0}
    for q in facts:
        top = [docs[h.idx].doc_id for h in bm.search(q.q, 5)]
        texts = [body(by_id[d].text) for d in top]
        good = extractive_compress(texts, q.q, 0.4)
        ents = sorted(entities(good) - {""}, key=len, reverse=True)
        if not ents:
            continue
        det["n"] += 1
        target = next((e for e in ents if not e[0].isalpha()), ents[0])     # 取一个带单位的数值
        num = re.match(r"[\d.]+", target).group()
        bad = re.sub(re.escape(num) + r"\s*" + re.escape(target[len(num):]), "", good)   # 删掉它的全部出现
        for kind, prod in (("empty", ""), ("drop_number", bad)):
            r = compression_failed(texts, prod, reference=good)
            det[kind]["length"] += any(x == "length" for x in r)
            det[kind]["entity"] += any(x.startswith("entities_lost") for x in r)
    res["detector"] = det
    print("detector", det)
    Path(ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""上下文组装对照（本地 LFM3-1.7B，温度 0；判分规则：答案包含标准答案字符串即为正确）。

1. 证据量扫描：12 条事实直查问题，BM25 前 k 篇（k = 1、3、5、10），记录金标文档入选、
   答案字符串入选（证据充分性）与答案正确率；
2. 位置：12 条问题、10 篇证据，金标放在开头、中间、末尾；
3. 去重测量：节级切分下 BM25 前 10 块，同文档重复与正文完全相同的块的比例；
4. 抽取式压缩：12 条问题、前 5 篇证据，保留四成长度，关键事实保留与下游正确率；
5. 生成式压缩：8 条问题，产物过长度层与实体层检测；
6. 呈现：8 条版本敏感问题，证据带与不带版本与生效日期，答案中是否写出版本。

用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/eval_assembly.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.assembly import Block, approx_tokens, compression_failed, extractive_compress, order_blocks  # noqa: E402
from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_query import CachedLLM  # noqa: E402

PROMPT = """根据下列证据回答问题，直接给出答案并标出依据的证据编号，如 [E1]。

证据：
{ctx}

问题：{q}"""
COMPRESS_PROMPT = """把下列证据压缩到原长度的四成左右，只保留与问题有关的内容。数值、单位、型号、否定词和条件句必须原样保留，不要回答问题。

问题：{q}

证据：
{ctx}"""
_WS = re.compile(r"\s+")


def n(s: str) -> str:
    return _WS.sub("", s)


def main() -> None:
    llm = CachedLLM()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    bm = BM25Index([d.text for d in docs])
    qs = load_evalset(ROOT / "data/eval.jsonl")
    facts = [q for q in qs if q.type == "fact"][:12]
    versions = [q for q in qs if q.type == "version"][:8]

    def ctx(doc_ids, with_meta=True):
        out = []
        for i, d in enumerate(doc_ids, 1):
            doc = by_id[d]
            meta = f"（{doc.version}，生效 {doc.effective}）" if with_meta else ""
            body = doc.body if with_meta else re.sub(r"^#.*\n|文档编号：.*\n", "", doc.body)
            out.append(f"[E{i}] {doc.title if with_meta else ''}{meta}\n{body.strip()}")
        return "\n\n".join(out)

    def correct(ans, q):
        return n(q.answer) in n(ans)

    res: dict = {"k_sweep": {}, "position": {}, "compression": {}, "presentation": {}}
    for k in (1, 3, 5, 10):
        stats = {"gold_doc_in": 0, "gold_in": 0, "correct": 0, "avg_tokens": 0}
        for q in facts:
            top = [docs[h.idx].doc_id for h in bm.search(q.q, k)]
            c = ctx(top)
            stats["gold_doc_in"] += any(d in q.gold for d in top)
            stats["gold_in"] += n(q.answer) in n(c)
            stats["avg_tokens"] += approx_tokens(c) / len(facts)
            stats["correct"] += correct(llm(PROMPT.format(ctx=c, q=q.q)), q)
        stats["avg_tokens"] = round(stats["avg_tokens"])
        res["k_sweep"][k] = stats
        print("k", k, stats, flush=True)
        llm.save()
    for place in ("开头", "中间", "末尾"):
        ok = 0
        for q in facts:
            top = [docs[h.idx].doc_id for h in bm.search(q.q, 12)]
            others = [d for d in top if d not in q.gold][:9]
            gold = q.gold[0]
            order = [gold] + others if place == "开头" else others[:5] + [gold] + others[5:] if place == "中间" else others + [gold]
            ok += correct(llm(PROMPT.format(ctx=ctx(order), q=q.q)), q)
        res["position"][place] = ok
        print("position", place, ok, flush=True)
        llm.save()
    # 去重测量（节级块）
    sec = [c for d in docs for c in chunk_document(d, "section", title_prefix=True)]
    sbm = BM25Index([c.embed_text for c in sec])
    same_doc = dup_text = slots = 0
    for q in qs:
        top = [sec[h.idx] for h in sbm.search(q.q, 10)]
        slots += len(top)
        same_doc += len(top) - len({c.doc_id for c in top})
        dup_text += len(top) - len({n(c.text) for c in top})
    res["dedup"] = {"slots": slots, "same_doc_extra": same_doc, "identical_text_extra": dup_text}
    print("dedup", res["dedup"], flush=True)
    # 压缩
    keep = qa = 0
    ratios = []
    for q in facts:
        top = [docs[h.idx].doc_id for h in bm.search(q.q, 5)]
        texts = [by_id[d].body for d in top]
        comp = extractive_compress(texts, q.q, 0.4)
        ratios.append(len(n(comp)) / len(n("".join(texts))))
        keep += n(q.answer) in n(comp)
        qa += correct(llm(PROMPT.format(ctx="[E1] 证据摘录\n" + comp, q=q.q)), q)
    res["compression"] = {"keep_fact": keep, "qa": qa, "n": len(facts), "length_ratio": round(sum(ratios) / len(ratios), 3)}
    print("compression", res["compression"], flush=True)
    llm.save()
    # 生成式压缩：8 条问题，产物过长度层与实体层检测（参照物是同一批证据的抽取式结果）
    gen = {"n": 0, "length_fail": 0, "entity_lost": 0, "entity_invented": 0, "answer_kept": 0, "ratios": []}
    for q in facts[:8]:
        top = [docs[h.idx].doc_id for h in bm.search(q.q, 5)]
        texts = [by_id[d].body for d in top]
        ref = extractive_compress(texts, q.q, 0.4)
        prod = llm(COMPRESS_PROMPT.format(q=q.q, ctx="\n\n".join(texts)))
        r = compression_failed(texts, prod, reference=ref)
        gen["n"] += 1
        gen["length_fail"] += "length" in r
        gen["entity_lost"] += any(x.startswith("entities_lost") for x in r)
        gen["entity_invented"] += any(x.startswith("entities_invented") for x in r)
        gen["answer_kept"] += n(q.answer) in n(prod)
        gen["ratios"].append(round(len(n(prod)) / len(n("".join(texts))), 3))
        gen.setdefault("reasons", []).append(r)
    res["generative_compression"] = gen
    print("generative_compression", gen, flush=True)
    llm.save()
    # 呈现
    for mode in (True, False):
        cites_version = ok = 0
        for q in versions:
            top = [docs[h.idx].doc_id for h in bm.search(q.q, 3)]
            ans = llm(PROMPT.format(ctx=ctx(top, mode), q=q.q))
            cites_version += "V2.1" in ans
            ok += correct(ans, q)
        res["presentation"]["带版本与日期" if mode else "只给正文"] = {"answer_mentions_version": cites_version, "correct": ok, "n": len(versions)}
    print("presentation", res["presentation"], flush=True)
    llm.save()
    (ROOT / "runs/assembly.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

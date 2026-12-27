"""生成式索引：为每篇文档生成摘要与 3 个假设问题，分别建索引，与原文索引对照。

1. 生成：本地 LFM3-1.7B，每篇一次调用，输出 JSON；生成结果缓存在 runs/llm_cache.json，
   汇总写入 runs/gen_index_source.json（doc_id → 摘要与问题）；
2. 程序校验：摘要中的每个数值（连单位）必须在原文中出现，问题必须带该文档的型号；
   不通过的记录下来并统计通过率，不进入索引（不自动重新生成，便于观察失败形态）；
3. 检索对照：原文（整篇）、摘要、假设问题三份索引，同一嵌入模型（bge-m3 稠密），
   命中映射回文档编号去重，在 120 条原始问法与同 120 条的口语问法上算文档级 R@1 与 MRR。

用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/gen_index.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.generation.citations import entities  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_query import CachedLLM, colloquial  # noqa: E402

# English translation of the prompt (the Chinese string below is the one that runs):
# Read the equipment document below and output JSON, without any other content:
# {"summary": "a summary of at most 80 characters that must keep the model, fault code, and key values", "questions": ["a question a user might ask 1", "question 2", "question 3"]}
# Write the questions in the voice of a user. Every question must carry the model, and the questions must cover different facts in the document.
# Document:
GEN_PROMPT = """阅读下面的设备文档，输出 JSON，不要输出其他内容：
{{"summary": "不超过 80 字的摘要，必须保留型号、故障码和关键数值", "questions": ["用户可能提出的问题1", "问题2", "问题3"]}}
问题用用户的口吻，每个问题都带上型号，覆盖文档中不同的事实。

文档：
{doc}"""


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d.get("summary"), str) or not isinstance(d.get("questions"), list):
        return None
    qs = [q for q in d["questions"] if isinstance(q, str) and q.strip()][:3]
    return {"summary": d["summary"].strip(), "questions": qs}


def main() -> None:
    docs = load_corpus(ROOT / "data/corpus")
    llm = CachedLLM()
    src, failures = {}, {"parse": [], "summary_numbers": [], "question_model": []}
    for i, d in enumerate(docs):
        g = parse(llm(GEN_PROMPT.format(doc=d.text)))
        if g is None:
            failures["parse"].append(d.doc_id)
            continue
        bad = entities(g["summary"]) - entities(d.text)
        if bad:
            failures["summary_numbers"].append({"doc_id": d.doc_id, "not_in_source": sorted(bad), "summary": g["summary"]})
        if any(d.model not in q for q in g["questions"]):
            failures["question_model"].append(d.doc_id)
        src[d.doc_id] = g
        if i % 20 == 19:
            llm.save()
            print("generated", i + 1, flush=True)
    llm.save()
    (ROOT / "runs/gen_index_source.json").write_text(json.dumps(src, ensure_ascii=False, indent=1), encoding="utf-8")
    stats = {"docs": len(docs), "parsed": len(src), "parse_failed": len(failures["parse"]),
             "summary_number_failed": len(failures["summary_numbers"]),
             "question_without_model": len(failures["question_model"]),
             "summary_len_mean": round(sum(len(v["summary"]) for v in src.values()) / max(1, len(src)), 1),
             "questions_mean": round(sum(len(v["questions"]) for v in src.values()) / max(1, len(src)), 2)}
    print("stats", json.dumps(stats, ensure_ascii=False), flush=True)

    emb = BgeM3Embedder()
    bad_summary = {x["doc_id"] for x in failures["summary_numbers"]}
    model_of = {d.doc_id: d.model for d in docs}
    units = {"原文": [(d.doc_id, d.text) for d in docs],
             # 校验不通过的不进索引：摘要中有原文没有的数值，整条摘要不收；不带型号的问题逐条不收
             "摘要": [(k, v["summary"]) for k, v in src.items() if v["summary"] and k not in bad_summary],
             "假设问题": [(k, q) for k, v in src.items() for q in v["questions"] if model_of[k] in q]}
    res_units = {k: len(v) for k, v in units.items()}
    qs = load_evalset(ROOT / "data/eval.jsonl")
    sets = {"原始": [q.q for q in qs], "口语": [colloquial(q.q) for q in qs]}
    res = {"stats": stats, "failures": failures, "units": res_units, "retrieval": {}}
    for uname, us in units.items():
        dv = emb.dense([t for _, t in us])
        ids = [i for i, _ in us]
        for sname, texts in sets.items():
            qv = emb.dense(texts)
            ranks = []
            for j, q in enumerate(qs):
                order, seen = [], set()
                for k in np.argsort(-(dv @ qv[j]), kind="stable"):
                    if ids[k] not in seen:
                        seen.add(ids[k])
                        order.append(ids[k])
                ranks.append(first_gold_rank([x in q.gold for x in order]))
            out = {"all": summarize(ranks)}
            for t in ("fact", "fault", "version"):
                out[t] = summarize([r for r, q in zip(ranks, qs) if q.type == t])
            res["retrieval"][f"{uname}/{sname}"] = out
            print(uname, sname, json.dumps(out["all"]), flush=True)
    res["samples"] = {k: src[k] for k in ("PRO-011", "MAN-097", "NOT-003") if k in src}
    (ROOT / "runs/gen_index.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

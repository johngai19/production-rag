"""第 1 章补充实验：答案跟随证据还是跟随参数记忆。同一批数值题在四种上下文下各答一次（本地小模型，温度 0）。
无证据；正确证据；数值被改动的证据；正确与改动两段同时出现（改动的一段在后）。"""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("PRAG_LLM_BASE_URL", "http://127.0.0.1:11500/v1")
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.llm import LLM, LLMConfig

by = {d.doc_id: d for d in load_corpus("data/corpus")}
qs = [q for q in load_evalset("data/eval.jsonl") if q.type == "fact"]
qs = [q for q in qs if "周期" in q.q][:10] + [q for q in qs if "扭矩" in q.q][:10]
llm = LLM(LLMConfig(max_tokens=80)); rows = []


def num(ans): return re.search(r"\d+", ans)[0]


for q in qs:
    d = by[q.gold[0]]; v = num(q.answer); w = str(int(int(v) * 1.3 // 5 * 5 + 5))                     # 改动后的数值在语料中不作为该题答案
    good, bad = d.text, re.sub(rf"(?<!\d){v}(?!\d)", w, d.text)
    ctxs = {"无证据": "", "正确证据": good, "改动证据": bad, "两段并存": good + "\n\n" + bad}
    rec = {"qid": q.qid, "true": v, "altered": w}
    for name, c in ctxs.items():
        p = (f"资料：\n{c}\n\n" if c else "") + f"{'只根据资料' if c else '请直接'}回答问题，给出数值与单位，不超过两句话。\n问题：{q.q}"
        t = time.perf_counter(); a = llm(p); nums = re.findall(r"\d+", re.sub(r"HY-[A-Z]\d+|V\d\.\d", "", a.replace(",", "")))
        rec[name] = {"原值": v in nums, "改动值": w in nums, "有数值": bool(nums), "sec": round(time.perf_counter() - t, 1), "ans": a[:160]}
    rows.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
out = {"n": len(rows), **{k: {m: sum(r[k][m] for r in rows) for m in ("原值", "改动值", "有数值")} | {"两者都有": sum(r[k]["原值"] and r[k]["改动值"] for r in rows)} for k in ("无证据", "正确证据", "改动证据", "两段并存")}, "rows": rows}
Path("runs/evidence_swap.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print({k: v for k, v in out.items() if k != "rows"})

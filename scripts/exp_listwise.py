"""第 8 章补充实验：生成式模型的列表式重排（本地小模型），同一候选集以两种初始次序各跑一次。
用法：PRAG_LLM_BASE_URL=... python scripts/exp_listwise.py --n 36 --out runs/listwise.json"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.llm import LLM, LLMConfig
from prag.rerank.listwise import listwise_rerank
from prag.retrieval import BM25Index
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=36); ap.add_argument("--out", default="runs/listwise.json"); ap.add_argument("--orders", default="正序,逆序"); a = ap.parse_args()
docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; ix = BM25Index([d.text for d in docs]); qs = load_evalset("data/eval.jsonl")
step = {"fact": a.n // 2, "fault": a.n // 4, "version": a.n - a.n // 2 - a.n // 4}
sub = [q for t, k in step.items() for q in [x for x in qs if x.type == t][::max(1, len([x for x in qs if x.type == t]) // k)][:k]]
llm = LLM(LLMConfig(max_tokens=60)); rows = []
for q in sub:
    c = [(ids[h.idx], docs[h.idx].text) for h in ix.search(q.q, 5)]
    rec = {"qid": q.qid, "type": q.type, "gold_first": next((i + 1 for i, (d, _) in enumerate(c) if d in q.gold), None)}
    for name, cand in [x for x in (("正序", c), ("逆序", c[::-1])) if x[0] in a.orders.split(",")]:
        t = time.perf_counter(); order, st = listwise_rerank(q.q, cand, llm, window=5, step=3)
        rec[name] = {"rank": next((i + 1 for i, d in enumerate(order) if d in q.gold), None), "invalid": st["invalid"], "sec": round(time.perf_counter() - t, 2),
                     "same_as_input": order == [d for d, _ in cand], "top": order[0]}
    rows.append(rec); print(json.dumps(rec, ensure_ascii=False), flush=True)
def agg(name, sel=rows):
    r = [x[name]["rank"] for x in sel]; return {"R@1": round(sum(v == 1 for v in r) / len(r), 3), "非法输出": sum(x[name]["invalid"] for x in sel), "与输入次序相同": sum(x[name]["same_as_input"] for x in sel), "耗时中位数": round(float(np.median([x[name]["sec"] for x in sel])), 2)}
out = {"n": len(rows), "first_R@1": round(sum(x["gold_first"] == 1 for x in rows) / len(rows), 3), **{o: agg(o) for o in a.orders.split(",")}, "rows": rows}
if "正序" in out and "逆序" in out:
    out["两次首位一致"] = sum(x["正序"]["top"] == x["逆序"]["top"] for x in rows)
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False))

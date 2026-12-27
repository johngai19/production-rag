"""第 10 章补充实验：预算内选取、近似去重阈值扫描、近似词元数的误差。用法：python scripts/exp_assembly_extras.py"""
import json, re, sys, os, urllib.request
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.assembly import Block
from prag.assembly.pipeline import approx_tokens
from prag.assembly.select import greedy, knapsack
from prag.chunking import chunk_document
from prag.corpus import load_corpus
from prag.corpus.long_docs import build_long_manuals
from prag.evalset import load_evalset
from prag.retrieval import BM25Index
docs = load_corpus("data/corpus"); by = {d.doc_id: d for d in docs}; qs = load_evalset("data/eval.jsonl"); out = {}
nz = lambda s: re.sub(r"\s", "", s)
# ---- 预算内选取：整篇手册、节级块与单篇通告混在一起的候选 ----
L = build_long_manuals(docs); span = {p: x.doc.doc_id for x in L for p in x.section_spans}
pool = [(x.doc.doc_id, x.doc.title, x.doc.text) for x in L] + [(d.doc_id, d.title, d.text) for d in docs]
ix = BM25Index([p[2] for p in pool]); sel = {}
for budget in (400, 800, 1200, 2000, 3000):
    r = {k: [0, 0, 0.0] for k in ("遇到放不下即停", "跳过放不下的继续", "背包（总分最大）")}
    for q in qs:
        hits = ix.search(q.q, 12); top = hits[0].score
        bl = [Block(pool[h.idx][0], pool[h.idx][0], 0, pool[h.idx][2], h.score / top) for h in hits]
        for k, s in (("遇到放不下即停", greedy(bl, budget, skip=False)), ("跳过放不下的继续", greedy(bl, budget)), ("背包（总分最大）", knapsack(bl, budget))):
            r[k][0] += any(nz(q.answer) in nz(b.text) and (b.doc_id in q.gold or b.doc_id == span.get(q.gold[0])) for b in s); r[k][1] += len(s); r[k][2] += sum(approx_tokens(b.text) for b in s) / budget
    sel[str(budget)] = {k: {"金标答案入选": round(a / len(qs), 3), "平均块数": round(b / len(qs), 1), "预算利用率": round(c / len(qs), 2)} for k, (a, b, c) in r.items()}
out["select"] = sel
# ---- 近似去重 ----
ch = [c for d in docs for c in chunk_document(d, "section", title_prefix=True, merge_head=True)]; cx = BM25Index([c.embed_text for c in ch])
sh = lambda t: {nz(t)[i:i + 3] for i in range(max(1, len(nz(t)) - 2))}; S = [sh(c.text) for c in ch]; dd = {}
for th in (1.01, 1.0, 0.95, 0.9, 0.8, 0.7, 0.5):
    rm = lost = gold_rm = other_ver = other_model = 0
    for q in qs:
        hits = [h.idx for h in cx.search(q.q, 20)]; keep = []
        for i in hits:
            j = next((j for j in keep if len(S[i] & S[j]) / len(S[i] | S[j]) >= th - 1e-9), None)
            if j is None: keep.append(i); continue
            rm += 1; a, b = by[ch[i].doc_id], by[ch[j].doc_id]
            if a.model != b.model: other_model += 1
            elif a.version != b.version: other_ver += 1
        g = [i for i in hits if ch[i].doc_id in q.gold and nz(q.answer) in nz(ch[i].text)]; gold_rm += bool(g) and not any(i in keep for i in g)
    dd["不去重" if th > 1 else f"{th:.2f}"] = {"平均删除块数": round(rm / len(qs), 2), "删掉其他型号的块": other_model, "删掉其他版本的块": other_ver, "金标块被删的问题数": gold_rm}
out["dedup"] = dd
# ---- 词元估算 ----
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
tk = Tokenizer.from_file(hf_hub_download("BAAI/bge-small-zh-v1.5", "tokenizer.json")); url = os.environ.get("OLLAMA", "http://127.0.0.1:11500") + "/api/generate"
def llm_tokens(t):
    r = urllib.request.Request(url, json.dumps({"model": "lfm3:1.7b", "prompt": t, "raw": True, "stream": False, "options": {"num_predict": 1}}).encode(), {"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=300).read()).get("prompt_eval_count")
samples = {"手册": [d.text for d in docs if d.doc_type == "manual"][::27][:4], "规程": [d.text for d in docs if d.doc_type == "procedure"][::24][:4], "通告": [d.text for d in docs if d.doc_type == "notice"][::9][:4],
           "参数表": [p.read_text() for p in sorted(Path("data/special").glob("TAB-*.md"))[:4]], "JSON 记录": [json.dumps(json.loads(l), ensure_ascii=False) for l in open("data/facts.jsonl").readlines()[::60][:4]]}
tt = {}
for k, xs in samples.items():
    a = [approx_tokens(x) for x in xs]; b = [len(tk.encode(x).ids) - 2 for x in xs]; c = [llm_tokens(x) for x in xs]
    tt[k] = {"近似": round(np.mean(a)), "bge 分词器": round(np.mean(b)), "LFM3 分词器": round(np.mean(c)), "LFM3/近似": round(sum(c) / sum(a), 2), "bge/近似": round(sum(b) / sum(a), 2)}
out["tokens"] = tt
Path("runs/assembly_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

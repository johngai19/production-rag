"""第 7、8、14、18 章补充：多轮继承；两路不一致作为重排触发条件；并发重复计算；小租户上的首位相似度。"""
import json
import random
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.query.extract import SessionConditions, extract_by_rule
from prag.retrieval import BM25Index
from prag.service.singleflight import SingleFlight

docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; by = {d.doc_id: d for d in docs}; qs = load_evalset("data/eval.jsonl"); ix = BM25Index([d.text for d in docs]); out = {}
m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu"); D = m.encode([d.text for d in docs], normalize_embeddings=True); E = lambda t: m.encode(["为这个句子生成表示以用于检索相关文章：" + x for x in t], normalize_embeddings=True); Q = E([q.q for q in qs])
# 7：每段会话 4 轮，后三轮省略型号；第 3 轮带版本，第 4 轮换型号
rng = random.Random(6); item = lambda d: re.search(r"(?:第\d节 )(.+)$", d.title)[1]; man = [d for d in docs if d.doc_type == "manual"]; models = sorted({d.model for d in man}); its = sorted({item(d) for d in man}); key = {(d.model, d.version, item(d)): d.doc_id for d in man}; S = []
for _ in range(40):
    a, b = rng.sample(models, 2); i, j, k = rng.sample(its, 3)
    S.append([(f"{a} 的{i}周期是多少？", key[a, "V3.0", i]), (f"那{j}呢？", key[a, "V3.0", j]), (f"按 V2.1 版手册，{k}是多久一次？", key[a, "V2.1", k]), (f"{b} 的{k}呢？", key[b, "V3.0", k])])
def run(mode):
    ok = Counter(); empty = 0
    for s in S:
        c = SessionConditions()
        for t, (q, g) in enumerate(s, 1):
            f = c.update(q) if mode != "不继承" else extract_by_rule(q); text = q
            if mode == "继承并补全问句" and f.get("product") and f["product"] not in q: text = f"{f['product']} {q}"
            L = [n for n, d in enumerate(docs) if (not f.get("product") or d.model == f["product"]) and (d.version == f["version"] if f.get("version") else d.superseded_by is None)]
            r = next((ids[h.idx] for h in ix.search(text, len(docs)) if h.idx in set(L)), None); ok[t] += r == g
    return {f"第 {t} 轮": round(ok[t] / len(S), 3) for t in (1, 2, 3, 4)}
out["ch07"] = {mode: run(mode) for mode in ("不继承", "继承条件用于过滤", "继承并补全问句")}
# 8：两路首位不一致时，错误的集中程度
de = [int(np.argmax(D @ v)) for v in Q]; bm = [ix.search(q.q, 1)[0].idx for q in qs]; ga = [np.sort(D @ v)[::-1][:2] for v in Q]; wrong = [ids[i] not in q.gold for i, q in zip(de, qs)]; R = {}
for name, cond in (("两路首位不一致", [a != b for a, b in zip(de, bm)]), ("首位与第二名分差小于 0.005", [g[0] - g[1] < 0.005 for g in ga]), ("首位与第二名分差小于 0.002", [g[0] - g[1] < 0.002 for g in ga]), ("两个条件同时成立", [a != b and g[0] - g[1] < 0.005 for a, b, g in zip(de, bm, ga)])):
    n = sum(cond); w = sum(c and x for c, x in zip(cond, wrong)); R[name] = {"触发比例": round(n / len(qs), 3), "触发组首位错误率": round(w / max(1, n), 3), "未触发组首位错误率": round((sum(wrong) - w) / max(1, len(qs) - n), 3), "覆盖的错误": round(w / sum(wrong), 3)}
out["ch08"] = {"首位错误": sum(wrong), **R}
# 14：同一问题同时到达
def trial(shared, n=50, cost=0.05):
    calls = []; sf = SingleFlight(); lat = []
    def work(): calls.append(1); time.sleep(cost); return 1
    def one(): t = time.perf_counter(); (sf.do("q", work) if shared else work()); lat.append(time.perf_counter() - t)
    ts = [threading.Thread(target=one) for _ in range(n)]; [t.start() for t in ts]; [t.join() for t in ts]; return {"请求": n, "实际计算": len(calls), "耗时中位数（毫秒）": round(float(np.median(lat)) * 1000)}
out["ch14"] = {"不合并": trial(False), "合并": trial(True)}
# 18：租户可见文档数对首位相似度的影响：答案在与不在可见范围内
R = {}
for n in (10, 30, 100, 200):
    a, b = [], []
    for s in range(20):
        r = np.random.default_rng(s); vis = r.choice(len(docs), n, replace=False); sims = Q @ D[vis].T; top = sims.max(1); has = np.array([any(ids[i] in q.gold or by[ids[i]].text.split("## ")[1:] == by[q.gold[0]].text.split("## ")[1:] for i in vis) for q in qs]); a += list(top[has]); b += list(top[~has])
    q = lambda x: [round(float(v), 3) for v in np.percentile(x, [5, 50, 95])] if len(x) else None
    R[str(n)] = {"有答案的问题占比": round(len(a) / (len(a) + len(b)), 3), "有答案：首位相似度 P5/50/95": q(a), "无答案：首位相似度 P5/50/95": q(b), "无答案中首位达到 0.70": round(float(np.mean(np.array(b) >= 0.70)), 3)}
out["ch18"] = R
Path("runs/batch_c3.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))

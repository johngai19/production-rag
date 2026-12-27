"""第 10、15 章补充：按分数截断的三种规则；缓存命中率对时延分位数的影响（后者为模拟）。"""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from prag.corpus import load_corpus
from prag.evalset import load_evalset

docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; by = {d.doc_id: d for d in docs}; qs = load_evalset("data/eval.jsonl"); m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
D = m.encode([d.text for d in docs], normalize_embeddings=True); Q = m.encode(["为这个句子生成表示以用于检索相关文章：" + q.q for q in qs], normalize_embeddings=True); R = {}


def gap(s, lo=2, hi=20, r=2.5):
    d = [s[i] - s[i + 1] for i in range(hi)]
    for i in range(lo - 1, hi):
        if d[i] > r * max(np.mean(d[:i + 1]) if i else 0, 1e-4) and i + 1 >= lo: return i + 1
    return hi


for name, f in (("固定取 5 条", lambda s: 5), ("绝对阈值 0.70", lambda s: int((s >= 0.70).sum())), ("绝对阈值 0.75", lambda s: int((s >= 0.75).sum())), ("首位的 95% 以上", lambda s: int((s >= 0.95 * s[0]).sum())), ("首位的 98% 以上", lambda s: int((s >= 0.98 * s[0]).sum())), ("首位的 99% 以上", lambda s: int((s >= 0.99 * s[0]).sum())), ("分差落差，2 至 20 条", gap)):
    n, hit = [], 0
    for q, v in zip(qs, Q):
        o = np.argsort(-(D @ v), kind="stable"); s = (D @ v)[o]; k = f(s); n.append(k); hit += any(ids[i] in q.gold for i in o[:k])
    R[name] = {"金标入选": round(hit / len(qs), 3), "条数中位数": int(np.median(n)), "条数最少": int(min(n)), "条数最多": int(max(n)), "一条也没有": sum(x == 0 for x in n)}
out = {"cutoff": R}; rng = np.random.default_rng(3); H = {}
sig = np.log(8 / 3) / 1.645
for h in (0, 0.2, 0.4, 0.6, 0.8):
    x = np.where(rng.random(400000) < h, 0.1, 3 * np.exp(rng.normal(0, sig, 400000))); H[str(h)] = [round(float(v), 2) for v in (x.mean(), *np.percentile(x, [50, 95, 99]))]
out["cache_mix（均值、P50、P95、P99，秒）"] = H
Path("runs/cutoff_mix.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))

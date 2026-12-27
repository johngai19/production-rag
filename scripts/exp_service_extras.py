"""第 14 章补充实验：乱序重放、语义缓存阈值、缓存淘汰策略。用法：python scripts/exp_service_extras.py"""
import json, random, sys
from collections import Counter, OrderedDict, deque
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.evalset import load_evalset
from prag.service.replay import Applier, Event, truth
from prag.service.semantic_cache import SemanticCache
out = {}
# ---- 重放 ----
def history(rng, n=20):
    return [Event(f"D{d}", v, "delete" if rng.random() < 0.2 else "put", f"{d}-{v}") for d in range(n) for v in range(1, rng.randint(2, 6))]
rep = {}
for name, dup, shuffle, lose in (("按序、不重复", 0, 0, 0), ("重复投递", .3, 0, 0), ("局部乱序（相邻 5 条内）", 0, 5, 0), ("完全乱序并重复", .3, 10 ** 6, 0), ("完全乱序并丢失 2%", 0, 10 ** 6, .02)):
    r = {"无版本号": 0, "版本号": 0, "版本号加墓碑": 0}; T = 1000
    for s in range(T):
        rng = random.Random(s); ev = history(rng); rng.shuffle(ev); ev.sort(key=lambda e: e.version); feed = ev + rng.sample(ev, int(dup * len(ev)))
        if shuffle: feed = [e for _, e in sorted((i + rng.random() * shuffle, i, e) if False else (i + rng.random() * shuffle, e.doc_id + str(e.version) + str(i), e) for i, e in enumerate(feed))] if False else [feed[i] for i in sorted(range(len(feed)), key=lambda i: i + rng.random() * shuffle)]
        feed = [e for e in feed if rng.random() >= lose]; t = truth(ev)
        st = {}
        for e in feed: st.pop(e.doc_id, None) if e.op == "delete" else st.__setitem__(e.doc_id, e.text)
        r["无版本号"] += st != t
        for k, tb in (("版本号", False), ("版本号加墓碑", True)):
            a = Applier(tombstone=tb); [a.apply(e) for e in feed]; r[k] += {d: x for d, (_, x) in a.docs.items()} != t
    rep[name] = {k: round(v / T, 3) for k, v in r.items()}
out["replay"] = rep
# ---- 语义缓存 ----
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu"); qs = load_evalset("data/eval.jsonl"); enc = lambda xs: m.encode(xs, normalize_embeddings=True)
para = [q.q.replace("应如何处理", "怎么办").replace("周期是多少", "多久做一次").replace("应为多少", "要拧多大").replace("按 V2.1 版手册，", "V2.1 版手册里，") for q in qs]
A, B = enc([q.q for q in qs]), enc(para); same = [float(a @ b) for a, b in zip(A, B)]; S = A @ A.T; np.fill_diagonal(S, -1)
out["semantic_pairs"] = {"同义改写的相似度 P5/P50": [round(float(np.percentile(same, p)), 3) for p in (5, 50)], "最近的不同问题 P50/P95/最大": [round(float(np.percentile(S.max(1), p)), 3) for p in (50, 95, 100)]}
sc = {}
half = list(range(0, 120, 2)); rest = [i for i in range(120) if i % 2]
for guard in (False, True):
    for th in (0.80, 0.85, 0.90, 0.95, 0.98):
        c = SemanticCache(th, guard); [c.put(A[i], qs[i].q, qs[i].answer + "|" + qs[i].gold[0]) for i in half]
        good = sum((h := c.get(B[i], para[i])) is not None and h[0] == qs[i].q for i in half); wrong1 = sum((h := c.get(B[i], para[i])) is not None and h[0] != qs[i].q for i in half)
        wrong2 = sum(c.get(A[i], qs[i].q) is not None for i in rest)
        sc[f"{'有' if guard else '无'}标识符核对 {th}"] = {"改写问法命中正确": f"{good}/60", "改写问法命中错误": f"{wrong1}/60", "新问题被误命中": f"{wrong2}/60"}
out["semantic"] = sc
# ---- 淘汰 ----
def sim(policy, reqs, cap, ttl=None):
    hit = 0; od = OrderedDict(); fr = Counter(); born = {}
    for t, k in enumerate(reqs):
        fr[k] += 1
        if k in od and (ttl is None or t - born[k] < ttl):
            hit += 1
            if policy == "LRU": od.move_to_end(k)
            continue
        od.pop(k, None); od[k] = 1; born[k] = t
        if len(od) > cap: od.pop(min((x for x in od if x != k), key=fr.__getitem__)) if policy == "LFU" else od.popitem(last=False)
    return round(hit / len(reqs), 3)
rng = np.random.default_rng(3); N = 5000; ev = {}
for a in (0.8, 1.1):
    p = 1 / np.arange(1, N + 1) ** a; p /= p.sum(); base = rng.choice(N, 40000, p=p); shift = base.copy(); shift[20000:] = (shift[20000:] + 700) % N
    scan = base.copy(); idx = rng.random(40000) < .1; scan[idx] = N + np.arange(idx.sum())
    for wname, w in (("平稳", base), ("热点中途转移", shift), ("混入一成一次性问题", scan)):
        ev[f"α={a} {wname}"] = {f"{pol} 容量{c}": sim(pol, w.tolist(), c) for pol in ("FIFO", "LRU", "LFU") for c in (100, 500)}
    ev[f"α={a} 容量上界"] = {str(c): round(float(p[:c].sum()), 3) for c in (100, 500)}
out["evict"] = ev
Path("runs/service_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

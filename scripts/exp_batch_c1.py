"""第 2 至 9 章的第三批补充实验（离线，bge-small-zh-v1.5，CPU）。用法：python scripts/exp_batch_c1.py [章号…]"""
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset

P = "为这个句子生成表示以用于检索相关文章："
docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; by = {d.doc_id: d for d in docs}; qs = load_evalset("data/eval.jsonl")
f = Path("runs/batch_c1.json"); out = json.loads(f.read_text()) if f.exists() else {}; want = set(sys.argv[1:]); go = lambda c: not want or c in want
_m = None


def enc(t, **k):
    global _m
    if _m is None:
        from sentence_transformers import SentenceTransformer
        _m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    return _m.encode(t, normalize_embeddings=True, batch_size=k.pop("batch_size", 32), **k)


def met(ranks): return {"R@1": round(sum(r == 1 for r in ranks) / len(ranks), 3), "R@5": round(sum(bool(r) and r <= 5 for r in ranks) / len(ranks), 3), "MRR": round(sum(1 / r if r else 0 for r in ranks) / len(ranks), 3)}


if go("2"):
    from prag.parsing.near_dup import canonical, classify, hamming, key_facts, simhash
    S = [simhash(d.text) for d in docs]; K = [key_facts(d.text) for d in docs]; body = [re.sub(r"^#.*\n|^文档编号.*\n", "", d.text, flags=re.M) for d in docs]
    pairs = {t: Counter() for t in (3, 6, 10)}; hist = Counter()
    for i in range(len(docs)):
        for j in range(i):
            h = hamming(S[i], S[j]); hist[min(h, 32)] += 1
            rel = "同文档族另一版本" if docs[i].model == docs[j].model and re.sub(r"V\d\.\d", "", docs[i].title) == re.sub(r"V\d\.\d", "", docs[j].title) else "同型号" if docs[i].model == docs[j].model else "不同型号"
            for t in pairs:
                if h <= t: pairs[t][rel] += 1
    fam = [hamming(S[i], S[j]) for i in range(len(docs)) for j in range(i) if docs[i].model == docs[j].model and re.sub(r"V\d\.\d", "", docs[i].title) == re.sub(r"V\d\.\d", "", docs[j].title)]
    copies = []                                                  # 造 60 份副本：空白、标点全半角、页脚水印、换行位置
    rng = random.Random(7)
    for d in rng.sample(docs, 60):
        t = d.text; k = rng.choice("空白 半角 水印 换行".split())
        t2 = {"空白": t.replace("，", "， ").replace("。", "。 "), "半角": t.replace("，", ",").replace("（", "(").replace("）", ")"), "水印": t + "\n内部资料，未经许可不得外传。第 1 页，共 1 页\n", "换行": re.sub(r"(.{38})", r"\1\n", t)}[k]
        copies.append((k, hamming(simhash(t), simhash(t2)), classify(t, t2, 10), hamming(simhash(canonical(t)), simhash(canonical(t2))), classify(canonical(t), canonical(t2), 10)))
    out["ch02"] = {"文档对": sum(hist.values()), "各阈值命中的文档对": {str(t): dict(c) for t, c in pairs.items()}, "同族两版的距离": {"最小": min(fam), "中位": int(np.median(fam)), "最大": max(fam), "对数": len(fam)},
                   "副本": {k: {"距离最大": max(c[1] for c in copies if c[0] == k), "判为副本": sum(c[2] == "副本" for c in copies if c[0] == k), "规范化后距离最大": max(c[3] for c in copies if c[0] == k), "规范化后判为副本": sum(c[4] == "副本" for c in copies if c[0] == k), "条数": sum(n == k for n, *_ in copies)} for k in ("空白", "半角", "水印", "换行")}}
    out["ch02"]["距离不超过 10 的文档对"] = dict(Counter(classify(canonical(docs[i].text), canonical(docs[j].text), 10) for i in range(len(docs)) for j in range(i) if hamming(S[i], S[j]) <= 10))

if go("3"):
    from prag.chunking.base import chunk_document
    whole = [(d.doc_id, d.title + "｜" + d.text) for d in docs]; sec = [(c.doc_id, c.embed_text) for d in docs for c in chunk_document(d, "section", title_prefix=True)]; sec0 = [(c.doc_id, c.text) for d in docs for c in chunk_document(d, "section")]
    V = {n: enc([t for _, t in x]) for n, x in (("整篇", whole), ("按节", sec), ("按节，无标题前缀", sec0))}; Q = enc([P + q.q for q in qs]); X = {"整篇": whole, "按节": sec, "按节，无标题前缀": sec0}; R = {}
    def rank(owner, s, q):
        seen = []
        for i in np.argsort(-s, kind="stable"):
            if owner[i] not in seen: seen.append(owner[i])
            if len(seen) >= 50: break
        return next((r + 1 for r, d in enumerate(seen) if d in q.gold), None)
    for name, parts in (("整篇", ["整篇"]), ("按节", ["按节"]), ("按节，无标题前缀", ["按节，无标题前缀"]), ("两种粒度同一索引", ["整篇", "按节"])):
        own = [o for p in parts for o, _ in X[p]]; M = np.concatenate([V[p] for p in parts]); r = [rank(own, M @ v, q) for v, q in zip(Q, qs)]
        top_src = Counter("整篇" if np.argmax(M @ v) < len(V[parts[0]]) else "按节" for v in Q) if len(parts) > 1 else None
        R[name] = {**met(r), **{t: met([x for x, q in zip(r, qs) if q.type == t])["R@1"] for t in ("fact", "fault", "version")}, "向量数": len(own), **({"首位来自": dict(top_src)} if top_src else {})}
    out["ch03"] = R

if go("4"):
    T = [d.text for d in docs[:48]] + [q.q for q in qs[:48]]; m = None; enc(["预热"]); base = enc(T, batch_size=1); R = {}
    for name, bs, order in (("批量 8，原次序", 8, range(len(T))), ("批量 32，原次序", 32, range(len(T))), ("批量 96，长短混排", 96, random.Random(3).sample(range(len(T)), len(T)))):
        order = list(order); v = np.empty_like(base)
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]; v[idx] = _m.encode([T[i] for i in idx], normalize_embeddings=True, batch_size=bs)
        R[name] = {"最小余弦": float((v * base).sum(1).min()), "最大单维差": float(np.abs(v - base).max())}
    D = enc([d.text for d in docs]); Q = enc([P + q.q for q in qs]); D1 = np.concatenate([_m.encode([d.text], normalize_embeddings=True) for d in docs])
    a = [list(np.argsort(-(D @ v), kind="stable")[:10]) for v in Q]; b = [list(np.argsort(-(D1 @ v), kind="stable")[:10]) for v in Q]
    R["排序"] = {"前 10 名次序完全相同的问题": int(sum(x == y for x, y in zip(a, b))), "首位相同": int(sum(x[0] == y[0] for x, y in zip(a, b))), "n": len(qs)}
    L = sorted(range(len(T)), key=lambda i: len(T[i])); t = {}
    for name, order in (("按长度排序", L), ("随机次序", random.Random(3).sample(range(len(T)), len(T)))):
        best = 9e9
        for _ in range(3):
            s0 = time.perf_counter()
            for s in range(0, len(T), 16): _m.encode([T[i] for i in order[s:s + 16]], batch_size=16, normalize_embeddings=True)
            best = min(best, time.perf_counter() - s0)
        t[name] = round(best, 3)
    R["编码耗时（秒，96 条，批量 16，3 次取最小）"] = t; out["ch04"] = R

if go("5"):
    import hnswlib
    X = np.load("runs/expanded/vectors.npy").astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True); N, dim = X.shape; rng = np.random.default_rng(5); Qx = X[rng.choice(N, 200, replace=False)] + rng.normal(0, 0.02, (200, dim)).astype(np.float32); Qx /= np.linalg.norm(Qx, axis=1, keepdims=True)
    def recall(ix, live, ef):
        ix.set_ef(ef); lab, _ = ix.knn_query(Qx, k=10); live = np.array(sorted(live)); E = Qx @ X[live].T; kth = np.sort(E, 1)[:, -10]; return round(float(np.mean([(X[l] @ q >= k - 1e-6).sum() / 10 for l, q, k in zip(lab, Qx, kth)])), 3)
    lat = lambda ix: round(min((lambda s: (ix.knn_query(Qx, k=10, num_threads=1), time.perf_counter() - s)[1])(time.perf_counter()) for _ in range(5)) / 200 * 1e6)
    R = []
    for mode in ("原位更新", "标记删除后追加"):
        ix = hnswlib.Index("ip", dim); ix.init_index(N * 5, M=16, ef_construction=100, random_seed=1); perm = rng.permutation(N); ix.add_items(X[perm], perm); lab = np.arange(N); nxt = N
        def rec(ef):
            ix.set_ef(ef); l, _ = ix.knn_query(Qx, k=10); E = Qx @ X.T; kth = np.sort(E, 1)[:, -10]; inv = {int(v): i for i, v in enumerate(lab)}; return round(float(np.mean([(X[[inv[int(z)] for z in row]] @ q >= k - 1e-6).sum() / 10 for row, q, k in zip(l, Qx, kth)])), 3)
        for rd in range(0, 17):                                  # 每轮更新四分之一的文档，内容不变，相当于重新写入
            if rd:
                up = rng.choice(N, N // 4, replace=False)
                if mode == "原位更新": ix.add_items(X[up], up)
                else:
                    for i in up: ix.mark_deleted(int(lab[i]))
                    new = np.arange(nxt, nxt + len(up)); nxt += len(up); lab[up] = new; ix.add_items(X[up], new)
            if rd % 4 == 0: ix.set_ef(16); R.append({"方式": mode, "累计更新占全库": rd * 0.25, "ef=16": rec(16), "ef=64": rec(64), "ef=64 单查询微秒": lat(ix), "结点数": ix.get_current_count()})
    out["ch05"] = R

if go("6"):
    from prag.retrieval import BM25Index
    from prag.retrieval.feedback import prf_query
    from prag.retrieval.tokenize import tokenize
    tok = [tokenize(d.text) for d in docs]; df = Counter(t for x in tok for t in set(x)); ix = BM25Index([d.text for d in docs]); se = lambda q, k: [h.idx for h in ix.search(q, k)]; R = {}
    oral = [(q.q, q) for q in qs]
    noid = [(re.sub(r"HY-[A-Z]\d+\s*的?|按 V\d\.\d 版手册，|报故障码 E[KBD]\d+", "", q.q), q) for q in qs if q.type == "fault"]
    def ev(Z, **k):
        r = []; ex = []
        for t, q in Z:
            z = prf_query(t, se, tok, tokenize, df, **k) if k else t; ex.append(z); top = [ids[i] for i in se(z, 50)]; gold = set(q.gold) | ({d.doc_id for d in docs if d.title.split()[-1] == by[q.gold[0]].title.split()[-1]} if Z is noid else set()); r.append(next((i + 1 for i, d in enumerate(top) if d in gold), None))
        return met(r), ex
    for nm, Z in (("原问题 120 条", oral), ("去掉型号与故障码的故障描述 30 条", noid)):
        R[nm] = {"不扩展": ev(Z)[0]}
        for t, rep in ((5, 1), (10, 1), (10, 3), (20, 1)):
            m, ex = ev(Z, feedback_docs=3, terms=t, repeat=rep); R[nm][f"加 {t} 个词，原查询重复 {rep} 次"] = m
        R[nm]["例"] = ev(Z[:1], feedback_docs=3, terms=10, repeat=1)[1][0]
    out["ch06"] = R

if go("7"):
    from prag.query.extract import build_filter, extract_by_rule
    from prag.query.split_multi import split_question
    from prag.retrieval import BM25Index
    ix = BM25Index([d.text for d in docs]); se = lambda q, k: [ids[h.idx] for h in ix.search(q, k)]; rng = random.Random(11); fact = [q for q in qs if q.type == "fact"]; rows = []
    for _ in range(60):
        a, b = rng.sample(fact, 2); sm = by[a.gold[0]].model == by[b.gold[0]].model
        mb = by[b.gold[0]].model; sb = b.q if not sm else b.q.replace(mb + " 的", ""); rows.append((a.q.rstrip("？") + rng.choice(["，另外", "；", "，还有"]) + sb, a, b, sm))
    def top(q, k): return se(q, k)
    R = Counter()
    for q, a, b, sm in rows:
        one = top(q, 5); parts = split_question(q); lists = [top(p, 5) for p in parts]; mix = []
        for i in range(5):
            for l in lists:
                if l[i] not in mix: mix.append(l[i])
        R["拆成两条"] += len(parts) == 2; ok = lambda L, k: all(any(x in g.gold or by[x].text.split("## ")[1:] == by[g.gold[0]].text.split("## ")[1:] for x in L[:k]) for g in (a, b))
        R["不拆，两篇都进前 2"] += ok(one, 2); R["不拆，两篇都进前 5"] += ok(one, 5); R["拆分后各取首位，两篇都对"] += ok(mix, 2); R["拆分后合并，两篇都进前 5"] += ok(mix, 5)
    out["ch07"] = {"n": len(rows), "同一型号": sum(r[3] for r in rows), **R, "例": [rows[0][0], split_question(rows[0][0])], "单一问题被误拆": sum(len(split_question(q.q)) > 1 for q in qs)}

if go("9"):
    from prag.generation.citations import check_answer
    from prag.generation.mutate import mutation_report
    A = []
    for q in qs:
        d = by[q.gold[0]]; m = re.search(r"更换的周期为|检查的周期为|清洁的周期为|复测的周期为|的周期为", d.text)
        if q.type != "fault":
            s = next(x for x in re.split(r"(?<=。)|\n", d.text) if x and re.sub(r"\s", "", q.answer) in re.sub(r"\s", "", x)).strip(); cond = next((x.strip() for x in re.split(r"(?<=。)|\n", d.text) if x and "粉尘" in x), "")
            A.append((f"{s.rstrip('。') if d.model in s else d.model + ' 的' + s.rstrip('。')}[E1]。" + (cond.rstrip("。") + "[E1]。" if cond else ""), [d.title + "\n" + d.text]))
        else: A.append((f"{d.model} 出现该故障时，{q.answer.rstrip('。')}[E1]。拆检前须确认主电源断开且储能部件泄压完毕[E1]。", [d.title + "\n" + d.text]))
    def bad(a, c):
        r = check_answer(a, c); return not r["ids_valid"] or any(s["status"] != "supported" for s in r["sentences"])
    from prag.generation.extra_checks import ITEMS, extra
    topic = {a: next((x for x in ITEMS if x in a), "") for a, _ in A}; ctx2topic = {c[0]: topic[a] for a, c in A}
    def bad2(a, c): return bad(a, c) or any(extra(a, c[0], ctx2topic[c[0]]).values())
    both = mutation_report(A, bad2); out["ch09"] = {k: {"拦下": v[0], "加三项检查后拦下": both[k][0], "施加": v[1]} for k, v in mutation_report(A, bad).items()}; out["ch09"]["未篡改时被三项检查误拦的原因"] = dict(Counter(k for a, c in A for k, v in extra(a, c[0], topic[a]).items() if v)); out["ch09"]["状态样例"] = check_answer(A[0][0], A[0][1])["sentences"][:1]
done = {k: v for k, v in out.items() if go(k[2:].lstrip("0"))}; out = {**(json.loads(f.read_text()) if f.exists() else {}), **done}; f.write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps({k: v for k, v in out.items() if go(k[2:].lstrip("0"))}, ensure_ascii=False, indent=1))

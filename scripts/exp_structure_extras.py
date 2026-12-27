"""第 13 章补充实验：子块分数聚合方式、两跳问题的三种检索、层级检索的比较次数。用法：python scripts/exp_structure_extras.py"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.chunking.splitters import split_sections, split_sentences
from prag.corpus import load_corpus
from prag.corpus.long_docs import build_long_manuals
from prag.evalset import load_evalset
from prag.retrieval import BM25Index
from prag.retrieval.aggregate import aggregate
from prag.retrieval.entity_graph import EntityGraph, extract_entities
from sentence_transformers import SentenceTransformer
P = "为这个句子生成表示以用于检索相关文章："; m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu"); enc = lambda xs: m.encode(xs, normalize_embeddings=True)
docs = load_corpus("data/corpus"); by = {d.doc_id: d for d in docs}; qs = load_evalset("data/eval.jsonl"); out = {}
# ---- 聚合：整册手册（长）与规程、通告（短）混排，子块为句子，父块为文档 ----
L = build_long_manuals(docs); span = {p: x.doc.doc_id for x in L for p in x.section_spans}
pool = [(x.doc.doc_id, x.doc.title, x.doc.text) for x in L] + [(d.doc_id, d.title, d.text) for d in docs if d.doc_type != "manual"]
su, sp = [], []
for did, t, txt in pool:
    for a, b in split_sentences(txt):
        s = txt[a:b].strip()
        if len(s) > 5 and not s.startswith("#") and "文档编号" not in s: su.append(f"{t}｜{s}"); sp.append(did)
V = enc(su); Q = enc([P + q.q for q in qs]); n_child = {p: sp.count(p) for p in set(sp)}; long_ids = {x.doc.doc_id for x in L}; agg = {}
for how in ("max", "topk", "mean", "sum", "logsum"):
    r1 = {"fact": [], "fault": [], "version": []}; lg = 0; mr = []
    for q, v in zip(qs, Q):
        o = [p for p, _ in aggregate(V @ v, sp, how)]; g = {span.get(x, x) for x in q.gold}; rk = next(i for i, p in enumerate(o, 1) if p in g); r1[q.type].append(rk == 1); mr.append(1 / rk); lg += o[0] in long_ids
    agg[how] = {"R@1": round(float(np.mean([x for v in r1.values() for x in v])), 3), "MRR": round(float(np.mean(mr)), 3), **{t: round(float(np.mean(v)), 3) for t, v in r1.items()}, "首位为整册手册": round(lg / len(qs), 3)}
out["aggregate"] = {"子块数": len(su), "整册手册的子块中位数": int(np.median([n_child[i] for i in long_ids])), "短文档的子块中位数": int(np.median([n for p, n in n_child.items() if p not in long_ids])), "金标为整册的问题占比": round(float(np.mean([span.get(q.gold[0]) is not None for q in qs])), 3), "by": agg}
# ---- 两跳 ----
notice = {}
for d in docs:
    if d.doc_type == "notice": notice[(d.model, re.search(r"HY-\w+ (\S+?)紧固扭矩", d.title)[1])] = d.doc_id
parts = sorted({k[1] for k in notice}); hop = []
for d in docs:
    if d.doc_type == "procedure":
        e = re.search(r"复紧(.+?)[，,]", d.text)
        if e and (d.model, e[1]) in notice: hop.append((f"{d.model} 报 {re.search(r'E[KBD]\d{2}', d.title)[0]}，处理时要复紧的部位，紧固扭矩应为多少？", d.model, re.search(r"E[KBD]\d{2}", d.title)[0], d.doc_id, e[1], notice[(d.model, e[1])]))
ix = BM25Index([d.text for d in docs]); ids = [d.doc_id for d in docs]; D = enc([d.text for d in docs])
vocab = parts + ["润滑油更换", "油气分离滤芯", "空气滤芯", "冷却液更换", "皮带张紧", "绝缘电阻"]; G = EntityGraph({d.doc_id: extract_entities(d.text, vocab) | {d.model} for d in docs})
def bm(q, k=10): return [ids[h.idx] for h in ix.search(q, k)]
def two(q, model):
    first = bm(q, 5); src = next((x for x in first if by[x].doc_type == "procedure" and by[x].model == model and re.search(r"复紧(.+?)[，,]", by[x].text)), None)
    if not src: return first
    part = re.search(r"复紧(.+?)[，,]", by[src].text)[1]; sec = [x for x in bm(f"{model} {part}紧固扭矩", 5)]; out_ = [src]
    for x in sec + first:
        if x not in out_: out_.append(x)
    return out_
rank_all, rank_type = [], []
res = {k: [0, 0, 0, 0] for k in ("单次检索 BM25", "单次检索 稠密", "实体图随机游走", "模板两跳 BM25")}
for q, model, code, pro, part, no in hop:
    v = enc([P + q])[0]; R = {"单次检索 BM25": bm(q), "单次检索 稠密": [ids[i] for i in np.argsort(-(D @ v), kind="stable")[:10]], "实体图随机游走": [d for d, _ in G.search({model, code, "扭矩"} if "扭矩" in G.ei else {model, code}, 10)], "模板两跳 BM25": two(q, model)}
    walk = [d for d, _ in G.search({model, code}, 240)]; rank_all.append(walk.index(no) + 1 if no in walk else None); nt = [d for d in walk if by[d].doc_type == "notice"]; rank_type.append(nt.index(no) + 1)
    twin = {x.doc_id for x in docs if x.doc_type == "procedure" and x.model == model and x.title == by[pro].title}
    for k, r in R.items():
        res[k][0] += bool(twin & set(r[:5])); res[k][1] += no in r[:5]; res[k][2] += bool(twin & set(r[:2])) and no in r[:2]; res[k][3] += bool(twin & set(r[:5])) and no in r[:5]
out["two_hop"] = {"n": len(hop), "图上第二跳文档名次": sorted(rank_all), "只在通告中的名次": sorted(rank_type), "图规模": [len(G.docs), len(G.ents)], **{k: {"第一跳文档进前 5": round(a / len(hop), 3), "第二跳文档进前 5": round(b / len(hop), 3), "两篇都进前 2": round(c / len(hop), 3), "两篇都进前 5": round(d / len(hop), 3)} for k, (a, b, c, d) in res.items()}}
# ---- 层级检索：先选文档族代表，再在族内比较 ----
X = np.load("runs/expanded/vectors.npy").astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True); meta = [json.loads(l) for l in open("runs/expanded/meta.jsonl")]
base = sorted({r["base"] for r in meta}); bi = {b: i for i, b in enumerate(base)}; mem = [[] for _ in base]
for i, r in enumerate(meta): mem[bi[r["base"]]].append(i)
C = np.stack([X[g].mean(0) for g in mem]); C /= np.linalg.norm(C, axis=1, keepdims=True); E = X @ Q.T; kth = np.sort(E, axis=0)[::-1][9]; H = {}
for t in (1, 3, 5, 10, 20, 40):
    rec = cmp_ = 0
    for j, v in enumerate(Q):
        c = np.argsort(-(C @ v))[:t]; cand = [i for x in c for i in mem[x]]; cmp_ += len(base) + len(cand); s = np.sort(E[cand, j])[::-1][:10]; rec += (s >= kth[j] - 1e-6).sum() / 10
    H[str(t)] = {"Recall@10": round(rec / len(Q), 3), "平均比较次数": round(cmp_ / len(Q)), "占全库": round(cmp_ / len(Q) / len(X), 3)}
out["hierarchy"] = {"主题数": len(base), "by": H}
Path("runs/structure_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

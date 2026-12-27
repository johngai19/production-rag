"""第 17 章补充实验：时效、过滤、路由三项的全部开关组合。稠密一路用 bge-small-zh-v1.5，字面一路用 BM25。"""
import itertools, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.query.extract import extract_by_rule, route
from prag.retrieval import BM25Index
from sentence_transformers import SentenceTransformer
docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; qs = load_evalset("data/eval.jsonl"); m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
D = m.encode([d.text for d in docs], normalize_embeddings=True); Q = m.encode(["为这个句子生成表示以用于检索相关文章：" + q.q for q in qs], normalize_embeddings=True); bm = BM25Index([d.text for d in docs])
cur = np.array([d.superseded_by is None for d in docs]); out = {}; per = {}
for rec, flt, rt in itertools.product((0, 1), repeat=3):
    r = {}
    for q, v in zip(qs, Q):
        f = extract_by_rule(q.q); mask = np.ones(len(docs), bool)
        if flt:
            if f["product"]: mask &= np.array([d.model == f["product"] for d in docs])
            if f["version"]: mask &= np.array([d.version == f["version"] for d in docs])
        if rec and not f["version"]: mask &= cur
        s = bm.scores(q.q) if rt and route(q.q, f) == "lexical" else D @ v; s = np.where(mask, s, -9); r[q.qid] = ids[int(np.argsort(-s, kind="stable")[0])] in q.gold
    per[(rec, flt, rt)] = r; k = "+".join(n for n, on in (("时效", rec), ("过滤", flt), ("路由", rt)) if on) or "基线"
    out[k] = {"全部": round(np.mean(list(r.values())), 3), **{t: round(float(np.mean([r[q.qid] for q in qs if q.type == t])), 3) for t in ("fact", "fault", "version")}}
A = lambda c: float(np.mean(list(per[c].values()))); names = ("时效", "过滤", "路由"); con = {}
for i, n in enumerate(names):
    add = lambda c: tuple(1 if j == i else x for j, x in enumerate(c)); off = lambda c: tuple(0 if j == i else x for j, x in enumerate(c))
    con[n] = {"最先加入": round(A(add((0, 0, 0))) - A((0, 0, 0)), 3), "最后加入": round(A((1, 1, 1)) - A(off((1, 1, 1))), 3), "六种次序平均": round(float(np.mean([A(add(tuple(1 if j in p[:p.index(i)] else 0 for j in range(3)))) - A(tuple(1 if j in p[:p.index(i)] else 0 for j in range(3))) for p in itertools.permutations(range(3))])), 3)}
Path("runs/case_factorial.json").write_text(json.dumps({"combos": out, "contribution": con}, ensure_ascii=False, indent=1)); print(json.dumps({"combos": out, "contribution": con}, ensure_ascii=False))

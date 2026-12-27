"""第 8 章补充实验：多样性重排、分数校准。用法：python scripts/exp_rerank_extras.py --out runs/rerank_extras.json"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.rerank.calibrate import IsotonicCalibrator, expected_calibration_error
from prag.rerank.diversity import mmr
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/rerank_extras.json"); a = ap.parse_args()
docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; by = {d.doc_id: d for d in docs}
qs = load_evalset("data/eval.jsonl"); hold = load_evalset("data/holdout.jsonl"); P = "为这个句子生成表示以用于检索相关文章："
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
D = m.encode([d.text for d in docs], normalize_embeddings=True); Q = m.encode([P + q.q for q in qs], normalize_embeddings=True); H = m.encode([P + q.q for q in hold], normalize_embeddings=True)
def fam(i):
    d = docs[i]; return re.sub(r"\s*V\d\.\d", "", d.title)
res = {}
# ---- 多样性 ----
sims = {"同族两版": [], "同型号异事项": [], "异型号同事项": []}
M = [i for i, d in enumerate(docs) if d.doc_type == "manual"]; S = D @ D.T
item = lambda i: docs[i].title.split("节 ")[-1]
for x in M:
    for y in M:
        if x < y:
            if fam(x) == fam(y): sims["同族两版"].append(S[x, y])
            elif docs[x].model == docs[y].model: sims["同型号异事项"].append(S[x, y])
            elif item(x) == item(y): sims["异型号同事项"].append(S[x, y])
res["sims"] = {k: {"n": len(v), "min": round(float(min(v)), 3), "median": round(float(np.median(v)), 3), "max": round(float(max(v)), 3)} for k, v in sims.items()}
def report(sel):
    r1 = np.mean([ids[s[0]] in q.gold for s, q in zip(sel, qs)]); r5 = np.mean([any(ids[i] in q.gold for i in s[:5]) for s, q in zip(sel, qs)])
    f = np.mean([len({fam(i) for i in s[:5]}) for s in sel]); mod = np.mean([np.mean([docs[i].model == (re.search(r"HY-[A-Z]\d+", q.q) or [None])[0] for i in s[:5]]) for s, q in zip(sel, qs)])
    return {"R@1": round(float(r1), 3), "R@5": round(float(r5), 3), "前5不同文档族": round(float(f), 2), "前5中型号相符": round(float(mod), 3)}
dv = {}
top50 = [np.argsort(-(D @ q), kind="stable")[:50] for q in Q]
dv["相关度排序"] = report([list(t[:5]) for t in top50])
for lam in (0.9, 0.7, 0.5, 0.3):
    dv[f"MMR λ={lam}"] = report([[int(t[i]) for i in mmr(q, D[t], 5, lam)] for q, t in zip(Q, top50)])
def famdedup(t):
    seen, out = set(), []
    for i in t:
        if fam(i) not in seen: seen.add(fam(i)); out.append(int(i))
    return out[:5]
dv["按族去重"] = report([famdedup(t) for t in top50]); res["diversity"] = dv
# ---- 校准 ----
def pairs(Qv, items):
    s, y = [], []
    for v, q in zip(Qv, items):
        sc = D @ v
        for i in np.argsort(-sc, kind="stable")[:10]: s.append(float(sc[i])); y.append(int(ids[i] in q.gold))
    return s, y
s, y = pairs(Q, qs); hs, hy = pairs(H, hold)
cal = IsotonicCalibrator().fit(s, y); ph = [cal(x) for x in hs]
res["calib"] = {"n_fit": len(s), "base_rate": round(float(np.mean(y)), 3), "segments": [{"上界": round(e, 3), "概率": round(p, 3), "样本": c} for e, p, c in zip(cal.edges, cal.probs, cal.counts)],
  "ece_raw": round(expected_calibration_error(hs, hy), 3), "ece_cal": round(expected_calibration_error(ph, hy), 3), "holdout_n": len(hs),
  "score_range": [round(min(s), 3), round(max(s), 3)],
  "gold_score": {t: [round(float(np.percentile([float(D[ids.index(q.gold[0])] @ v) for v, q in zip(Q, qs) if q.type == t], p)), 3) for p in (5, 50, 95)] for t in ("fact", "fault", "version")},
  "top_wrong": {t: [round(float(np.percentile([max(float(D[i] @ v) for i in range(len(ids)) if ids[i] not in q.gold) for v, q in zip(Q, qs) if q.type == t], p)), 3) for p in (5, 50, 95)] for t in ("fact", "fault", "version")}}
Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False))

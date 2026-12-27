"""第 4 章补充实验：度量等价与模长污染、三种降维、枢纽点、孪生分差。用法：python scripts/exp_embedding_extras.py"""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from sentence_transformers import SentenceTransformer
P = "为这个句子生成表示以用于检索相关文章："
m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu"); out = {}
X = np.load("runs/expanded/vectors.npy").astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True); meta = [json.loads(l) for l in open("runs/expanded/meta.jsonl")]
docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; qs = load_evalset("data/eval.jsonl")
D = m.encode([d.text for d in docs], normalize_embeddings=True); Q = m.encode([P + q.q for q in qs], normalize_embeddings=True)
def r1(S): o = np.argsort(-S, axis=1, kind="stable"); return round(float(np.mean([ids[o[i, 0]] in q.gold for i, q in enumerate(qs)])), 3), round(float(np.mean([any(ids[j] in q.gold for j in o[i, :5]) for i, q in enumerate(qs)])), 3)
# ---- 度量等价 ----
ip = Q @ D.T; l2 = ((Q[:, None] - D[None]) ** 2).sum(-1); out["equiv"] = {"max|l2-(2-2ip)|": float(np.abs(l2 - (2 - 2 * ip)).max()), "same_top10": float(np.mean([set(np.argsort(-ip[i], kind='stable')[:10]) == set(np.argsort(l2[i], kind='stable')[:10]) for i in range(len(qs))]))}
rng = np.random.default_rng(0); pol = {}
for spread in (0.0, 0.03, 0.1, 0.3):
    f = np.exp(rng.normal(0, spread, len(D))); pol[f"模长离散 {spread}"] = {"内积": r1(Q @ (D * f[:, None]).T), "模长 P5/P95": [round(float(np.percentile(f, p)), 2) for p in (5, 95)]}
out["norm_pollution"] = pol
# ---- 降维：万级向量，近邻召回 ----
E = X @ Q.T; order = np.argsort(-E, axis=0, kind="stable"); kth = np.sort(E, axis=0)[::-1][9]
def recall(B, A, c=10):
    S = B @ A.T; idx = np.argpartition(-S, c - 1, axis=1)[:, :c]
    return round(float(np.mean([min(10, (E[idx[i], i] >= kth[i] - 1e-6).sum()) / 10 for i in range(len(Q))])), 3)
mu = X.mean(0); U, Sg, Vt = np.linalg.svd(X - mu, full_matrices=False); var = np.cumsum(Sg ** 2) / (Sg ** 2).sum(); out["pca_var"] = {str(k): round(float(var[k - 1]), 3) for k in (32, 64, 128, 256)}
nrm = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True); red = {}
for k in (256, 128, 64, 32):
    R = rng.normal(size=(512, k)) / np.sqrt(k); W = Vt[:k].T
    red[str(k)] = {"截取前 k 维": [recall(nrm(Q[:, :k]), nrm(X[:, :k])), recall(nrm(Q[:, :k]), nrm(X[:, :k]), 100)], "随机投影": [recall(nrm(Q @ R), nrm(X @ R)), recall(nrm(Q @ R), nrm(X @ R), 100)],
                   "PCA": [recall(nrm((Q - mu) @ W), nrm((X - mu) @ W)), recall(nrm((Q - mu) @ W), nrm((X - mu) @ W), 100)]}
    red[str(k)]["R@1 贯穿语料"] = {"截取": r1(nrm(Q[:, :k]) @ nrm(D[:, :k]).T)[0], "随机投影": r1(nrm(Q @ R) @ nrm(D @ R).T)[0], "PCA": r1(nrm((Q - mu) @ W) @ nrm((D - mu) @ W).T)[0]}
out["reduce"] = red; out["full_r1"] = r1(Q @ D.T)
# ---- 枢纽点 ----
top = np.argsort(-(Q @ D.T), axis=1, kind="stable")[:, :10]; c = Counter(top.ravel().tolist()); occ = np.array([c.get(i, 0) for i in range(len(D))])
S = D @ D.T; np.fill_diagonal(S, -1); nn = np.argsort(-S, axis=1)[:, :10]; c2 = Counter(nn.ravel().tolist()); occ2 = np.array([c2.get(i, 0) for i in range(len(D))])
sk = lambda x: float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
hub = [(ids[i], docs[i].title, n) for i, n in c.most_common(5)]
Dc = nrm(D - D.mean(0)); Qc = nrm(Q - D.mean(0)); topc = np.argsort(-(Qc @ Dc.T), axis=1, kind="stable")[:, :10]; cc = Counter(topc.ravel().tolist()); occc = np.array([cc.get(i, 0) for i in range(len(D))])
out["hub"] = {"查询侧": {"偏度": round(sk(occ), 2), "最大": int(occ.max()), "期望": round(10 * len(qs) / len(D), 1), "从未出现": int((occ == 0).sum()), "前 10 篇占比": round(float(np.sort(occ)[::-1][:10].sum() / occ.sum()), 3)},
   "文档间": {"偏度": round(sk(occ2), 2), "最大": int(occ2.max()), "从未出现": int((occ2 == 0).sum())}, "去均值后查询侧": {"偏度": round(sk(occc), 2), "最大": int(occc.max()), "从未出现": int((occc == 0).sum()), "R": r1(Qc @ Dc.T)}, "top": hub,
   "均值向量模长": round(float(np.linalg.norm(D.mean(0))), 3), "两两相似度": [round(float(np.percentile(S[S > -1], p)), 3) for p in (1, 50, 99)]}
# ---- 孪生分差 ----
fam = lambda d: re.sub(r"\s*V\d\.\d", "", d.title); g = []
for i, q in enumerate(qs):
    a = ids.index(q.gold[0]); tw = [j for j, d in enumerate(docs) if j != a and fam(d) == fam(docs[a])]
    if tw:
        s = Q[i] @ D.T; other = max(float(s[j]) for j in range(len(ids)) if j != a and j not in tw); g.append((q.type, float(s[a] - max(s[j] for j in tw)), float(s[a] - other)))
G = {}
for t in ("fact", "fault", "version"):
    x = [v for v in g if v[0] == t]
    if x: G[t] = {"n": len(x), "与孪生分差 P5/P50/P95": [round(float(np.percentile([v[1] for v in x], p)), 4) for p in (5, 50, 95)], "与最近非孪生分差": [round(float(np.percentile([v[2] for v in x], p)), 4) for p in (5, 50, 95)], "金标胜出": sum(v[1] > 0 for v in x)}
out["twin"] = G
Path("runs/embedding_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

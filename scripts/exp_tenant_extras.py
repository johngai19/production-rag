"""第 18 章补充实验：突发租户对其他租户的影响，双模型索引比较。用法：python scripts/exp_tenant_extras.py"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.ops.fairness import simulate_tenants
out = {}
rates = {"甲（突发）": 0.4, **{f"租户{i}": 0.1 for i in range(1, 9)}}; burst = {"甲（突发）": (900, 1500, 6.0)}; R = {}
for name, pol, lim in (("公共队列", "fifo", None), ("按租户轮转", "rr", None), ("公共队列加限流", "fifo", {"甲（突发）": (0.8, 20)}), ("轮转加限流", "rr", {"甲（突发）": (0.8, 20)})):
    rs = [simulate_tenants(rates, 1.0, 3, pol, burst=burst, limits=lim, seed=s) for s in range(20)]
    oth = [np.mean([r[k][m] for k in r if k.startswith("租户")]) for m in ("p50", "p95") for r in rs]
    R[name] = {"其他租户 P50": round(float(np.mean(oth[:20])), 2), "其他租户 P95": round(float(np.mean(oth[20:])), 2), "突发租户 P50": round(float(np.mean([r["甲（突发）"]["p50"] for r in rs])), 1), "突发租户 P95": round(float(np.mean([r["甲（突发）"]["p95"] for r in rs])), 1), "突发租户被拒": round(float(np.mean([r["甲（突发）"]["rejected"] for r in rs])), 3)}
R["无突发，公共队列"] = (lambda r: {"其他租户 P50": round(float(np.mean([v["p50"] for k, v in r.items() if k.startswith("租户")])), 2), "其他租户 P95": round(float(np.mean([v["p95"] for k, v in r.items() if k.startswith("租户")])), 2)})(simulate_tenants(rates, 1.0, 3)); out["fairness"] = R
from sentence_transformers import SentenceTransformer
docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; qs = load_evalset("data/eval.jsonl"); M = {}
for n in ("BAAI/bge-small-zh-v1.5", "BAAI/bge-base-zh-v1.5"):
    m = SentenceTransformer(n, device="cpu"); D = m.encode([d.text for d in docs], normalize_embeddings=True, batch_size=16); Q = m.encode(["为这个句子生成表示以用于检索相关文章：" + q.q for q in qs], normalize_embeddings=True); M[n] = (D, Q)
fam = [re.sub(r"\s*V\d\.\d", "", d.title) for d in docs]
def mask(q):
    p = re.search(r"HY-[A-Z]\d+", q.q); v = re.search(r"V\d\.\d", q.q); m_ = np.array([(not p or d.model == p[0]) and ((d.version == v[0]) if v else d.superseded_by is None) for d in docs]); return m_
def top(n, f):
    D, Q = M[n]; return [[ids[i] for i in np.argsort(-np.where(mask(q) if f else True, D @ v, -9), kind="stable")[:10]] for q, v in zip(qs, Q)]
a, b = "BAAI/bge-small-zh-v1.5", "BAAI/bge-base-zh-v1.5"; C = {}
for f, nm in ((False, "不过滤"), (True, "按型号与版本过滤")):
    A, B = top(a, f), top(b, f); ra = [x[0] in q.gold for x, q in zip(A, qs)]; rb = [x[0] in q.gold for x, q in zip(B, qs)]
    C[nm] = {"旧 R@1": round(np.mean(ra), 3), "新 R@1": round(np.mean(rb), 3), "首位相同": round(np.mean([x[0] == y[0] for x, y in zip(A, B)]), 3), "前 5 重合度": round(np.mean([len(set(x[:5]) & set(y[:5])) / 5 for x, y in zip(A, B)]), 3), "前 5 按文档族重合度": round(np.mean([len({fam[ids.index(i)] for i in x[:5]} & {fam[ids.index(i)] for i in y[:5]}) / max(1, len({fam[ids.index(i)] for i in x[:5]})) for x, y in zip(A, B)]), 3), "新胜旧负": int(sum(y and not x for x, y in zip(ra, rb))), "旧胜新负": int(sum(x and not y for x, y in zip(ra, rb)))}
S = {n: [float(np.percentile([(D @ v)[ids.index(q.gold[0])] for v, q in zip(Q, qs)], p)) for p in (5, 50, 95)] for n, (D, Q) in M.items()}; C["金标相似度 P5/P50/P95"] = {n.split("/")[1]: [round(x, 3) for x in v] for n, v in S.items()}
D1, Q1 = M[a]; D2, _ = M[b]; C["维度"] = [D1.shape[1], D2.shape[1]]; out["swap"] = C
Path("runs/tenant_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

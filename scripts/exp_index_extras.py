"""第 5 章补充实验：插入顺序、IVF 分区扫描、删除标记堆积、图上过滤、重建后的金丝雀重合度。用法：python scripts/exp_index_extras.py"""
import json, time
from pathlib import Path
import faiss, hnswlib
import numpy as np
faiss.omp_set_num_threads(1)
X = np.load("runs/expanded/vectors.npy").astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True); N, D = X.shape
meta = [json.loads(l) for l in open("runs/expanded/meta.jsonl")]; rng = np.random.default_rng(1)
Qi = rng.choice(N, 200, replace=False); Q = X[Qi] + rng.normal(0, 0.02, (200, D)).astype(np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
E = Q @ X.T; out = {}
def rec(lab, mask=None):
    """按分数判定：返回结果中得分不低于（子集内）精确第 10 名的比例。"""
    e = E if mask is None else np.where(mask, E, -9); kth = np.sort(e, axis=1)[:, -10]
    return round(float(np.mean([sum(e[i, j] >= kth[i] - 1e-6 for j in set(l) if j >= 0) / 10 for i, l in enumerate(lab)])), 3)
def hnsw(order, M=16, efc=100, seed=100):
    p = hnswlib.Index("ip", D); p.init_index(N, M=M, ef_construction=efc, random_seed=seed); p.set_num_threads(1); p.add_items(X[order], order); return p
def query(p, ef, **kw):
    p.set_ef(ef); t = time.perf_counter(); lab, _ = p.knn_query(Q, 10, **kw); return lab, (time.perf_counter() - t) / len(Q) * 1000
# ---- 插入顺序 ----
orders = {"随机": rng.permutation(N), "按文档族连续": np.arange(N), "按与均值的距离由近到远": np.argsort(-(X @ X.mean(0))), "按与均值的距离由远到近": np.argsort(X @ X.mean(0))}
out["insert_order"] = {}
for name, o in orders.items():
    t = time.perf_counter(); p = hnsw(o); b = time.perf_counter() - t
    out["insert_order"][name] = {"建图秒": round(b, 1), **{f"ef={ef}": rec(query(p, ef)[0]) for ef in (10, 16, 32, 64, 128)}}
# ---- IVF ----
out["ivf"] = {}
for nlist in (16, 64, 100, 256, 512):
    q = faiss.IndexFlatIP(D); ix = faiss.IndexIVFFlat(q, D, nlist, faiss.METRIC_INNER_PRODUCT); ix.train(X); ix.add(X)
    sz = np.array([ix.invlists.list_size(i) for i in range(nlist)]); row = {"最大分区": int(sz.max()), "最小分区": int(sz.min()), "不均衡系数": round(float(nlist * (sz.astype(float) ** 2).sum() / N ** 2), 2)}
    for np_ in (1, 2, 4, 8, 16):
        ix.nprobe = np_; faiss.cvar.indexIVF_stats.reset(); _, I = ix.search(Q, 10); row[f"nprobe={np_}"] = [rec(I), round(faiss.cvar.indexIVF_stats.ndis / len(Q) / N, 3)]
    out["ivf"][str(nlist)] = row
# ---- 删除标记 ----
out["delete"] = {}; perm = rng.permutation(N)
for frac in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9):
    p = hnsw(orders["随机"]); dead = perm[:int(frac * N)]
    for i in dead: p.mark_deleted(int(i))
    mask = np.ones(N, bool); mask[dead] = False; r = {}
    for ef in (16, 64):
        try: lab, ms = query(p, ef); r[f"标记 ef={ef}"] = [rec(lab, mask), round(ms, 3)]
        except RuntimeError as e: r[f"标记 ef={ef}"] = "返回不足 10 条"
    live = np.flatnonzero(mask); q2 = hnswlib.Index("ip", D); q2.init_index(len(live), M=16, ef_construction=100); q2.set_num_threads(1); q2.add_items(X[live], live)
    for ef in (16, 64): lab, ms = query(q2, ef); r[f"重建 ef={ef}"] = [rec(lab, mask), round(ms, 3)]
    out["delete"][str(frac)] = r
# ---- 图上过滤 ----
out["filter"] = {}; p = hnsw(orders["随机"]); prod = np.array([m["product"] for m in meta]); reg = np.array([m["region"] for m in meta]); kind = np.array([m["kind"] for m in meta])
conds = {"随机 1%": np.isin(np.arange(N), perm[:N // 100]), "随机 5%": np.isin(np.arange(N), perm[:N // 20]), "随机 25%": np.isin(np.arange(N), perm[:N // 4]),
         "单一型号 1%": prod == "HY-K55B", "通告类 15%": kind == "notice"}
for name, mask in conds.items():
    r = {"条数": int(mask.sum())}
    for ef in (16, 64, 256, 1024):
        try: lab, ms = query(p, ef, filter=lambda i, m=mask: bool(m[i])); r[f"ef={ef}"] = [rec(lab, mask), round(ms, 2)]
        except RuntimeError: r[f"ef={ef}"] = "返回不足 10 条"
    t = time.perf_counter(); idx = np.flatnonzero(mask); _ = np.argpartition(-(Q @ X[idx].T), 9, axis=1)[:, :10]; r["子集精确毫秒"] = round((time.perf_counter() - t) / len(Q) * 1000, 3); out["filter"][name] = r
# ---- 金丝雀噪声 ----
base = query(hnsw(orders["随机"]), 64)[0]; ov = []
for s in range(8):
    lab = query(hnsw(rng.permutation(N), seed=s), 64)[0]; per = np.array([len(set(a) & set(b)) / 10 for a, b in zip(lab, base)]); ov.append([round(float(per[k:k + 20].mean()), 3) for k in range(0, 200, 20)])
a = np.array(ov); out["canary"] = {"20 条平均重合度的最小": float(a.min()), "P5": round(float(np.percentile(a, 5)), 3), "中位数": round(float(np.median(a)), 3), "低于 0.95 的比例": round(float((a < 0.95).mean()), 3), "按分数判定的召回": rec(base)}
# ---- 扇出 ----
g = np.random.default_rng(2); lat = g.lognormal(np.log(10), 0.5, (200_000, 64)); out["fanout"] = {str(n): {"P50": round(float(np.percentile(lat[:, :n].max(1), 50)), 1), "P95": round(float(np.percentile(lat[:, :n].max(1), 95)), 1), "P99": round(float(np.percentile(lat[:, :n].max(1), 99)), 1)} for n in (1, 4, 16, 64)}
Path("runs/index_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

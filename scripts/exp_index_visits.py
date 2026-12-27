"""图上过滤与删除标记的访问量：用过滤回调的调用次数计遍历中检查过的结点数。结果并入 runs/index_visits.json"""
import json
from pathlib import Path
import hnswlib
import numpy as np
X = np.load("runs/expanded/vectors.npy").astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True); N, D = X.shape
meta = [json.loads(l) for l in open("runs/expanded/meta.jsonl")]; rng = np.random.default_rng(1)
Qi = rng.choice(N, 200, replace=False); Q = X[Qi] + rng.normal(0, 0.02, (200, D)).astype(np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True); E = Q @ X.T
p = hnswlib.Index("ip", D); p.init_index(N, M=16, ef_construction=100); p.set_num_threads(1); o = rng.permutation(N); p.add_items(X[o], o); perm = rng.permutation(N)
prod = np.array([m["product"] for m in meta]); kind = np.array([m["kind"] for m in meta]); year = np.array([m["year"] for m in meta])
def run(mask, ef):
    cnt = [0]
    def f(i): cnt[0] += 1; return bool(mask[i])
    p.set_ef(ef); e = np.where(mask, E, -9); kth = np.sort(e, axis=1)[:, -10]
    lab, _ = p.knn_query(Q, 10, filter=f)
    return [round(float(np.mean([(e[i, l] >= kth[i] - 1e-6).sum() / 10 for i, l in enumerate(lab)])), 3), round(cnt[0] / len(Q))]
R = lambda n: np.isin(np.arange(N), perm[:n]); out = {"N": N}
for name, m in {"不过滤": np.ones(N, bool), "随机留 67%": R(int(.67 * N)), "随机留 25%": R(N // 4), "随机留 10%": R(N // 10), "随机留 5%": R(N // 20), "随机留 1%": R(N // 100), "单一型号（1%）": prod == "HY-K55B", "通告类（15%）": kind == "notice", "2026 年起（67%）": year >= 2026}.items():
    out[name] = {"条数": int(m.sum()), **{f"ef={ef}": run(m, ef) for ef in (16, 64, 256)}}
Path("runs/index_visits.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

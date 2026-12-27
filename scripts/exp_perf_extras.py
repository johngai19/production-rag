"""第 15 章补充实验：万级向量的存放精度与两级检索、排队与批处理模拟、对冲请求、分位数合成、成本敏感性。
用法：python scripts/exp_perf_extras.py --out runs/perf_extras.json"""
import argparse, json, math, random, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.evalset import load_evalset
from prag.ops.cost import CostModel, crossover_queries
from prag.ops.queueing import percentile, simulate_batching, simulate_hedge, simulate_queue

def precision():
    import faiss
    from sentence_transformers import SentenceTransformer
    X = np.load("runs/expanded/vectors.npy").astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    qs = load_evalset("data/eval.jsonl")
    Q = m.encode(["为这个句子生成表示以用于检索相关文章：" + q.q for q in qs], normalize_embeddings=True).astype(np.float32)
    n, d = X.shape; exact = X @ Q.T; order = np.argsort(-exact, axis=0, kind="stable")[:10].T
    kth = np.take_along_axis(exact.T, order[:, 9:10], 1)[:, 0]
    def recall(cands):                                   # 按分数判定：候选中得分不低于精确第 10 名的数量
        return float(np.mean([min(10, (exact[c, i] >= kth[i] - 1e-6).sum()) / 10 for i, c in enumerate(cands)]))
    out = {"n": n, "dim": d}
    def add(name, bytes_, score):
        def timed():
            t = []
            for _ in range(3):
                t0 = time.perf_counter(); s = score(); t.append((time.perf_counter() - t0) / len(Q) * 1000)
            return s, min(t)
        s, ms = timed()
        row = {"bytes": bytes_, "ms_per_query": round(ms, 3)}
        for c in (10, 20, 50, 100, 200, 500):
            idx = np.argpartition(-s, c - 1, axis=1)[:, :c]; row[f"R@10 c={c}"] = round(recall(idx), 3)
        out[name] = row
    add("fp32", 4 * d, lambda: Q @ X.T)
    H = X.astype(np.float16); add("fp16", 2 * d, lambda: (Q @ H.astype(np.float32).T))
    sc = np.abs(X).max(0) / 127; I8 = np.round(X / sc).astype(np.int8)
    add("int8", d, lambda: (Q * sc) @ I8.astype(np.float32).T)
    B = np.packbits(X > 0, axis=1); QB = np.packbits(Q > 0, axis=1); pop = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    add("二值", d // 8, lambda: -np.stack([pop[B ^ q].sum(1).astype(np.float32) for q in QB]))
    mean = X.mean(0); BC = np.packbits(X > mean, axis=1); QC = np.packbits(Q > mean, axis=1)
    add("二值（减均值）", d // 8, lambda: -np.stack([pop[BC ^ q].sum(1).astype(np.float32) for q in QC]))
    for M in (8, 32, 64):
        pq = faiss.ProductQuantizer(d, M, 8); pq.train(X); codes = pq.compute_codes(X); R = pq.decode(codes)
        add(f"乘积量化 {M} 子段", M, lambda R=R: Q @ R.T)
    return out

def queue():
    out = {}
    def svc(cv):                                          # 平均 1 秒的对数正态服务时间
        s2 = math.log(1 + cv * cv); return lambda g: g.lognormvariate(-s2 / 2, math.sqrt(s2))
    for c in (1, 4, 10):
        for rho in (0.5, 0.7, 0.8, 0.9, 0.95):
            r = simulate_queue(rho * c, svc(0.5), c, n=100_000); out[f"c={c} ρ={rho}"] = {k: round(v, 2) for k, v in r.items()}
    for cv in (0.1, 0.5, 1.0, 2.0):
        r = simulate_queue(0.8 * 4, svc(cv), 4, n=100_000); out[f"c=4 ρ=0.8 cv={cv}"] = {k: round(v, 2) for k, v in r.items()}
    for mq in (None, 40, 8, 4, 0):
        r = simulate_queue(1.1 * 4, svc(0.5), 4, n=40_000, max_queue=mq); out[f"过载 ρ=1.1 队列上限={mq}"] = {k: round(v, 2) for k, v in r.items()}
    return out

def batching():
    out = {}
    for rate in (5, 20, 40, 80, 160):
        for w in (0.0, 0.01, 0.05):
            r = simulate_batching(rate, w, 32, 0.020, 0.004); out[f"{rate}/s 窗口{int(w*1000)}ms"] = {k: round(v * (1000 if k[0] == 'p' else 1), 2) for k, v in r.items()}
        # 不拼批：每条单独 24 ms
        r = simulate_batching(rate, 0.0, 1, 0.020, 0.004, n=5000); out[f"{rate}/s 不拼批"] = {k: round(v * (1000 if k[0] == 'p' else 1), 2) for k, v in r.items()}
    return out

def hedge():
    # 95% 的请求中位数 1.2 s；5% 遇到抖动，额外增加 6 s 左右
    lat = lambda g: g.lognormvariate(math.log(1.2), 0.3) + (g.expovariate(1 / 6) if g.random() < 0.05 else 0)
    base = simulate_hedge(lat, None); out = {"不对冲": base}
    for name, a in (("P50", base["p50"]), ("P90", percentile([lat(random.Random(i)) for i in range(20000)], 90)), ("P95", base["p95"])):
        out[f"{name} 后对冲"] = {**simulate_hedge(lat, a), "after": a}
    return {k: {a: round(b, 3) for a, b in v.items()} for k, v in out.items()}

def quantiles():
    g = random.Random(3); n = 200_000
    med = {"嵌入": 0.12, "检索": 0.03, "重排": 0.35, "组装": 0.01, "生成": 1.8}; sig = {"嵌入": 0.4, "检索": 0.8, "重排": 0.3, "组装": 0.2, "生成": 0.5}
    out = {}
    for name, rho in (("各段独立", 0.0), ("共享负载", 0.6)):
        seg = {k: [] for k in med}; tot = []
        for _ in range(n):
            z = g.gauss(0, 1); s = 0
            for k in med:
                x = med[k] * math.exp(sig[k] * (math.sqrt(rho) * z + math.sqrt(1 - rho) * g.gauss(0, 1))); seg[k].append(x); s += x
            tot.append(s)
        out[name] = {"各段P95之和": round(sum(percentile(v, 95) for v in seg.values()), 3), "总时延P95": round(percentile(tot, 95), 3),
                     "各段中位数之和": round(sum(percentile(v, 50) for v in seg.values()), 3), "总时延中位数": round(percentile(tot, 50), 3)}
    return out

def cost():
    m = CostModel(); L = CostModel(in_price=0.0, out_price=0.0, fixed_monthly=260_000)
    hist = CostModel(history_tokens=1500, cached_ratio=0.25)
    return {"per_query": m.per_query(), "monthly": m.monthly(), "sens": m.sensitivity(), "crossover": crossover_queries(m, L),
            "with_history": hist.per_query(), "sens_hist": hist.sensitivity()}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/perf_extras.json"); a = ap.parse_args()
    res = {"precision": precision(), "queue": queue(), "batching": batching(), "hedge": hedge(), "quantiles": quantiles(), "cost": cost()}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False))

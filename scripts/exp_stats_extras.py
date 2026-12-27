"""第 11 章补充实验：区间覆盖率、配对检验的功效、交错实验的灵敏度、分层加权。用法：python scripts/exp_stats_extras.py"""
import json, math, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.metrics.interleave import credit, team_draft
from prag.metrics.intervals import bca_interval, coverage
from prag.metrics.stats import wilson
out = {}
def wald(k, n): p = k / n; h = 1.96 * math.sqrt(p * (1 - p) / n); return p - h, p + h
cache = {}
def pct(k, n):
    if (k, n) not in cache: r = np.random.default_rng(1).binomial(n, k / n, 4000) / n; cache[(k, n)] = (float(np.quantile(r, .025)), float(np.quantile(r, .975)))
    return cache[(k, n)]
bc = {}
def bca(k, n):
    if (k, n) not in bc: bc[(k, n)] = bca_interval([1] * k + [0] * (n - k), n=2000)
    return bc[(k, n)]
out["coverage"] = {f"n={n} p={p}": {"正态近似": round(coverage(wald, p, n), 3), "百分位自助": round(coverage(pct, p, n), 3), "BCa": round(coverage(bca, p, n), 3), "Wilson": round(coverage(wilson, p, n), 3)} for n in (30, 120) for p in (0.5, 0.725, 0.9, 0.97)}
x = [1] * 87 + [0] * 33; out["example"] = {"87/120": {"正态近似": wald(87, 120), "百分位": pct(87, 120), "BCa": bca(87, 120), "Wilson": wilson(87, 120)}, "29/30": {"正态近似": wald(29, 30), "百分位": pct(29, 30), "BCa": bca(29, 30), "Wilson": wilson(29, 30)}}
# ---- 功效：首位对错的配对数据，discordant 比例 c，净差 d ----
def sign_p(w, l):
    n, k = w + l, min(w, l); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
rng = np.random.default_rng(7); pw = {}
for n in (60, 120, 240, 480, 1000):
    for d in (0.02, 0.05, 0.10):
        for c in (0.15, 0.30):
            if d > c: continue
            R = rng.multinomial(n, [(c + d) / 2, (c - d) / 2, 1 - c], 3000); pw[f"n={n} 净差={d} 变化率={c}"] = round(float(np.mean([sign_p(int(a), int(b)) < 0.05 for a, b, _ in R])), 3)
out["power"] = pw
# 非配对比较的功效（两套不同问题各 n 条）
up = {}
for n in (120, 480, 1000):
    a = rng.binomial(n, .725, 4000) / n; b = rng.binomial(n, .825, 4000) / n; p = (a + b) / 2; z = np.abs(a - b) / np.sqrt(2 * p * (1 - p) / n); up[str(n)] = round(float((z > 1.96).mean()), 3)
out["unpaired_power_0.10"] = up
# ---- 交错与 A/B 的灵敏度 ----
r2 = random.Random(11)
def pair():
    """同一条查询上两套系统的排序：A 有 80% 把金标排第一，B 有 70%，其中 66% 是同一批查询。"""
    u = r2.random(); a1 = u < .80; b1 = u < .66 or .80 <= u < .84
    def mk(first): o = [f"x{i}" for i in range(5)]; o.insert(0 if first else r2.choice([1, 2]), "g"); return o[:5]
    return mk(a1), mk(b1)
def user(lst, keen):                                # keen：这位用户看到金标时采用它的概率，因人而异
    for d in lst:
        if r2.random() < (keen if d == "g" else 0.08): return [d]
    return []
sens = {}
for n in (200, 500, 1000, 3000, 10000):
    h = [0, 0, 0]; T = 200
    for _ in range(T):
        w = [0, 0]; l = [0, 0]; ab = [0, 0]
        for q in range(n):
            A, B = pair(); keen = r2.betavariate(1.5, 1.0); lst, team = team_draft(A, B, 5, r2); got = user(lst, keen)
            for k, c in enumerate((credit(team, got), credit(team, got, A, B))): w[k] += c > 0; l[k] += c < 0
            g = q % 2; ab[g] += user((A, B)[g][:1], keen) == ["g"]
        for k in (0, 1): h[k] += (w[k] - l[k]) / math.sqrt(max(1, w[k] + l[k])) > 1.96
        m = n // 2; p = sum(ab) / (2 * m); h[2] += (ab[0] - ab[1]) / m / math.sqrt(2 * p * (1 - p) / m) > 1.96
    sens[str(n)] = {"交错": h[0] / T, "交错，名次相同不计": h[1] / T, "分流对比": h[2] / T}
out["interleave"] = sens
Path("runs/stats_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

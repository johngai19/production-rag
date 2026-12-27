"""练习 18-8 的参考结果：三档突发速率下，公共队列对其他租户的影响（模拟）。"""
import json
from pathlib import Path

import numpy as np

from prag.ops.fairness import simulate_tenants

rates = {"甲": 0.4, **{f"租户{i}": 0.1 for i in range(1, 9)}}
out = {}
for b in (6.0, 3.5, 2.0):
    rs = [simulate_tenants(rates, 1.0, 3, "fifo", burst={"甲": (900, 1500, b)}, seed=s) for s in range(20)]
    out[str(b)] = {m: round(float(np.mean([r[k][m] for r in rs for k in r if k != "甲"])), 2) for m in ("p50", "p95")}
Path("runs/fairness_burst.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(out)

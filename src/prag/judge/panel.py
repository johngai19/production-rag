"""多裁判投票：裁判之间的错误相关时，投票能带来多少改善。"""

from __future__ import annotations

import random


def simulate_panel(sens: float, spec: float, n_judges: int, shared: float, good: float = 0.8, n: int = 40000, seed: int = 1) -> dict[str, float]:
    """shared：一条答案的判定由「共同原因」决定的概率，此时全部裁判给出相同结论；否则各自独立判断。
    返回多数票的灵敏度、特异度与总体一致率。"""
    rng = random.Random(seed)
    tp = tn = pos = neg = 0
    for _ in range(n):
        ok = rng.random() < good
        p = sens if ok else 1 - spec                     # 判为合格的概率
        if rng.random() < shared:
            votes = n_judges * (rng.random() < p)
        else:
            votes = sum(rng.random() < p for _ in range(n_judges))
        verdict = votes * 2 > n_judges
        pos += ok
        neg += not ok
        tp += ok and verdict
        tn += (not ok) and (not verdict)
    return {"灵敏度": tp / pos, "特异度": tn / neg, "一致率": (tp + tn) / n}

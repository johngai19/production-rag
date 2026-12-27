"""混合检索的逐层归因：由每一路候选、融合排序、最终上下文三层日志判断一条失败属于哪一层。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HybridTrace:
    qid: str
    routes: dict[str, list[str]]     # 路名 -> 该路候选（按名次）
    fused: list[str]
    context: list[str]


def attribute(t: HybridTrace, gold: set[str], top: int = 1) -> str:
    """返回 ok / recall / fusion / ranking / assembly。top 为判定「前列」的名次线。"""
    def rank(xs: list[str]) -> int | None:
        return next((i for i, d in enumerate(xs, 1) if d in gold), None)

    per_route = {r: rank(c) for r, c in t.routes.items()}
    if all(v is None for v in per_route.values()):
        return "recall"                                   # 任何一路都没有召回
    fused = rank(t.fused)
    if fused is None or fused > top:
        best = min(v for v in per_route.values() if v is not None)
        return "fusion" if best <= top else "ranking"     # 单路在前列、融合后掉出；或单路本来就不在前列
    return "ok" if gold & set(t.context) else "assembly"

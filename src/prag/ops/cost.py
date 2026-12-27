"""单次问答与月度成本模型。单价一律由调用方传入，模块不内置任何服务商的价格。"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CostModel:
    queries: float = 100_000          # 月问答量
    blocks: float = 5                 # 进入上下文的证据块数
    block_tokens: float = 420         # 每块词元
    fixed_tokens: float = 900         # 系统提示、规则、工具定义
    history_tokens: float = 0         # 多轮历史
    output_tokens: float = 120
    in_price: float = 1.0             # 每千输入词元的价格（任意货币单位）
    out_price: float = 3.0
    cached_ratio: float = 0.0         # 输入中按缓存价计费的比例
    cached_discount: float = 0.1      # 缓存价 / 原价
    rerank_price: float = 0.0         # 每次重排
    retry_rate: float = 0.0           # 整次重试的比例
    fixed_monthly: float = 0.0        # 摊销、运维等固定成本

    def per_query(self) -> dict[str, float]:
        tokens_in = self.fixed_tokens + self.history_tokens + self.blocks * self.block_tokens
        unit_in = self.in_price * (1 - self.cached_ratio * (1 - self.cached_discount)) / 1000
        k = 1 + self.retry_rate
        return {"input": k * tokens_in * unit_in, "output": k * self.output_tokens * self.out_price / 1000,
                "rerank": k * self.rerank_price}

    def monthly(self) -> float:
        return self.queries * sum(self.per_query().values()) + self.fixed_monthly

    def sensitivity(self, change: float = 0.2) -> list[tuple[str, float]]:
        """每个参数单独上调 change，月成本的相对变化，按影响从大到小排列。"""
        base, out = self.monthly(), []
        for f in self.__dataclass_fields__:
            v = getattr(self, f)
            if v:
                out.append((f, replace(self, **{f: v * (1 + change)}).monthly() / base - 1))
        return sorted(out, key=lambda x: -abs(x[1]))


def crossover_queries(cloud: CostModel, local: CostModel) -> float | None:
    """两种方案月成本相等时的问答量；单次成本较低的一方固定成本也较低时没有交叉点。"""
    dv = sum(cloud.per_query().values()) - sum(local.per_query().values())
    df = local.fixed_monthly - cloud.fixed_monthly
    return df / dv if dv * df > 0 else None

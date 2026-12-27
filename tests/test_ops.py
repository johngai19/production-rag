import math, random
import pytest
from prag.ops.cost import CostModel, crossover_queries
from prag.ops.queueing import simulate_batching, simulate_hedge, simulate_queue
from prag.ops.slo import budget_used, burn_rate, should_page


def test_cost_scales_with_blocks_and_cache():
    m = CostModel(queries=1, blocks=0, fixed_tokens=1000, output_tokens=0)
    assert m.monthly() == pytest.approx(1.0)
    assert CostModel(queries=1, blocks=0, fixed_tokens=1000, output_tokens=0, cached_ratio=1.0).monthly() == pytest.approx(0.1)


def test_crossover():
    cloud, local = CostModel(), CostModel(in_price=0, out_price=0, fixed_monthly=1000)
    q = crossover_queries(cloud, local)
    from dataclasses import replace
    assert replace(cloud, queries=q).monthly() == pytest.approx(replace(local, queries=q).monthly())
    assert crossover_queries(CostModel(fixed_monthly=2000), local) is None


def test_mm1_matches_theory():
    r = simulate_queue(0.5, lambda g: g.expovariate(1.0), 1, n=200_000)
    assert r["p50"] == pytest.approx(math.log(2) / 0.5, rel=0.05)      # M/M/1 响应时间服从参数 μ-λ 的指数分布
    assert r["util"] == pytest.approx(0.5, abs=0.02)


def test_bounded_queue_rejects():
    assert simulate_queue(2.0, lambda g: 1.0, 1, n=5000, max_queue=2)["rejected"] > 0.4


def test_batching_and_hedge():
    a = simulate_batching(50, 0.0, 32, 0.02, 0.001); b = simulate_batching(50, 0.05, 32, 0.02, 0.001)
    assert b["batch"] > a["batch"]
    slow = lambda g: 5.0 if g.random() < 0.05 else 1.0
    assert simulate_hedge(slow, 1.5)["p99"] < simulate_hedge(slow, None)["p99"]


def test_burn():
    assert burn_rate(5, 1000, 0.995) == pytest.approx(1.0)
    assert budget_used(14.4, 1) == pytest.approx(0.02)
    assert should_page((80, 1000), (10, 100), 0.995, 14.4) and not should_page((80, 1000), (0, 100), 0.995, 14.4)

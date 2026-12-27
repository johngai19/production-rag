from prag.ops.fairness import TokenBucket, simulate_tenants


def test_bucket():
    b = TokenBucket(1.0, 3); assert [b.allow(0.0) for _ in range(4)] == [True, True, True, False] and b.allow(1.01) and not b.allow(1.02)


def test_round_robin_protects_small_tenant():
    r = {"大": 0.5, "小": 0.1}; b = {"大": (600, 1200, 6.0)}
    f, rr = simulate_tenants(r, 1.0, 2, "fifo", burst=b), simulate_tenants(r, 1.0, 2, "rr", burst=b)
    assert rr["小"]["p95"] < f["小"]["p95"] / 5

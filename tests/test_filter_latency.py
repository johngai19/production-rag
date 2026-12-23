import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "eval_filter_latency", Path(__file__).resolve().parents[1] / "scripts/eval_filter_latency.py")
efl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(efl)


def test_pct_and_summarize():
    xs = [i / 1000 for i in range(1, 101)]  # 1..100 ms
    assert efl.pct(xs, 0.95) == 0.095
    s = efl.summarize(xs)
    assert s["n"] == 100 and s["p50_ms"] == 50.5 and s["p95_ms"] == 95.0


def test_post_filter_does_not_backfill():
    mask = np.array([True, False, True, False, False])
    keep = lambda j: bool(mask[j])  # noqa: E731
    assert efl.post_filter([1, 3, 4, 0, 2, -1], keep, k=10) == [0, 2]
    assert efl.post_filter([0, 2], keep, k=1) == [0]


def test_subset_exact_matches_bruteforce():
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(200, 8)).astype(np.float32)
    rows = np.flatnonzero(np.arange(200) % 7 == 0)
    q = rng.normal(size=8).astype(np.float32)
    got = efl.subset_exact(q, vecs[rows], rows, k=5)
    want = sorted(rows, key=lambda j: -float(vecs[j] @ q))[:5]
    assert got == [int(j) for j in want]
    assert len(efl.subset_exact(q, vecs[rows[:3]], rows[:3], k=10)) == 3


def test_recall_and_load_sampler():
    assert efl.recall(["a", "b"], ["b", "c"]) == 0.5
    with efl.LoadSampler(interval=0.01) as s:
        pass
    assert s.stats()["n_samples"] >= 1

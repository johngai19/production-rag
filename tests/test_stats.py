from prag.metrics.stats import (wilson, paired_bootstrap, cohen_kappa, two_proportion_sample_size,
                                average_precision, familywise_error, binomial_halfwidth)
from prag.metrics import ndcg_at_k


def test_wilson_bounds_and_perfect_score():
    lo, hi = wilson(120, 120)
    assert hi == 1.0 and 0.96 < lo < 0.97


def test_paired_bootstrap_detects_shift():
    a = [1] * 90 + [0] * 30
    b = [1] * 60 + [0] * 60
    r = paired_bootstrap(a, b, n=2000)
    assert r["significant"] and r["mean_diff"] == 0.25


def test_kappa_and_sizes():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert familywise_error(12) == 0.4596
    assert two_proportion_sample_size(0.20, 0.18) > 5000
    assert binomial_halfwidth(0.75, 120) == 0.0775


def test_ap_and_ndcg():
    assert abs(average_precision([False, True, False, False, True], 2) - 0.45) < 1e-9
    assert round(ndcg_at_k([1, 2, 0], [2, 1, 0], 3), 4) < 1.0

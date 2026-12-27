import random
import numpy as np
from prag.metrics.interleave import credit, team_draft
from prag.metrics.intervals import bca_interval, coverage
from prag.metrics.stats import wilson


def test_bca():
    x = [1] * 87 + [0] * 33
    lo, hi = bca_interval(x); w = wilson(87, 120)
    assert abs(lo - w[0]) < 0.03 and abs(hi - w[1]) < 0.03 and bca_interval([1] * 10) == (1.0, 1.0)


def test_coverage():
    assert coverage(lambda k, n: (0.0, 1.0), 0.3, 20) > 0.999999 and coverage(lambda k, n: (k / n, k / n), 0.3, 20) < 0.2


def test_team_draft_fair():
    rng = random.Random(0); a = list("abcdef"); b = list("bacdef"); wins = 0
    for _ in range(4000):
        out, team = team_draft(a, b, 4, rng); assert len(out) == 4 == len(set(out)); wins += credit(team, ["c"])
    assert abs(wins) < 250                                  # 两边都把 c 排在第三，长期应无偏

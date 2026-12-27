import pytest
from prag.judge.correction import corrected_interval, rogan_gladen
from prag.judge.experiment import peeking_false_positive, srm_p_value


def test_correction():
    true, se, sp = 0.8, 0.95, 0.7
    assert rogan_gladen(true * se + (1 - true) * (1 - sp), se, sp) == pytest.approx(true)
    with pytest.raises(ValueError): rogan_gladen(0.5, 0.5, 0.5)
    p, lo, hi = corrected_interval(410, 500, 57, 60, 28, 40); assert lo < p < hi


def test_experiment():
    assert srm_p_value(5000, 5000) == pytest.approx(1.0) and srm_p_value(5200, 4800) < 0.001
    assert abs(peeking_false_positive(1, 5000) - 0.05) < 0.02 < peeking_false_positive(10, 5000) - 0.05

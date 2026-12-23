import numpy as np

from prag.embedding.checks import check_batch


def _unit(n, d, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_good_batch_passes():
    assert check_batch(_unit(50, 8), 50, 8).ok


def test_shape_zero_norm_and_duplicates():
    v = _unit(10, 8)
    assert not check_batch(v, 11, 8).ok
    v2 = v.copy(); v2[3] = 0
    r = check_batch(v2, 10, 8)
    assert not r.ok and "零向量" in r.errors[0]
    r = check_batch(v * 2, 10, 8)
    assert not r.ok and "范数" in r.errors[0]
    v3 = v.copy(); v3[5] = v3[4]
    assert check_batch(v3, 10, 8).warnings

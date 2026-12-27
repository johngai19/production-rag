import numpy as np
from prag.rerank.calibrate import IsotonicCalibrator, expected_calibration_error
from prag.rerank.diversity import mmr
from prag.rerank.listwise import listwise_rerank, parse_permutation


def test_parse_permutation():
    assert parse_permutation("[2] > [1] > [3]", 3) == ([1, 0, 2], True)
    assert parse_permutation("[3] > [3] > [9]", 3) == ([2, 0, 1], False)
    assert parse_permutation("无法判断", 2) == ([0, 1], False)


def test_listwise_moves_best_to_front():
    def llm(p):                                   # 含「金标」的段排在最前
        blocks = p.split("\n\n")[2:-1]
        ids = [i + 1 for i in range(len(blocks))]
        ids.sort(key=lambda i: "金标" not in blocks[i - 1])
        return " > ".join(f"[{i}]" for i in ids)
    cands = [(f"d{i}", "金标" if i == 9 else "其他") for i in range(10)]
    order, st = listwise_rerank("q", cands, llm, window=4, step=2)
    assert order[0] == "d9" and sorted(order) == sorted(c for c, _ in cands) and st["invalid"] == 0


def test_mmr_penalizes_duplicates():
    q = np.array([1.0, 0.0]); a = np.array([0.99, 0.141]); a /= np.linalg.norm(a); b = np.array([0.8, -0.6])
    docs = np.stack([a, a, b])
    assert mmr(q, docs, 2, lam=1.0) == [0, 1] and mmr(q, docs, 2, lam=0.5) == [0, 2]


def test_isotonic_monotone():
    c = IsotonicCalibrator().fit([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1])
    ps = [c(x) for x in (0.1, 0.2, 0.3, 0.4)]
    assert ps == sorted(ps) and ps[0] == 0 and ps[1] == ps[2] == 0.5
    assert expected_calibration_error([1.0, 0.0], [1, 0]) == 0

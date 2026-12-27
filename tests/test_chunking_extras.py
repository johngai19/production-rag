import pytest
from prag.chunking.impact import cut_probability, reembed_ratio
from prag.chunking.splitters import split_fixed
from prag.chunking.tables import split_table
T = "| 部件 | 扭矩 |\n|---|---|\n" + "\n".join(f"| 件{i} | {i} N·m |" for i in range(10))


def test_split_table():
    a = split_table(T, "标题", 4); assert len(a) == 3 and all("| 部件 | 扭矩 |" in x and x.startswith("标题") for x in a)
    b = split_table(T, "标题", 4, repeat_header=False); assert "部件" not in b[1]
    with pytest.raises(ValueError): split_table("没有表格", "t")


def test_cut_probability_matches_enumeration():
    text = "甲" * 5000
    for size, ov, L in ((200, 0, 60), (200, 40, 60), (400, 80, 120)):
        spans = split_fixed(text, size, ov, min_tail=0)
        bad = sum(not any(a <= s and s + L <= b for a, b in spans) for s in range(0, 4000)) / 4000
        assert bad == pytest.approx(cut_probability(L, size, ov), abs=0.02)


def test_reembed():
    old = "".join(chr(0x4E00 + i) for i in range(1000))
    assert reembed_ratio(old, old, lambda t: split_fixed(t, 100)) == (0, 10)
    assert reembed_ratio(old, "新" + old, lambda t: split_fixed(t, 100))[0] >= 10

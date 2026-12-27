import pytest
from prag.parsing.boilerplate import find_running_lines, strip_running_lines
from prag.parsing.columns import reading_order
from prag.parsing.lineage import Lineage
from prag.parsing.normalize_meta import normalize_date, normalize_version
from prag.parsing.tables import Fragment, fill_down, flatten_header, merge_fragments


def test_running_lines_keep_body_clause():
    pages = [[(0.03, "衡岳重工 内部资料"), (0.5, "拆检前确认主电源断开。"), (0.97, f"第 {i} 页")] for i in range(1, 6)]
    keys = find_running_lines(pages)
    assert len(keys) == 2 and strip_running_lines(pages, keys) == [["拆检前确认主电源断开。"]] * 5
    assert find_running_lines(pages[:2]) == set()


def test_reading_order_two_columns():
    L = [(50, 100 + 15 * i, 280, 112 + 15 * i, f"左{i}") for i in range(4)]
    R = [(310, 100 + 15 * i, 540, 112 + 15 * i, f"右{i}") for i in range(4)]
    title = [(50, 60, 540, 80, "标题")]
    mixed = title + [x for p in zip(L, R) for x in p]
    assert reading_order(mixed, 595) == ["标题"] + [f"左{i}" for i in range(4)] + [f"右{i}" for i in range(4)]


def test_tables():
    h = ["型号", "部位", "扭矩"]
    a = Fragment(1, [h, ["HY-B350", "地脚", "120"]]); b = Fragment(2, [h, ["", "端盖", "40"]]); c = Fragment(3, [["型号", "事项", "周期"], ["HY-B350", "润滑", "4000"]])
    t, why = merge_fragments([a, b, c])
    assert [len(x) for x in t] == [3, 2] and "表头不同" in why[2]
    assert fill_down(t[0], [0])[2][0] == "HY-B350"
    with pytest.raises(ValueError): fill_down([h, ["", "端盖", "40"]], [0])
    assert flatten_header([["型号", "扭矩", ""], ["", "干态", "涂油"]]) == ["型号", "扭矩/干态", "扭矩/涂油"]


def test_meta():
    assert normalize_date("２０２５年３月１日") == ("2025-03-01", "ok") and normalize_date("20260115")[0] == "2026-01-15"
    assert normalize_date("2025-02-30") == (None, "日期不存在") and normalize_date("03/04/25") == (None, "年月日次序不明") and normalize_date("2025年3月") == (None, "只有年月")
    assert normalize_version("v2.1") == ("V2.1", "ok") and normalize_version("第3版") == ("V3.0", "补零") and normalize_version("试行") == (None, "无法识别")


def test_lineage():
    g = Lineage(); g.add("parsed:A", "file:a.pdf", "p"); g.add("chunk:A#1", "parsed:A", "c"); g.add("answer:1", "chunk:A#1", "g")
    assert [e.parent for e in g.trace("answer:1")] == ["chunk:A#1", "parsed:A", "file:a.pdf"]
    assert g.affected("file:a.pdf", "answer:") == ["answer:1"]

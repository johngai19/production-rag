from fractions import Fraction
from prag.generation import FactBlock, detect_conflicts
from prag.generation.conflict_policy import render, resolve_for_question
from prag.generation.stream_check import StreamGuard
from prag.generation.units import quantities, same_quantity, supported


def test_units():
    assert quantities("95N·m，95 Nm，９５ 牛米") == [(Fraction(95), "N·m")] * 3
    assert same_quantity((Fraction(8), "bar"), (Fraction(4, 5), "MPa")) and not same_quantity((Fraction(95), "N·m"), (Fraction(95), "mm"))
    assert supported("压力 8 bar，间隔 90 分钟", "压力 0.8 MPa，间隔 2 小时") == [("8 bar", True), ("90 分钟", False)]


def test_stream_guard():
    ev = ["HY-B350 的法兰螺栓紧固扭矩调整为 95 N·m。"]
    toks = list("HY-B350 的法兰螺栓紧固扭矩为 95 N·m。[E1]地脚螺栓为 120 N·m[E1]。请按对角顺序拧紧。")
    g = StreamGuard(ev); out = "".join(g(toks))
    assert "95 N·m。[E1]" in out and "120" not in out and "对角" in out and g.withheld[0][1] == "unsupported"


def test_requested_version():
    k = "HY-D200|润滑油更换"
    a = FactBlock("E1", k, "6000 小时", "manual", "V2.1", "2025-03-01"); b = FactBlock("E2", k, "5000 小时", "manual", "V3.0", "2026-01-15")
    c = detect_conflicts([a, b])[0]
    r = resolve_for_question(c, "按 V2.1 版手册，周期是多少", "2026-12-23")
    assert r["chosen"] is a and r["current"] is b and "现行要求为 5000" in render(r, "更换周期")
    assert resolve_for_question(c, "周期是多少", "2026-12-23")["chosen"] is b
    assert "没有 V1.0" in resolve_for_question(c, "按 V1.0 版", "2026-12-23")["note"]

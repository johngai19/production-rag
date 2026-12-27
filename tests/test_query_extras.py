import time
from prag.query.budget import QueryProcessor, Step
from prag.query.conditions import extract_conditions


def test_conditions():
    c = extract_conditions("2026 年 1 月 15 日之后生效的通告里，不含 V2.1，扭矩不低于 95 N·m 的有哪些")
    assert c.valid_from == "2026-01-15" and c.exclude == ["V2.1"] and c.numbers == [("≥", 95.0, "N·m")]
    assert extract_conditions("2025 年 6 月时的更换周期").valid_at == "2025-06-01"
    assert extract_conditions("粉尘浓度高于 0.5 mg/m³ 时").numbers == [(">", 0.5, "mg/m³")]
    assert extract_conditions("HY-D200 的更换周期").numbers == []


def test_processor_fail_open_and_cache():
    calls = []
    def slow(q): time.sleep(0.5); return "慢"
    def bad(q): raise ValueError
    def ok(q): calls.append(q); return "好"
    p = QueryProcessor([Step("ok", ok, lambda q: True, 0.2, "v1"), Step("slow", slow, lambda q: True, 0.05, "v1"), Step("bad", bad, lambda q: True, 0.2, "v1"), Step("skip", ok, lambda q: False, 0.2, "v1")], 0.3)
    r, log = p("问题"); st = {x["step"]: x["status"] for x in log}
    assert r == {"ok": "好"} and st == {"ok": "ok", "slow": "timeout", "bad": "error:ValueError", "skip": "not_triggered"}
    r2, log2 = p(" 问题 "); assert r2["ok"] == "好" and len(calls) == 1

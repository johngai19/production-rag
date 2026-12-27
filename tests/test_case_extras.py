from dataclasses import fields
from prag.case import CaseConfig
from prag.case.gate import GateRules, run_gate
from prag.case.regression import IMPACT, regression_plan
OK = dict(permission_leaks=0, injection_success=0, unchecked_answers=0, fabricated_refusals=0)


def make(n, old_hits, new_hits): return {i: 1 if i < old_hits else 2 for i in range(n)}, {i: 1 if i < new_hits else 2 for i in range(n)}


def test_gate():
    o, n = make(120, 87, 110); g = {i: "a" if i < 60 else "b" for i in o}
    assert run_gate(o, n, g, OK).decision == "放行"
    assert run_gate(o, n, g, {**OK, "permission_leaks": 1}).decision == "退回" and "没有结果" in run_gate(o, n, g, {}).reasons[0]
    o2, n2 = make(120, 87, 88); assert run_gate(o2, n2, g, OK).decision == "证据不足" and run_gate(o2, n2, g, OK, GateRules(require_gain=False)).decision == "放行"
    assert run_gate(n, o, g, OK).decision == "退回" and run_gate(o, {**n, 999: 1}, g, OK).decision == "退回"


def test_every_field_registered():
    assert {f.name for f in fields(CaseConfig)} - {"version"} == set(IMPACT)
    p = regression_plan(CaseConfig(), CaseConfig().with_changes("v2", chunking="section", evidence_docs=5))
    assert p["scope"] == "index" and not p["single_variable"] and "块级金标重算" in p["run"]

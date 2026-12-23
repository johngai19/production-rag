from prag.generation import (check_answer, locate, classify_value, validate_structured, FactBlock,
                             detect_conflicts, resolve, should_refuse, RetrievalSignal, entities)

CTX = ["HY-D200 驱动电机维护手册 第1节 润滑油更换\n润滑油更换的周期为每 6000 小时 一次。若设备运行环境粉尘浓度高于 0.5 mg/m³，周期缩短为标准值的三分之二。",
       "关于 HY-B350 法兰螺栓紧固扭矩的服务通告\nHY-B350 的法兰螺栓紧固扭矩调整为 95 N·m。"]


def test_entities_skip_citation_and_list_numbers():
    assert "6000小时" in entities("1. 周期为 6000 小时 [E1]")
    assert "1" not in entities("周期为 6000 小时 [E1]")


def test_check_answer_statuses():
    r = check_answer("HY-D200 的润滑油更换周期为 6000 小时 [E1]。HY-B350 法兰螺栓为 150 N·m [E2]。说明完毕。", CTX)
    assert [s["status"] for s in r["sentences"]] == ["supported", "unsupported"]
    assert check_answer("周期为 6000 小时 [E9]。", CTX)["ids_valid"] is False


def test_locate_and_derived():
    assert locate("周期为 6000 小时", CTX[0]).startswith("润滑油更换的周期为每 6000 小时")
    sent = "粉尘环境下周期为 4000 小时（派生值，算式：6000 小时 × 2/3，依据 [E1]）"
    assert classify_value("4000 小时", sent, CTX[0]) == "派生值"
    assert classify_value("4000 小时", "周期为 4000 小时", CTX[0]) == "无出处值"
    assert classify_value("6000 小时", "周期为 6000 小时", CTX[0]) == "原文值"


def test_structured_layers():
    ctx = {"E1": CTX[0], "E2": CTX[1]}
    ok, errs = validate_structured('{"conclusion": "每 6000 小时更换一次", "evidence_ids": ["E1"], "conditions": "", "uncovered": ""}', ctx)
    assert errs == []
    _, errs = validate_structured('{"answer": "x"}', ctx)
    assert "missing:conclusion" in errs and "extra:answer" in errs
    _, errs = validate_structured('{"conclusion": "8000 小时", "evidence_ids": ["E1"], "conditions": "", "uncovered": ""}', ctx)
    assert errs == ["unsupported:8000小时"]


def test_conflicts_reference_date():
    blocks = [FactBlock("E1", "HY-K110|端盖螺栓", "50 N·m", "manual", "V3.0", "2026-01-15"),
              FactBlock("E2", "HY-K110|端盖螺栓", "55 N·m", "notice", "V1.0", "2026-03-01"),
              FactBlock("E3", "HY-K110|端盖螺栓", "65 N·m", "notice", "V1.0", "2027-06-01")]
    c = detect_conflicts(blocks)[0]
    r = resolve(c, "2026-12-23")
    assert r["mode"] == "select" and r["chosen"].eid == "E2" and r["pending"][0].eid == "E3"


def test_refusal_signal():
    assert should_refuse(RetrievalSignal(5, 0.2), 0.4) == (True, "score_below_threshold")
    assert should_refuse(RetrievalSignal(5, 0.6), 0.4) == (False, "")


def test_pipeline_refuses_and_answers():
    from pathlib import Path
    from prag.corpus import load_corpus
    from prag.generation.pipeline import answer_with_constraints
    docs = {d.doc_id: d for d in load_corpus(Path(__file__).resolve().parents[1] / "data/corpus")}
    sig_low = RetrievalSignal(3, 0.05)
    r = answer_with_constraints("HY-K65 的润滑油更换周期是多少？", [docs["MAN-001"]], sig_low, 0.1, lambda p: "", "2026-12-23")
    assert r.status == "refused"
    good = '{"conclusion": "每 6000 小时更换一次", "evidence_ids": ["E1"], "conditions": "", "uncovered": ""}'
    r = answer_with_constraints("HY-D200 的润滑油更换周期是多少？", [docs["MAN-103"], docs["MAN-097"]],
                                RetrievalSignal(2, 0.5), 0.1, lambda p: good, "2026-12-23")
    assert r.status == "answered" and r.conflicts == []
    calls = iter(["随便说说", good])
    r = answer_with_constraints("HY-D200 的润滑油更换周期是多少？", [docs["MAN-103"]], RetrievalSignal(1, 0.5), 0.1,
                                lambda p: next(calls), "2026-12-23")
    assert r.status == "answered" and r.retried


def test_leading_decimal_not_list_number_and_value_boundary():
    from prag.generation.citations import sentences
    from prag.generation.derived import classify_value
    assert sentences("0.5 mg/m³ 以上时周期缩短。")[0].startswith("0.5")
    assert sentences("1. 停机。")[0] == "停机"
    assert classify_value("2000 小时", "周期为 2000 小时。", "周期为每 12000 小时 一次。") == "无出处值"
    assert classify_value("333 小时", "约 333 小时（派生值，算式：500 小时 × 2/3，依据 [E1]）",
                          "每 500 小时 一次。粉尘浓度高时周期缩短为标准值的三分之二。") == "派生值"


def test_citation_after_period_belongs_to_previous_sentence():
    from prag.generation.citations import check_answer, sentences
    assert sentences("周期为 40 N·m。 [E1]\n其他。") == ["周期为 40 N·m[E1]", "其他"]
    r = check_answer("扭矩应为 40 N·m。 [E1]", ["HY-K75 的端盖螺栓紧固扭矩调整为 40 N·m。"])
    assert [x["status"] for x in r["sentences"]] == ["supported"]


def test_pipeline_drops_pending_and_superseded_before_generation():
    from prag.corpus import load_corpus
    from prag.generation.pipeline import answer_with_constraints
    from prag.generation.refusal import RetrievalSignal
    docs = {d.doc_id: d for d in load_corpus("data/corpus")}
    import copy
    future = copy.deepcopy(docs["NOT-006"])
    future.doc_id, future.effective = "NOT-X", "2027-06-01"
    future.text = future.text.replace("65 N·m", "75 N·m")
    seen = {}

    def fake_llm(prompt):
        seen["prompt"] = prompt
        return '{"conclusion": "65 N·m", "evidence_ids": ["E1"], "conditions": "", "uncovered": ""}'
    sig = RetrievalSignal(candidates=2, filtered_empty=False, max_score=0.9)
    r = answer_with_constraints("HY-K110 的端盖螺栓紧固扭矩应为多少？", [docs["NOT-006"], future], sig, 0.3, fake_llm, "2026-12-23")
    assert "NOT-X" not in seen["prompt"] and r.status == "answered"


def test_structured_accepts_checked_derived_value():
    from prag.generation import validate_structured
    ctx = {"E1": "润滑油更换的周期为每 6000 小时 一次。若粉尘浓度高于 0.5 mg/m³，周期缩短为标准值的三分之二。"}
    out = '{"conclusion": "4000 小时（派生值，算式：6000 小时 × 2/3，依据 [E1]）", "evidence_ids": ["E1"], "conditions": "粉尘浓度高于 0.5 mg/m³", "uncovered": ""}'
    assert validate_structured(out, ctx)[1] == []

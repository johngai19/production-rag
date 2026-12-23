import pytest

from prag.query import (EXTRACT_PROMPT, extract_by_rule, extract_by_llm, validate, build_filter, route,
                        keeps_identifiers, merge_interleave, rewrite, decompose)


def test_extract_prompt_formats_without_keyerror():
    text = EXTRACT_PROMPT.format(q="按 V2.1 版手册，HY-D200 的润滑油更换周期是多少？")
    assert '{"product": 型号或 null' in text and "HY-D200" in text


def test_old_prompt_raises_keyerror():
    old = '只输出 JSON：\n{"product": 型号或 null}\n问题：{q}'
    with pytest.raises(KeyError):
        old.format(q="x")


def test_rule_and_validation():
    q = "按 V2.1 版手册，HY-D200 的润滑油更换周期是多少？"
    f = extract_by_rule(q)
    assert f == {"product": "HY-D200", "version": "V2.1", "type": "manual"}
    # 模型凭常识补出的版本号不在原问题中，校验时丢弃
    llm_fields = extract_by_llm("HY-D200 的润滑油更换周期是多少？",
                                lambda p: '好的：{"product": "HY-D200", "version": "V3.0", "type": "manual"}')
    v = validate(llm_fields, {"HY-D200"}, "HY-D200 的润滑油更换周期是多少？")
    assert v["version"] is None and v["product"] == "HY-D200"
    assert build_filter(f) == {"model": "HY-D200", "version": "V2.1", "doc_type": "manual"}
    assert route("HY-K55 报故障码 EK04 应如何处理？", {}) == "lexical"


def test_generated_text_checks():
    assert not keeps_identifiers("HY-K55 报 EK04", "空压机油压低怎么处理")
    assert rewrite("HY-K75 的滤芯多久换一次？", lambda p: "改写如下：\n**“HY-K75 滤芯的更换周期是多少？”**") \
        == "HY-K75 滤芯的更换周期是多少？"
    assert rewrite("HY-K75 的滤芯多久换一次？", lambda p: "滤芯的更换周期是多少？") is None
    assert decompose("HY-K75 与 HY-K110 的润滑油周期分别是多少？",
                     lambda p: "HY-K75 的润滑油更换周期是多少？\nHY-K110 的润滑油更换周期是多少？") == \
        ["HY-K75 的润滑油更换周期是多少？", "HY-K110 的润滑油更换周期是多少？"]
    assert merge_interleave([["a", "b"], ["c", "a"]], 3) == ["a", "c", "b"]


def test_session_conditions_inherit_and_clear():
    from prag.query import SessionConditions
    s = SessionConditions()
    assert s.update("按 V2.1 版手册，HY-D200 的润滑油更换周期是多少？")["version"] == "V2.1"
    r = s.update("它的冷却液多久换一次？")
    assert (r["product"], r["version"], r["inherited"]) == ("HY-D200", "V2.1", ["product", "version"])
    r = s.update("HY-K75 呢？")
    assert (r["product"], r["version"]) == ("HY-K75", None)


def test_decompose_drops_restatement():
    out = "1. HY-K55 空气滤芯清洁周期是什么？\n2. HY-D132 空气滤芯清洁周期是什么？\n3. HY-K55 与 HY-D132 的空气滤芯清洁周期分别是多少？"
    subs = decompose("HY-K55 与 HY-D132 的空气滤芯清洁周期分别是多少？", lambda p: out)
    assert subs == ["HY-K55 空气滤芯清洁周期是什么？", "HY-D132 空气滤芯清洁周期是什么？"]

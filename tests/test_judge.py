import pytest

from prag.judge import JUDGE_PROMPT, parse_verdict, rule_correct, sample_size_proportion, finite_population


def test_judge_prompt_formats():
    t = JUDGE_PROMPT.format(evidence="e", question="q", reference="r", answer="a")
    assert '{"faithful": true 或 false' in t


def test_parse_and_rule():
    assert parse_verdict('结果：{"faithful": true, "correct": false}') == {"faithful": True, "correct": False}
    assert parse_verdict("无法判断") is None
    assert rule_correct("周期为每 6000 小时一次。", "6000 小时")


def test_sample_sizes():
    assert sample_size_proportion() == 385
    assert finite_population(385, 1000) == 279

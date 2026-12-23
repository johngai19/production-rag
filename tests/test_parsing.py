import datetime as dt
from pathlib import Path

import pytest

from prag.corpus import load_corpus
from prag.parsing import check_extraction, row_fidelity, char_error_rate, extract_text_layer, EmptyTextLayerError
from prag.parsing.metadata import build_meta, check_meta, load_access_policy
from prag.parsing.office import render_rows, fill_merged_down, IncompleteRowError
from prag.parsing.pdf_text import normalize_text
from prag.parsing.ocr import correct_terms
from prag.parsing.render import render_pdf, render_scanned

ROOT = Path(__file__).resolve().parents[1]


def test_probe_recall_counts_each_kind():
    original = "HY-K55 的润滑油更换周期为每 2000 小时 一次，见 MAN-001。"
    r = check_extraction("MAN-001", original, "HY-K55 周期 2000 小时")
    assert r["probe_recall"] == {"value": 1.0, "doc_id": 0.0, "model": 1.0}
    assert r["ok"] is False


def test_row_fidelity_requires_same_row():
    rows = [("地脚螺栓", "紧固扭矩", "80 N·m"), ("端盖螺栓", "紧固扭矩", "180 N·m")]
    flat = "部件\n紧固扭矩\n地脚螺栓\n80 N·m\n端盖螺栓\n180 N·m"
    one_line = "部件 紧固扭矩 地脚螺栓 80 N·m 端盖螺栓 180 N·m"
    table = "| 部件 | 紧固扭矩 |\n|---|---|\n| 地脚螺栓 | 80 N·m |\n| 端盖螺栓 | 18 N·m |"
    sentences = "地脚螺栓的紧固扭矩为 80 N·m\n端盖螺栓的紧固扭矩为 180 N·m"
    assert row_fidelity(rows, flat) == 0.0
    assert row_fidelity(rows, one_line) == 0.0
    assert row_fidelity(rows, table) == 0.5
    assert row_fidelity(rows, sentences) == 1.0


def test_cer_zero_for_identical_after_space_norm():
    assert char_error_rate("周期 2000 小时", "周期2000小时") == 0.0


def test_normalize_text_dashes_and_nbsp():
    assert normalize_text("HY‑K75 空压机") == "HY-K75 空压机"


def test_render_rows_rejects_missing_but_accepts_zero():
    rows = fill_merged_down([{"product": "HY-B350", "part": "端盖螺栓", "value": "40 N·m"},
                             {"product": None, "part": "调整垫片", "value": 0}], ["product"])
    out = render_rows(rows, "{product} 的{part}紧固扭矩为 {value}", ["product", "part", "value"])
    assert out[1] == "HY-B350 的调整垫片紧固扭矩为 0"
    with pytest.raises(IncompleteRowError):
        render_rows([{"product": "HY-B350", "part": "", "value": "1"}], "{product}{part}{value}",
                    ["product", "part", "value"])


def test_correct_terms_only_unique_neighbor():
    fixed, log = correct_terms("HY-K7S 报 EK0l", ["HY-K75", "HY-K55", "EK01", "EK02"])
    assert fixed == "HY-K75 报 EK01" and len(log) == 2


def test_text_layer_and_scanned(tmp_path):
    md = (ROOT / "data/corpus/manual/MAN-018.md").read_text(encoding="utf-8")
    pdf = render_pdf(md, tmp_path / "m.pdf")
    text = extract_text_layer(str(pdf))
    assert check_extraction("MAN-018", md, text)["ok"]
    scan = render_scanned(pdf, tmp_path / "s.pdf", "good")
    with pytest.raises(EmptyTextLayerError):
        extract_text_layer(str(scan))


def test_metadata_assertions():
    docs = {d.doc_id: d for d in load_corpus(ROOT / "data/corpus")}
    policy = load_access_policy(ROOT / "data/access_policy.json")
    catalog = {k: build_meta(v, policy) for k, v in docs.items()}
    m = catalog["MAN-103"]
    assert m.supersedes == "MAN-097" and m.access == "dealer"
    assert check_meta(m, {k: v for k, v in catalog.items() if k != "MAN-103"}, "MAN-103", "V3.0",
                      dt.date(2026, 12, 23), policy) == []
    bad = check_meta(m, {}, "MAN-104", "V2.1", dt.date(2025, 1, 1), policy)
    assert len(bad) == 4

from pathlib import Path

from prag.chunking import split_fixed, split_recursive, split_sections, chunk_document, merge_spans
from prag.corpus import load_corpus
from prag.corpus.long_docs import build_long_manuals

ROOT = Path(__file__).resolve().parents[1]


def test_fixed_no_redundant_tail_when_exact():
    assert split_fixed("a" * 400, 400) == [(0, 400)]
    assert split_fixed("a" * 410, 400) == [(0, 410)]          # 10 字尾块并入前一块
    spans = split_fixed("a" * 1000, 400, 80)
    assert spans[0] == (0, 400) and spans[1][0] == 320


def test_recursive_roundtrip_and_limits():
    text = (ROOT / "data/corpus/procedure/PRO-001.md").read_text(encoding="utf-8")
    spans = split_recursive(text, 120)
    assert "".join(text[a:b] for a, b in spans).replace("\n", "") == text.strip().replace("\n", "")
    assert all(b - a <= 120 for a, b in spans)


def test_sections_and_title_prefix():
    doc = next(d for d in load_corpus(ROOT / "data/corpus") if d.doc_id == "MAN-097")
    chunks = chunk_document(doc, "section", title_prefix=True)
    assert [c.section for c in chunks] == ["文首", "适用范围", "周期与标准", "作业要点"]
    assert chunks[2].embed_text.startswith("HY-D200 驱动电机维护手册 第1节 润滑油更换｜周期与标准｜")
    assert "｜" not in chunks[2].text


def test_merge_spans_overlap():
    doc = build_long_manuals(load_corpus(ROOT / "data/corpus"))[0].doc
    chunks = chunk_document(doc, "fixed", size=400, overlap=80)
    merged = merge_spans(chunks[:3])
    assert len(merged) == 1 and merged[0][1] == 0 and merged[0][2] == chunks[2].char_end


def test_merge_windows_chain():
    from prag.retrieval.windows import merge_windows
    hits = [("S1", 4, 7, 0.9), ("S1", 0, 3, 0.8), ("S1", 2, 5, 0.7), ("S2", 0, 3, 0.6)]
    assert merge_windows(hits) == [("S1", 0, 7, 0.9), ("S2", 0, 3, 0.6)]

from pathlib import Path

from prag.chunking.base import chunk_document
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.evalset.extras import absent, leaks, rechunk_gold

ROOT = Path(__file__).resolve().parents[1]
DOCS = {d.doc_id: d for d in load_corpus(ROOT / "data/corpus")}
ITEMS = load_evalset(ROOT / "data/eval.jsonl")


def test_section_gold_matches_existing():
    gold, stat = rechunk_gold(ITEMS, DOCS, "section")
    assert stat["无"] == 0
    for it in ITEMS:                                            # 块编号带序号，按节名与现有块级金标比较
        got = {f"{c.doc_id}#{c.section}" for g in it.gold for c in chunk_document(DOCS[g], "section") if c.chunk_id in gold[it.qid]}
        if it.gold[0].startswith("MAN"):                       # 手册的块级金标用的是节号与事项名，与正文的节标题写法不同
            assert got == {f"{it.gold[0]}#周期与标准"}
        else:
            assert set(it.gold_chunks) == got


def test_small_fixed_chunks_lose_some_answers():
    _, stat = rechunk_gold(ITEMS, DOCS, "fixed", size=60)
    assert stat["无"] > 0


def test_leaks_three_kinds():
    it = ITEMS[0]
    used = {"原句": f"示例：{it.q}", "无关": "今天的会议改到下午三点。"}
    got = leaks([it], used)
    assert [(g[1], g[3]) for g in got] == [("原句", "含原句")]


def test_absent():
    assert absent(DOCS, [["HY-K55"], ["扬程"]]) == []
    assert absent(DOCS, [["HY-K55"], ["润滑油更换"]])

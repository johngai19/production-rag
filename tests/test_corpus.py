import hashlib
from pathlib import Path

from prag.corpus import generate_corpus, load_corpus
from prag.evalset import build_facts, build_evalset

ROOT = Path(__file__).resolve().parents[1]


def test_generate_matches_committed_corpus(tmp_path):
    paths = generate_corpus(ROOT / "data/corpus_spec.json", tmp_path)
    assert len(paths) == 240
    for p in paths:
        committed = ROOT / "data/corpus" / p.parent.name / p.name
        assert p.read_bytes() == committed.read_bytes(), p.name


def test_version_links():
    docs = {d.doc_id: d for d in load_corpus(ROOT / "data/corpus")}
    assert docs["MAN-103"].supersedes == "MAN-097"
    assert docs["PRO-004"].supersedes == "PRO-001"
    assert docs["NOT-023"].supersedes is None


def test_evalset_composition_and_determinism():
    facts = build_facts(ROOT / "data/corpus_spec.json")
    dev1, hold1 = build_evalset(facts)
    dev2, _ = build_evalset(facts)
    assert [x.q for x in dev1] == [x.q for x in dev2]
    assert len(dev1) == 120 and len(hold1) == 40
    assert sum(x.type == "version" for x in dev1) == 30
    assert not {x.q for x in dev1} & {x.q for x in hold1}
    by_q = {x.q: x for x in dev1}
    assert by_q["按 V2.1 版手册，HY-D200 的润滑油更换周期是多少？"].gold == ["MAN-097"]


def test_validate_evalset_on_shipped_sets():
    from prag.corpus import load_corpus
    from prag.evalset import load_evalset, validate_evalset
    docs = {d.doc_id: d for d in load_corpus(ROOT / "data/corpus")}
    r = validate_evalset(load_evalset(ROOT / "data/eval.jsonl"), docs)
    assert all(not v for v in r["issues"].values())
    assert r["types"] == {"fact": 60, "version": 30, "fault": 30}

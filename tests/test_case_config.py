import dataclasses

import pytest

from prag.case import CaseConfig, change_scope


def test_frozen_and_versioned():
    c = CaseConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.rerank = True
    with pytest.raises(ValueError):
        c.with_changes(c.version, rerank=True)


def test_scope():
    c = CaseConfig()
    assert change_scope(c, c.with_changes("v2", evidence_docs=5))["scope"] == "request"
    assert change_scope(c, c.with_changes("v3", chunking="section"))["scope"] == "index"
    assert change_scope(c, c.with_changes("v4"))["scope"] == "none"


def test_switches_are_bool():
    for f in dataclasses.fields(CaseConfig):
        if f.name in ("rerank", "summary_index", "normalize"):
            assert isinstance(getattr(CaseConfig(), f.name), bool)

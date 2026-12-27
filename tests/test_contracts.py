import sqlite3
import pytest
from prag.contracts import ContractError, check_answer, check_candidates, check_context, check_index
from prag.query.structured_lookup import LookupError_, run_lookup


def test_contracts():
    check_index({"a"}, {"a"}, 512, 512)
    with pytest.raises(ContractError): check_index({"a", "b"}, {"a"}, 512, 512)
    ok = [{"doc_id": "M1", "version": "V2.1", "score": 0.9}, {"doc_id": "M2", "version": "V2.1", "score": 0.8}]
    check_candidates(ok, {"version": "V2.1"})
    with pytest.raises(ContractError): check_candidates(ok, {"version": "V3.0"})
    with pytest.raises(ContractError): check_candidates(ok[::-1], {})
    b = [{"doc_id": "M1", "title": "t", "version": "V2.1", "family": "f"}, {"doc_id": "M2", "title": "t", "version": "V3.0", "family": "f"}]
    with pytest.raises(ContractError): check_context(b)
    b[0]["superseded_by"] = "M2"; check_context(b)
    check_answer("6000 小时 [E1]", 1); check_answer("证据不足，无法回答。", 0)
    with pytest.raises(ContractError): check_answer("6000 小时 [E3]", 2)
    with pytest.raises(ContractError): check_answer("6000 小时", 2)


def test_lookup():
    c = sqlite3.connect(":memory:"); c.execute("CREATE TABLE stock(model, warehouse, qty, updated_at)")
    c.executemany("INSERT INTO stock VALUES (?,?,?,?)", [("HY-K75", "华东", 3, "t"), ("HY-K55", "华东", 9, "t")])
    assert run_lookup(c, "stock_by_model", {"model": "HY-K75"})["rows"] == [("华东", 3, "t")]
    for bad in ("HY-K75' OR '1'='1", "所有型号", ""):
        with pytest.raises(LookupError_): run_lookup(c, "stock_by_model", {"model": bad})
    with pytest.raises(LookupError_): run_lookup(c, "drop_all", {})

from prag.assembly import Block, AssemblyLog, order_blocks, assemble, merge_adjacent, extractive_compress, compression_failed


def _b(i, doc, seq, score, text="x"):
    return Block(f"{doc}#{seq}", doc, seq, text, score, title=doc)


def test_ends_puts_top_two_at_edges():
    blocks = [_b(i, f"D{i}", 0, 1 - i / 10) for i in range(6)]
    order = [b.doc_id for b in order_blocks(blocks, "ends")]
    assert order[0] == "D0" and order[-1] == "D1" and order[2] == "D4"


def test_structure_groups_documents():
    blocks = [_b(0, "A", 2, .9), _b(0, "B", 0, .8), _b(0, "A", 0, .7)]
    assert [b.block_id for b in order_blocks(blocks, "structure")] == ["A#0", "A#2", "B#0"]


def test_merge_adjacent_logs():
    log = AssemblyLog()
    out = merge_adjacent([_b(0, "A", 1, .9, "周期"), _b(0, "A", 2, .5, "条件")], log)
    assert len(out) == 1 and out[0].merged_from == ["A#1", "A#2"] and log.entries["A#2"]["decision"] == "merged"


def test_pinned_survives_truncation_and_dedup_keeps_conflicts():
    blocks = [_b(0, "NOT-001", 0, .9, "相同正文" * 50), _b(0, "NOT-002", 0, .8, "相同正文" * 50),
              Block("NOT-023#0", "NOT-023", 0, "HY-B350 法兰螺栓 95 N·m", .1, title="HY-B350 通告")]
    ctx, log = assemble(blocks, "HY-B350 的法兰螺栓扭矩", budget_tokens=60, conflict_ids={"NOT-002#0"})
    assert any("HY-B350" in c for c in ctx)
    assert log.entries["NOT-002#0"]["decision"] in ("kept", "truncated")


def test_compress_and_failure_detection():
    src = ["润滑油更换的周期为每 6000 小时 一次。作业完成后填写维护记录单。若设备运行环境粉尘浓度高于 0.5 mg/m³，周期缩短为标准值的三分之二。"]
    out = extractive_compress(src, "粉尘浓度高时润滑油更换周期", 0.7, keep_bonus=1.0)
    assert "粉尘浓度" in out
    assert compression_failed(src, "") == ["length", "entities_lost:0.5mg/m³,6000小时"]


def test_dedup_keeps_cross_document_twins():
    from prag.assembly import dedup
    log = AssemblyLog()
    blocks = [Block("MAN-097#1", "MAN-097", 1, "周期为每 6000 小时 一次。", .9, version="V2.1"),
              Block("MAN-103#1", "MAN-103", 1, "周期为每 6000 小时 一次。", .9, version="V3.0"),
              Block("MAN-103#1b", "MAN-103", 1, "周期为每 6000 小时 一次。", .5, version="V3.0")]
    kept = dedup(blocks, log)
    assert [b.block_id for b in kept] == ["MAN-097#1", "MAN-103#1"]
    assert log.entries["MAN-103#1b"] == {"decision": "deduped", "reason": "dedup_same_doc_text", "target": "MAN-103#1"}

import numpy as np
import pytest

from prag.service import CorruptVersion, EmbeddingCache, IndexVersion, VersionStore, chunk_text, content_hash


def fake_encode(texts):
    out = []
    for t in texts:
        v = np.zeros(8, dtype=np.float32)
        for ch in t:
            v[ord(ch) % 8] += 1
        out.append(v / np.linalg.norm(v))
    return np.array(out)


DOC = "# 手册\n\n文档编号：MAN-X\n\n## 周期\n\n每 2000 小时一次。\n\n## 安全\n\n断电后作业。\n"


def test_upsert_short_circuit_stale_and_section_edit(tmp_path):
    cache = EmbeddingCache(tmp_path / "c.json", "fake", fake_encode)
    v = IndexVersion("v1")
    assert v.upsert_doc("D", DOC, cache)["changed"]
    assert len(v.chunks) == 2 and cache.misses == 2
    assert not v.upsert_doc("D", DOC.replace("\n", "\r\n"), cache)["changed"]   # 规范化后哈希相同
    m0 = cache.misses
    v.upsert_doc("D", DOC.replace("2000", "2500"), cache)
    assert cache.misses - m0 == 1                                               # 只有被改的一节重新嵌入
    assert v.upsert_doc("D", DOC, cache, source_version=5)["changed"]
    assert v.upsert_doc("D", DOC.replace("2000", "9"), cache, source_version=4)["stale"]


def test_corrupt_version_detected_and_switch_refused(tmp_path):
    cache = EmbeddingCache(tmp_path / "c.json", "fake", fake_encode)
    store = VersionStore(tmp_path)
    v = IndexVersion("v1")
    v.upsert_doc("D", DOC, cache)
    v.save(store.vdir("v1"), "fake")
    store.set_current("v1")
    np.save(store.vdir("v1") / "vectors.npy", v.vectors[:1])
    with pytest.raises(CorruptVersion):
        IndexVersion.load(store.vdir("v1"))
    with pytest.raises(CorruptVersion):
        store.set_current("v1")


def test_broken_cache_file_degrades_to_empty(tmp_path):
    p = tmp_path / "c.json"
    p.write_text("{broken")
    cache = EmbeddingCache(p, "fake", fake_encode)
    assert cache.data == {} and cache.load_error == "JSONDecodeError"
    assert cache.embed(["a"]).shape == (1, 8)


def test_chunk_text_merges_head_and_hash_normalizes():
    chunks = chunk_text("D", DOC)
    assert [c["section"] for c in chunks] == ["周期", "安全"] and chunks[0]["text"].startswith("# 手册")
    assert content_hash(DOC) == content_hash(DOC.replace("\n", "\r\n") + "\n\n\n")


def test_half_written_save_with_same_chunk_count_is_detected(tmp_path):
    cache = EmbeddingCache(tmp_path / "c.json", "fake", fake_encode)
    store = VersionStore(tmp_path)
    v = IndexVersion("v1")
    v.upsert_doc("D", DOC, cache)
    v.save(store.vdir("v1"), "fake")
    import json
    docs = json.loads((store.vdir("v1") / "docs.json").read_text())
    docs["D"]["hash"] = "0" * 64                 # 只写了新的 docs.json 就退出：块数不变，计数断言发现不了
    (store.vdir("v1") / "docs.json").write_text(json.dumps(docs))
    with pytest.raises(CorruptVersion, match="哈希不符"):
        IndexVersion.load(store.vdir("v1"))

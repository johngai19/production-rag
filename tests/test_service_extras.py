import json, os, random
import numpy as np
import pytest
from prag.service import store as S
from prag.service.replay import Applier, Event, truth
from prag.service.semantic_cache import SemanticCache, guard_key


def _enc(texts):
    out = np.zeros((len(texts), 64), np.float32)
    for i, t in enumerate(texts):
        for ch in t: out[i, ord(ch) % 64] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_crash_at_every_step(tmp_path, monkeypatch):
    """在保存过程的每一次改名之前中断：重启后要么读到完整的旧版或新版，要么报告损坏，不会静默错位。"""
    doc = lambda v: f"# HY-K55 手册 第1节 润滑油更换\n\n文档编号：MAN-001　版本：V2.1\n\n## 周期与标准\n\n周期为每 {v} 小时一次。\n\n## 作业要点\n\n填写记录单。\n"
    real = os.replace; seen = []
    for crash_at in range(0, 6):
        root = tmp_path / str(crash_at); cache = S.EmbeddingCache(root / "c.json", "fake", _enc); root.mkdir()
        v = S.IndexVersion("v1"); v.upsert_doc("MAN-001", doc(4500), cache); v.save(root / "v1", "fake")
        v = S.IndexVersion.load(root / "v1"); v.upsert_doc("MAN-001", doc(4800), cache); n = [0]
        def bomb(a, b):
            if n[0] == crash_at: raise KeyboardInterrupt
            n[0] += 1; real(a, b)
        monkeypatch.setattr(S.os, "replace", bomb)
        try: v.save(root / "v1", "fake"); done = True
        except KeyboardInterrupt: done = False
        monkeypatch.setattr(S.os, "replace", real)
        try: w = S.IndexVersion.load(root / "v1"); seen.append("新版" if "4800" in w.docs["MAN-001"]["text"] else "旧版")
        except S.CorruptVersion: seen.append("损坏已发现")
        assert done == (crash_at >= 4)
    assert seen == ["旧版", "损坏已发现", "损坏已发现", "损坏已发现", "新版", "新版"]


def _history(rng):
    ev = []
    for d in range(8):
        for v in range(1, rng.randint(2, 7)):
            ev.append(Event(f"D{d}", v, "delete" if rng.random() < 0.3 else "put", f"内容{d}-{v}"))
    return ev


def test_random_replay():
    bad = {True: 0, False: 0}
    for seed in range(500):
        rng = random.Random(seed); ev = _history(rng); feed = ev + rng.sample(ev, len(ev) // 3); rng.shuffle(feed)
        for t in (True, False):
            a = Applier(tombstone=t); [a.apply(e) for e in feed]; bad[t] += {d: x for d, (_, x) in a.docs.items()} != truth(ev)
    assert bad[True] == 0 and bad[False] > 100


def test_semantic_guard():
    c = SemanticCache(0.9); v = np.array([1.0, 0.0]); c.put(v, "按 V2.1 版手册，HY-D200 的润滑油更换周期是多少？", "a")
    assert c.get(v, "V2.1 版 HY-D200 的润滑油多久换一次") and c.get(v, "按 V3.0 版手册，HY-D200 的润滑油更换周期是多少？") is None
    assert guard_key("粉尘 0.8 mg/m³ 时 HY-D200 的周期") != guard_key("HY-D200 的周期")

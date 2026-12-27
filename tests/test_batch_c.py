from collections import Counter

from prag.generation.mutate import MUTATIONS, mutation_report
from prag.parsing.near_dup import classify, hamming, simhash
from prag.query.split_multi import split_question
from prag.retrieval.feedback import expand_terms


def test_near_dup():
    a = "HY-D200 润滑油更换的周期为每 6000 小时一次，粉尘浓度较高时缩短。作业完成后填写维护记录单并归档，旧件按危废流程处置。"
    assert hamming(simhash(a), simhash(a)) == 0
    assert classify(a, a.replace("，", "， ")) == "副本"
    assert classify(a, a.replace("6000", "8000")) in ("同模板，事实不同", "不相似")
    assert classify(a, "今天的会议改到下午三点，请各部门准时参加。") == "不相似"


def test_split():
    assert split_question("HY-D200 的润滑油更换周期是多少？") == ["HY-D200 的润滑油更换周期是多少？"]
    got = split_question("HY-D200 的润滑油更换周期是多少，另外法兰螺栓紧固扭矩应为多少？")
    assert len(got) == 2 and "HY-D200" in got[1] and "法兰螺栓" in got[1]
    got = split_question("按 V2.1 版手册，HY-K55 的空气滤芯清洁周期和冷却液更换周期是多少？")
    assert len(got) == 2 and all(g.startswith("按 V2.1 版手册") and "HY-K55" in g for g in got)


def test_expand_terms_excludes_query():
    df = Counter({"a": 1, "b": 2, "c": 100})
    assert expand_terms(["a"], [["a", "b", "c"]], df, 100, 5)[0] == "b"


def test_mutations_change_text():
    a = "HY-D200 的润滑油更换周期为每 6000 小时一次，粉尘浓度高时须缩短[E1]。"
    assert all(f(a) != a for f in MUTATIONS.values())
    rep = mutation_report([(a, ["x"])], lambda s, c: "6000" not in s)
    assert rep["数值翻倍"] == (1, 1) and rep["未篡改"] == (0, 1)


def test_extra_checks():
    from prag.generation.extra_checks import extra
    ev = "润滑油更换的周期为每 6000 小时一次。新机型在磨合期结束后须提前完成首次润滑油更换。若粉尘浓度高于 0.5 mg/m³，周期缩短为三分之二。"
    assert not any(extra("润滑油更换周期为 6000 小时，粉尘高时缩短，磨合期结束后须提前完成首次更换。", ev, "润滑油更换").values())
    assert extra("冷却液更换周期为 6000 小时。", ev)["事项不在证据中"]
    assert extra("润滑油更换周期为 6000 小时。", ev, "润滑油更换")["遗漏条件"]
    assert extra("新机型在磨合期结束后无须提前完成首次润滑油更换。", ev)["否定相反"]


def test_autoscale_faster_start_is_better():
    from prag.ops.autoscale import simulate_autoscale
    fast, slow = simulate_autoscale(2, 8, 10), simulate_autoscale(2, 8, 180)
    assert fast["p95"] < slow["p95"] and fast["最终实例数"] >= 10


def test_priority_policies():
    from prag.ops.priority import simulate_ingest
    kw = dict(bulk=2000, per_hour={"紧急通告": 1.0, "常规修订": 60.0}, capacity_per_hour=600.0)
    fifo, strict = simulate_ingest(policy="fifo", **kw), simulate_ingest(policy="strict", **kw)
    assert strict["紧急通告"]["最长"] < 1 < fifo["紧急通告"]["最长"]
    assert sum(v["条数"] for v in fifo.values()) == sum(v["条数"] for v in strict.values())


def test_panel_correlation_removes_gain():
    from prag.judge.panel import simulate_panel
    one, ind, dep = simulate_panel(0.9, 0.7, 1, 0), simulate_panel(0.9, 0.7, 3, 0), simulate_panel(0.9, 0.7, 3, 1.0)
    assert ind["特异度"] > one["特异度"] + 0.05 and abs(dep["特异度"] - one["特异度"]) < 0.02


def test_egress():
    from prag.security.egress import sanitize
    text, log = sanitize("见[手册](https://docs.hengyue.example/man/097)。![x](https://evil.example/p.png?d=abc) 详见 https://evil.example/a", {"hengyue.example"})
    assert "docs.hengyue.example" in text and "evil" not in text and len(log) == 2
    assert sanitize("[点](javascript:alert(1))", {"a.b"})[0].startswith("点")
    assert sanitize("[看](https://a.b/x?d=" + "z" * 80 + ")", {"a.b"})[1] == ["参数过长"]


def test_prefix_and_automerge():
    from prag.assembly.prefix import reuse_ratio
    from prag.retrieval.automerge import auto_merge
    assert reuse_ratio(["aaab", "aaac"]) == 3 / 8
    got = auto_merge([("D", "D#1"), ("X", "X#0"), ("D", "D#2")], {"D": 4, "X": 4})
    assert got == [("parent", "D"), ("child", "X#0")]


def test_bare_model():
    from prag.query.normalize_ids import IdentifierNormalizer
    nz = IdentifierNormalizer({"HY-D200", "HY-K55"}, {"EK01"}, {"V2.1"}, bare=True)
    assert nz("d200 多久换一次油").text == "HY-D200 多久换一次油"
    assert nz("HY-D200 报 EK01").text == "HY-D200 报 EK01"
    assert nz("M200 螺栓与 V2.1 版").text == "M200 螺栓与 V2.1 版"


def test_single_flight():
    import threading
    import time

    from prag.service.singleflight import SingleFlight
    sf, calls = SingleFlight(), []

    def slow():
        calls.append(1)
        time.sleep(0.05)
        return 42
    got = []
    ts = [threading.Thread(target=lambda: got.append(sf.do("k", slow)[0])) for _ in range(10)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert got == [42] * 10 and len(calls) == 1
    assert sf.do("k", slow) == (42, True) and len(calls) == 2

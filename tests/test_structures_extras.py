from prag.retrieval.aggregate import aggregate
from prag.retrieval.entity_graph import EntityGraph, extract_entities


def test_aggregate():
    s, p = [0.9, 0.1, 0.6, 0.6, 0.6], ["A", "A", "B", "B", "B"]
    assert aggregate(s, p, "max")[0][0] == "A" and aggregate(s, p, "mean")[0][0] == "B" and aggregate(s, p, "sum")[0][0] == "B"


def test_graph_reaches_second_hop():
    g = EntityGraph({"PRO": {"HY-K110", "EK03", "地脚螺栓"}, "NOT": {"HY-K110", "地脚螺栓", "扭矩"}, "X": {"HY-K55", "端盖螺栓", "扭矩"}, "Y": {"HY-K110", "润滑油"}})
    out = [d for d, _ in g.search({"HY-K110", "EK03"}, k=2)]
    assert out == ["PRO", "NOT"] and g.search({"没有的实体"}) == []
    assert extract_entities("HY-K110 报 EK03，复紧地脚螺栓", ["地脚螺栓", "端盖螺栓"]) == {"HY-K110", "EK03", "地脚螺栓"}

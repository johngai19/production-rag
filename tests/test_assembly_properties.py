"""组装的属性测试：随机生成候选块，检查与语料无关的不变量。"""
import random
from collections import Counter
from prag.assembly import Block, assemble
from prag.assembly.history import Turn, fit_history
from prag.assembly.pipeline import approx_tokens
from prag.assembly.select import greedy, knapsack


def random_case(rng):
    blocks, docs = [], rng.randint(1, 6)
    for d in range(docs):
        for s in rng.sample(range(8), rng.randint(1, 6)):
            body = "".join(rng.choice("甲乙丙丁戊己庚辛") for _ in range(rng.randint(3, 60)))
            if rng.random() < 0.15:
                body += "HY-D200"
            blocks.append(Block(f"D{d}#{s}", f"D{d}", s, body, round(rng.random(), 3)))
    rng.shuffle(blocks)
    return blocks, rng.randint(20, 300), "HY-D200 的周期" if rng.random() < 0.5 else "周期是多少"


def test_assembly_invariants():
    rng = random.Random(20261228)
    for _ in range(2000):
        blocks, budget, q = random_case(rng)
        conflict = {b.block_id for b in rng.sample(blocks, min(2, len(blocks)))}
        out, log = assemble(blocks, q, budget, strategy=rng.choice(["score", "structure", "ends"]), conflict_ids=conflict)
        kinds = Counter(e["decision"] for e in log.entries.values())
        assert set(log.entries) == {b.block_id for b in blocks}                         # 每个候选都有去向
        assert len(out) == kinds["kept"] + kinds["pinned"]                              # 入选数与日志一致
        assert [t.split("]")[0] for t in out] == [f"[E{i + 1}" for i in range(len(out))]  # 编号连续
        if not kinds["pinned"]:
            assert sum(approx_tokens(t.split("\n", 1)[1]) for t in out) <= budget       # 没有保底块时不超预算
        merged = {k for k, e in log.entries.items() if e["decision"] == "merged"}
        assert all(log.entries[k]["target"] not in merged for k in merged)              # 合并目标不再被合并
        assert not conflict & {k for k, e in log.entries.items() if e["decision"] == "deduped"}


def test_knapsack_not_worse_than_greedy():
    rng = random.Random(3)
    for _ in range(200):
        blocks, budget, _ = random_case(rng); blocks.sort(key=lambda b: -b.score)
        k = knapsack(blocks, budget, unit=1); g = greedy(blocks, budget)
        assert sum(b.score for b in k) >= sum(b.score for b in g) - 1e-9 and sum(approx_tokens(b.text) for b in k) <= budget


def test_history():
    T = [Turn(i, f"问题{i}", "很长的回答" * 20, f"结论{i}", pinned=i == 1) for i in range(1, 7)]
    txt, form = fit_history(T, 260)
    assert form[1] == "brief" and form[6] == "full" and sum(map(approx_tokens, txt)) <= 260
    txt, form = fit_history(T, 125)
    assert form[1] != "dropped" and form[6] == "full" and "dropped" in form.values()

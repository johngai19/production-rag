"""附录 B 的补充：各切分策略下的块级金标、日常集与保留集之间的重合、拼接模板抽取的无答案问题。"""
import json
from collections import Counter
from pathlib import Path

from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.evalset.extras import absent, leaks, rechunk_gold

docs = {d.doc_id: d for d in load_corpus("data/corpus")}; items = load_evalset("data/eval.jsonl"); hold = load_evalset("data/holdout.jsonl"); out = {}
for n, s, k in [("整篇", "whole", {}), ("按节", "section", {}), ("固定 400", "fixed", dict(size=400)), ("固定 200", "fixed", dict(size=200)), ("固定 200 加 40 重叠", "fixed", dict(size=200, overlap=40)), ("固定 100", "fixed", dict(size=100)), ("固定 60", "fixed", dict(size=60)), ("固定 40", "fixed", dict(size=40))]:
    g, st = rechunk_gold(items, docs, s, **k); lost = Counter(i.type for i in items if not g[i.qid])
    out[n] = {"唯一": st["唯一"], "多块": st["多块"], "无": st["无"], "无（按类型）": dict(lost)}
L = leaks(hold, {i.qid: i.q + i.answer for i in items}, 0.8)
out["保留集对日常集"] = {"条目对": dict(Counter(x[3] for x in L)), "涉及的保留集条数": {k: len({x[0] for x in L if x[3] == k}) for k in ("含原句", "同一事实", "措辞相近")}, "例": L[:3], "金标文档重合": len({i.fact_doc for i in items} & {i.fact_doc for i in hold})}
models = sorted({d.model for d in docs.values()}); its = ["润滑油更换", "油气分离滤芯更换", "空气滤芯清洁", "冷却液更换", "皮带张紧检查", "绝缘电阻复测", "机械密封更换"]
out["型号缺少的事项"] = {m: [i for i in its if not absent(docs, [[m], [i]])] for m in models}
Path("runs/evalset_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))

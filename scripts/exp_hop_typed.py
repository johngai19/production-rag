"""实体图随机游走加文档类型限定：规程与通告各取第 1 名，统计两篇都取到的比例（练习 13-7 的参考结果）。"""
import json
import re
from pathlib import Path

from prag.corpus import load_corpus
from prag.retrieval.entity_graph import EntityGraph, extract_entities

docs = load_corpus("data/corpus"); by = {d.doc_id: d for d in docs}
parts = sorted({m[1] for d in docs if d.doc_type == "notice" for m in [re.search(r"的(\S+?)紧固扭矩", d.text)] if m})
notice = {(d.model, p): d.doc_id for d in docs if d.doc_type == "notice" for p in parts if p + "紧固扭矩" in d.text}
vocab = parts + ["润滑油更换", "油气分离滤芯", "空气滤芯", "冷却液更换", "皮带张紧", "绝缘电阻"]
G = EntityGraph({d.doc_id: extract_entities(d.text, vocab) | {d.model} for d in docs})
n = both = seed_only = 0
for d in docs:
    if d.doc_type != "procedure": continue
    e = re.search(r"复紧(.+?)[，,]", d.text)
    if not e or (d.model, e[1]) not in notice: continue
    n += 1; code = re.search(r"E[KBD]\d{2}", d.title)[0]; want = notice[(d.model, e[1])]
    walk = [x for x, _ in G.search({d.model, code}, len(docs))]
    pro = next(x for x in walk if by[x].doc_type == "procedure"); no = next(x for x in walk if by[x].doc_type == "notice")
    ok = by[pro].model == d.model and by[pro].title == d.title
    both += ok and no == want; seed_only += ok
out = {"n": n, "规程第 1 名正确（含另一版本）": seed_only / n, "两篇都正确": both / n, "部位": parts}
Path("runs/hop_typed.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(out)

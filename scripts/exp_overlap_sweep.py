"""第 3 章补充：固定 200 字切分下，重叠从 0 到 120 时的完整事实覆盖与块数。"""
import json
import re
from pathlib import Path

from prag.chunking import chunk_document
from prag.corpus import load_corpus
from prag.corpus.long_docs import build_long_manuals

longs = build_long_manuals(load_corpus("data/corpus")); out = {}
for o in (0, 20, 40, 60, 80, 100, 120):
    n = tot = both = one = 0
    for ld in longs:
        t = ld.doc.text; cs = chunk_document(ld.doc, strategy="fixed", size=200, overlap=o); n += len(cs)
        for a, b in ld.section_spans.values():
            s = t[a:b]; m1 = re.search(r"\S+的周期为每 \d+ \S+ 一次。", s); m2 = re.search(r"若设备运行环境粉尘浓度高于[^。]+。", s); tot += 1
            one += any(c.char_start <= a + m1.start() and a + m1.end() <= c.char_end for c in cs); both += any(c.char_start <= a + m1.start() and a + m2.end() <= c.char_end for c in cs)
    out[str(o)] = {"块数": n, "周期句完整": round(one / tot, 3), "两句同块": round(both / tot, 3)}
Path("runs/overlap_sweep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

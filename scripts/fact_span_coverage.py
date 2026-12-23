"""完整事实覆盖：在长文档语料上，统计维护周期类问题的金标节中，
「标准周期句」与「粉尘条件句」是否落在同一个块里。

答案字符串（如「6000 小时」）在块里只说明数值被保住了；条件句不在同一个块里时，
检索取回这一块，生成就会漏掉「粉尘浓度高于 0.5 mg/m³ 时周期缩短为三分之二」。

用法：python scripts/fact_span_coverage.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.corpus.long_docs import build_long_manuals  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "fixed200": {"strategy": "fixed", "size": 200},
    "fixed200_o40": {"strategy": "fixed", "size": 200, "overlap": 40},
    "fixed400": {"strategy": "fixed", "size": 400},
    "fixed400_o80": {"strategy": "fixed", "size": 400, "overlap": 80},
    "fixed800": {"strategy": "fixed", "size": 800},
    "recursive400": {"strategy": "recursive", "size": 400},
    "section": {"strategy": "section"},
}


def main() -> None:
    longs = build_long_manuals(load_corpus(ROOT / "data/corpus"))
    print(f"{'配置':14s} 周期句被保住  周期句与条件句同块")
    for name, cfg in CONFIGS.items():
        total = value_ok = both_ok = 0
        for ld in longs:
            text = ld.doc.text
            chunks = chunk_document(ld.doc, **cfg)
            for a, b in ld.section_spans.values():
                sec = text[a:b]
                m1 = re.search(r"\S+的周期为每 \d+ \S+ 一次。", sec)
                m2 = re.search(r"若设备运行环境粉尘浓度高于[^。]+。", sec)
                s1, e1 = a + m1.start(), a + m1.end()
                s2, e2 = a + m2.start(), a + m2.end()
                total += 1
                value_ok += any(c.char_start <= s1 and e1 <= c.char_end for c in chunks)
                both_ok += any(c.char_start <= s1 and e2 <= c.char_end for c in chunks)
        print(f"{name:14s} {value_ok / total:.3f}        {both_ok / total:.3f}")


if __name__ == "__main__":
    main()

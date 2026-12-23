"""按目标嵌入模型的分词器统计块的词元长度，并换算字符与词元之比。

用法：python scripts/token_lengths.py [--model BAAI/bge-m3]
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.corpus.long_docs import build_long_manuals  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="BAAI/bge-m3")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    docs = load_corpus(ROOT / "data/corpus")
    longs = [ld.doc for ld in build_long_manuals(docs)]
    for name, corpus, cfg in [("贯穿语料 整篇", docs, {"strategy": "whole"}),
                              ("长文档 固定 400", longs, {"strategy": "fixed", "size": 400}),
                              ("长文档 整篇", longs, {"strategy": "whole"})]:
        chunks = [c for d in corpus for c in chunk_document(d, **cfg)]
        toks = sorted(len(tok(c.embed_text, add_special_tokens=True)["input_ids"]) for c in chunks)
        chars = [len(c.embed_text) for c in chunks]
        ratio = sum(chars) / sum(toks)
        print(f"{name}：块 {len(chunks)}，词元中位数 {statistics.median(toks)}，最大 {toks[-1]}，"
              f"字符/词元 {ratio:.2f}")


if __name__ == "__main__":
    main()

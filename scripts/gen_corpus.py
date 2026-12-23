"""生成贯穿语料与事实表。

用法：python scripts/gen_corpus.py [--spec data/corpus_spec.json] [--out data/corpus]
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import generate_corpus, load_corpus  # noqa: E402
from prag.evalset import build_facts, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", default="data/corpus_spec.json")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--facts", default="data/facts.jsonl")
    args = ap.parse_args()

    paths = generate_corpus(args.spec, args.out)
    n_facts = write_jsonl(build_facts(args.spec), args.facts)
    docs = load_corpus(args.out)

    def nonspace(s: str) -> int:
        return len(re.sub(r"\s+", "", s))

    digest = hashlib.sha256()
    for p in sorted(paths):
        digest.update(p.read_bytes())
    total = sum(nonspace(d.text) for d in docs)
    print(f"文档 {len(docs)} 篇，事实 {n_facts} 条，去空白字符 {total}，单篇平均 {total / len(docs):.1f}")
    for t, name in [("manual", "产品手册"), ("procedure", "故障处理规程"), ("notice", "服务通告")]:
        sub = [d for d in docs if d.doc_type == t]
        print(f"  {name} {len(sub)} 篇，单篇平均 {sum(nonspace(d.text) for d in sub) / len(sub):.1f}")
    print(f"语料指纹 sha256：{digest.hexdigest()[:16]}")


if __name__ == "__main__":
    main()

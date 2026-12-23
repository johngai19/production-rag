"""由事实表派生评估集（120 条日常集＋40 条保留集）。

用法：python scripts/gen_eval.py [--facts data/facts.jsonl] [--seed 20261209]
"""

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.evalset import build_evalset, load_jsonl, write_jsonl  # noqa: E402
from prag.evalset.builder import DEFAULT_SEED  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--facts", default="data/facts.jsonl")
    ap.add_argument("--out", default="data/eval.jsonl")
    ap.add_argument("--holdout", default="data/holdout.jsonl")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    dev, holdout = build_evalset(load_jsonl(args.facts), seed=args.seed)
    write_jsonl((x.to_dict() for x in dev), args.out)
    write_jsonl((x.to_dict() for x in holdout), args.holdout)
    print(f"日常集 {len(dev)} 条：", dict(collections.Counter(x.type for x in dev)))
    print(f"保留集 {len(holdout)} 条：", dict(collections.Counter(x.type for x in holdout)))


if __name__ == "__main__":
    main()

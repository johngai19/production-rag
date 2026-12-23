"""核查 Qwen3-Embedding-0.6B 在维护周期题上的首位选择：不带版本的问题（金标 V3.0）与
指定 V2.1 的问题，首位分别落在哪个版本的手册上。

用法：python scripts/qwen3_version_check.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu", model_kwargs={"dtype": "float32"})
    m.max_seq_length = 512
    docs = load_corpus(ROOT / "data/corpus")
    man = [d for d in docs if d.doc_type == "manual"]
    dv = m.encode([d.text for d in man], batch_size=8, normalize_embeddings=True)
    qs = [q for q in load_evalset(ROOT / "data/eval.jsonl") if q.gold[0].startswith("MAN")]
    qv = m.encode([q.q for q in qs], batch_size=8, normalize_embeddings=True)
    tally = Counter()
    for i, q in enumerate(qs):
        top = man[int(np.argmax(dv @ qv[i]))]
        tally[(q.type, top.version, top.doc_id in q.gold)] += 1
    for k, v in sorted(tally.items()):
        print(k, v)


if __name__ == "__main__":
    main()

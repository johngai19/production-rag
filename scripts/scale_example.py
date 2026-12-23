"""扩展语料上一条问题的前 5 名：不过滤、型号过滤、型号与版本过滤（bge-small-zh-v1.5）。
用法：python scripts/scale_example.py "HY-K55C 的润滑油更换周期是多少？"
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    from sentence_transformers import SentenceTransformer
    q = sys.argv[1] if len(sys.argv) > 1 else "HY-K55C 的润滑油更换周期是多少？"
    meta = [json.loads(l) for l in (ROOT / "runs/expanded/meta.jsonl").open(encoding="utf-8")]
    X = np.load(ROOT / "runs/expanded/vectors.npy").astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    v = SentenceTransformer("BAAI/bge-small-zh-v1.5").encode([q], normalize_embeddings=True)[0]
    s = X @ v
    model = re.search(r"HY-[A-Z]\d+[A-M]?", q).group(0)
    for name, mask in (("无过滤", np.ones(len(meta), bool)),
                       ("型号过滤", np.array([m["product"] == model for m in meta])),
                       ("型号与版本过滤", np.array([m["product"] == model and m["version"] == "V3.1" for m in meta]))):
        order = np.argsort(-np.where(mask, s, -np.inf), kind="stable")[:5]
        print(name)
        for i in order:
            m = meta[i]
            print(f"  {m['doc_id']}  {m['product']}  {m['version']}  {s[i]:.4f}")


if __name__ == "__main__":
    main()

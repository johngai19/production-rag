"""未归一化向量放进内积索引的后果：直接取 bge-small-zh-v1.5 的 CLS 输出（去掉末尾的归一化层），
分别用内积与余弦排序，比较检索指标与文档向量范数的分布。

Sentence Transformers 加载的 bge 模型自带 Normalize 层，encode(normalize_embeddings=False)
得到的仍是归一化后的向量；要观察未归一化的效果，只能直接调用底层模型。

用法：python scripts/normalization_demo.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def raw_encoder(name: str):
    """加载模型后去掉末尾的 Normalize 层，只保留 Transformer 与 CLS 池化。"""
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(name, device="cpu")
    kept = [m for m in st if type(m).__name__ != "Normalize"]
    return SentenceTransformer(modules=kept, device="cpu")


def main() -> None:
    enc = raw_encoder("BAAI/bge-small-zh-v1.5")
    docs = load_corpus(ROOT / "data/corpus")
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    qs = load_evalset(ROOT / "data/eval.jsonl")
    dv = enc.encode([c.embed_text for c in chunks], batch_size=32, normalize_embeddings=False)
    qv = enc.encode([q.q for q in qs], batch_size=32, normalize_embeddings=False)
    norms = np.linalg.norm(dv, axis=1)
    print(f"文档向量范数：最小 {norms.min():.2f}，中位数 {np.median(norms):.2f}，最大 {norms.max():.2f}")
    for label, d, q in [("内积（未归一化）", dv, qv),
                        ("余弦（归一化）", dv / norms[:, None], qv / np.linalg.norm(qv, axis=1, keepdims=True))]:
        ranks = []
        for i, item in enumerate(qs):
            order = np.argsort(-(d @ q[i]))
            ranks.append(first_gold_rank([chunks[j].doc_id in item.gold for j in order[:100]]))
        print(label, summarize(ranks))
    by_type = {}
    for c, n in zip(chunks, norms):
        by_type.setdefault(c.meta["doc_type"], []).append(n)
    print("各类文档范数中位数：", {k: round(float(np.median(v)), 2) for k, v in by_type.items()})


if __name__ == "__main__":
    main()

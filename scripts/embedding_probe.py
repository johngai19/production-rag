"""嵌入的三个观察：
1. 未经检索训练的 bert-base-chinese（均值池化）与 bge-m3 在同一评估集上的对比；
2. 同一事项两个版本的手册（MAN-097 / MAN-103）与相邻事项手册（MAN-098）的向量相似度；
3. bge-m3 对一条查询输出的稀疏词项权重。

用法：python scripts/embedding_probe.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def mean_pool_encoder(name):
    from sentence_transformers import SentenceTransformer, models

    word = models.Transformer(name, max_seq_length=512)
    pool = models.Pooling(word.get_word_embedding_dimension(), pooling_mode="mean")
    return SentenceTransformer(modules=[word, pool], device="cpu")


def main() -> None:
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    qs = load_evalset(ROOT / "data/eval.jsonl")
    m3 = BgeM3Embedder()

    bert = mean_pool_encoder("google-bert/bert-base-chinese")
    dv = bert.encode([c.embed_text for c in chunks], batch_size=32, normalize_embeddings=True)
    qv = bert.encode([q.q for q in qs], batch_size=32, normalize_embeddings=True)
    ranks = []
    for i, q in enumerate(qs):
        order = np.argsort(-(dv @ qv[i]))
        ranks.append(first_gold_rank([chunks[j].doc_id in q.gold for j in order[:100]]))
    print("bert-base-chinese（均值池化，未经检索训练）", summarize(ranks))

    ids = ["MAN-097", "MAN-103", "MAN-098", "MAN-085"]
    vec = dict(zip(ids, m3.dense([by_id[i].text for i in ids])))
    q = m3.dense(["按 V2.1 版手册，HY-D200 的润滑油更换周期是多少？"])[0]
    print("cos(MAN-097, MAN-103) =", round(float(vec["MAN-097"] @ vec["MAN-103"]), 4), "（同事项两个版本）")
    print("cos(MAN-097, MAN-098) =", round(float(vec["MAN-097"] @ vec["MAN-098"]), 4), "（同型号相邻事项）")
    print("cos(MAN-097, MAN-085) =", round(float(vec["MAN-097"] @ vec["MAN-085"]), 4), "（同事项另一型号 HY-D132）")
    for i in ("MAN-097", "MAN-103"):
        print(f"查询与 {i} 的相似度 {float(q @ vec[i]):.4f}")

    _, sparse = m3.encode(["HY-B350 的法兰螺栓紧固扭矩应为多少？"])
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    top = sorted(sparse[0].items(), key=lambda kv: -kv[1])[:8]
    print("稀疏权重前 8：", [(tok.convert_ids_to_tokens(int(k)), round(w, 3)) for k, w in top])


if __name__ == "__main__":
    main()

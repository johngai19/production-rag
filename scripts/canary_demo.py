"""金丝雀查询演示：在扩展语料的 HNSW 索引上保存基线，再模拟两种「可读但结果不对」的故障。

故障一：一成向量丢失后重建（例如恢复时用了不完整的备份）；
故障二：查询参数被改小（ef 从 128 变成 8，例如配置被默认值覆盖）。

用法：python scripts/canary_demo.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.embedding.st import STEmbedder, EmbedConfig  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.stores import canary  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def hnsw(vecs, ef):
    import faiss

    idx = faiss.IndexHNSWFlat(vecs.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 100
    idx.add(vecs)
    idx.hnsw.efSearch = ef
    return idx


def main() -> None:
    base = ROOT / "runs/expanded"
    vecs = np.load(base / "vectors.npy")
    ids = [json.loads(l)["doc_id"] for l in open(base / "meta.jsonl", encoding="utf-8")]
    qs = load_evalset(ROOT / "data/eval.jsonl")[:20]
    qv = STEmbedder(EmbedConfig("BAAI/bge-small-zh-v1.5")).encode_queries([q.q for q in qs])

    def searcher(index, id_list):
        return lambda q, k: [id_list[j] for j in index.search(q[None, :], k)[1][0] if j >= 0]

    healthy = hnsw(vecs, 128)
    path = ROOT / "runs/canary_baseline.json"
    canary.save_baseline(path, qv, searcher(healthy, ids))
    print("健康索引：", canary.check(path, qv, searcher(healthy, ids)))
    keep = np.random.default_rng(1).random(len(ids)) > 0.1
    damaged = hnsw(vecs[keep], 128)
    print("一成向量丢失后重建：", canary.check(path, qv, searcher(damaged, [i for i, k in zip(ids, keep) if k])))
    healthy.hnsw.efSearch = 8
    print("ef 被改成 8：", canary.check(path, qv, searcher(healthy, ids)))


if __name__ == "__main__":
    main()

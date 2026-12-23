"""编码扩展语料（10,080 篇整篇成块），向量与元数据存到 runs/expanded/。

索引与过滤实验关心的是向量的分布与索引结构，与具体用哪个嵌入模型关系不大；
默认用 bge-small-zh-v1.5（512 维）编码，CPU 上的耗时约为 bge-m3 的十分之一。
需要 1,024 维时传 --model bge-m3。

编码按分片进行，每片 840 篇，单片失败只需重跑该片；嵌入缓存保证中断后续跑不重复计算。

用法：python scripts/encode_expanded.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.corpus.expand import expand  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.embedding.st import STEmbedder, EmbedConfig  # noqa: E402
import argparse

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "runs/expanded"
    out.mkdir(parents=True, exist_ok=True)
    docs = expand(load_corpus(ROOT / "data/corpus"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bge-small-zh-v1.5")
    args = ap.parse_args()
    if args.model == "bge-m3":
        encode = BgeM3Embedder(batch_size=32).dense
    else:
        encode = STEmbedder(EmbedConfig(f"BAAI/{args.model}")).encode_documents
    (out / "model.txt").write_text(args.model, encoding="utf-8")
    shards = []
    for i in range(0, len(docs), 840):
        part = docs[i:i + 840]
        shards.append(encode([d.text for d in part]))
        print(f"分片 {i // 840 + 1}/{(len(docs) + 839) // 840} 完成", flush=True)
    vecs = np.concatenate(shards).astype(np.float32)
    np.save(out / "vectors.npy", vecs)
    with open(out / "meta.jsonl", "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps({**d.meta, "text": d.text}, ensure_ascii=False) + "\n")
    print("向量", vecs.shape, "范数", float(np.linalg.norm(vecs, axis=1).min()), float(np.linalg.norm(vecs, axis=1).max()))


if __name__ == "__main__":
    main()

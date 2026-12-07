#!/usr/bin/env python3
"""重排扩展对照评估的向量阶段：只加载嵌入模型，产出查询向量与裸块向量后退出，
使后续交叉编码阶段不与嵌入模型同时驻留内存。

产出：runs/q-emb-cache.npz（查询向量）、runs/bare-embed-cache.npz（裸块向量，分片续跑）。
"""
import json
from pathlib import Path

import numpy as np

from eval_retrieval import load_docs, chunk_section


def main() -> None:
    import torch
    torch.set_num_threads(6)
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path("corpus"))
    evals = [json.loads(x) for x in Path("eval.jsonl").read_text(encoding="utf-8").splitlines()]
    bare_chunks, chunk_doc = [], []
    for doc_id, text in docs.items():
        for c in chunk_section(text):
            bare_chunks.append(c)
            chunk_doc.append(doc_id)
    emb = SentenceTransformer("BAAI/bge-m3")
    q_emb = emb.encode([e["q"] for e in evals], normalize_embeddings=True,
                       batch_size=32, show_progress_bar=False)
    np.savez("runs/q-emb-cache.npz", q_emb=q_emb)
    print("q_emb saved", q_emb.shape, flush=True)
    bare_cache = Path("runs/bare-embed-cache.npz")
    if not bare_cache.exists():
        parts = []
        for s in range(0, len(bare_chunks), 132):
            part = Path(f"runs/bare-part-{s}.npy")
            if part.exists() and np.load(part).shape[0] == len(bare_chunks[s:s + 132]):
                parts.append(np.load(part))
            else:
                v = emb.encode(bare_chunks[s:s + 132], normalize_embeddings=True,
                               batch_size=16, show_progress_bar=False)
                np.save(part, v)
                parts.append(v)
            print(f"bare slice {s} done", flush=True)
        np.savez(bare_cache, c_emb=np.vstack(parts), chunk_doc=np.array(chunk_doc))
    print("bare cache ready", flush=True)


if __name__ == "__main__":
    main()

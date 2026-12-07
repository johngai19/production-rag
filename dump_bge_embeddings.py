#!/usr/bin/env python3
"""把 bge-m3 对 240 篇语料与 120 条查询的稠密向量导出为 npy 缓存，
供 Elasticsearch 对照在本机无模型缓存时复用同一批向量。
用法：python dump_bge_embeddings.py --corpus corpus --eval eval.jsonl --outdir emb-cache
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--outdir", default="emb-cache")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    docs = {p.stem: p.read_text(encoding="utf-8")
            for p in sorted(Path(args.corpus).rglob("*.md"))}
    doc_ids = list(docs.keys())
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer(args.model)
    c_emb = model.encode([docs[d] for d in doc_ids], normalize_embeddings=True,
                         show_progress_bar=False)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                         show_progress_bar=False)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "doc_emb.npy", c_emb)
    np.save(out / "query_emb.npy", q_emb)
    (out / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
    print("saved", c_emb.shape, q_emb.shape)


if __name__ == "__main__":
    main()

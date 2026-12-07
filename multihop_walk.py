#!/usr/bin/env python3
"""两跳问题走查：HY-K110 的 EK03 处置需要地脚螺栓复紧，扭矩现行值不在
规程里，在服务通告 NOT-003 中（且通告声明旧值作废）。

记录三组名次：单跳直问时 PRO-011 与 NOT-003 的名次；第一跳（故障问题）
的名次；第二跳（由第一跳处置文本抽出的实体组查询）的名次。

用法：python multihop_walk.py --corpus corpus --out runs/multihop.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/multihop.json")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(3)
    from sentence_transformers import SentenceTransformer

    docs = {}
    for p in sorted(Path(args.corpus).rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    doc_ids = list(docs)
    model = SentenceTransformer(args.model)

    # 与 eval_advanced.py 同一内容寻址缓存：整篇文档向量直接命中缓存。
    import hashlib
    cache_dir = Path("runs/emb-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def encode_cached(texts, tag):
        parts = []
        for s in range(0, len(texts), 128):
            part = texts[s:s + 128]
            h = hashlib.sha256("\n".join(part).encode()).hexdigest()[:16]
            cp = cache_dir / f"{tag}-{s}-{h}.npy"
            if cp.exists():
                parts.append(np.load(cp))
                continue
            vecs = model.encode(part, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            np.save(cp, vecs)
            parts.append(vecs)
        return np.vstack(parts)

    emb = encode_cached([docs[d] for d in doc_ids], "whole")

    def rank(q: str) -> list[str]:
        qe = model.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        return [doc_ids[i] for i in np.argsort(-(emb @ qe))]

    direct_q = "HY-K110 报故障码 EK03（振动值超限），处理时要复紧地脚螺栓，地脚螺栓的紧固扭矩应为多少？"
    hop1_q = "HY-K110 报故障码 EK03（振动值超限）应如何处理？"
    direct = rank(direct_q)
    hop1 = rank(hop1_q)
    fix_text = "按对角顺序复紧地脚螺栓，重新对中至 0.05 mm 以内"  # PRO-011 处理步骤原文
    entity = re.search(r"复紧(.+?)，", fix_text).group(1)
    hop2_q = f"HY-K110 {entity}紧固扭矩"
    hop2 = rank(hop2_q)
    res = {"direct_q": direct_q, "direct_top10": direct[:10],
           "direct_rank_PRO-011": direct.index("PRO-011") + 1,
           "direct_rank_NOT-003": direct.index("NOT-003") + 1,
           "hop1_q": hop1_q, "hop1_top5": hop1[:5], "hop1_rank_PRO-011": hop1.index("PRO-011") + 1,
           "hop1_fix_text": fix_text, "extracted_entity": entity,
           "hop2_q": hop2_q, "hop2_top5": hop2[:5], "hop2_rank_NOT-003": hop2.index("NOT-003") + 1,
           "answer": "210 N·m（NOT-003 新要求，通告声明原手册中低于此值的记载同时作废）"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

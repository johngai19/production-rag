#!/usr/bin/env python3
"""父子块修正口径：子块为句子、父块为句子所在的节。

eval_advanced.py 中的父子块组合（子块为节内 400 字片段）在本语料上退化：
节平均 81 字，400 字的子块切分对每节只产出一个子块，子块与父块同体。
本脚本换用句子作子块、节作父块，重新计算父子块的文档级与块级指标。
嵌入走 eval_advanced.py 的同一内容寻址缓存，全部命中时不产生新推理。

用法：python pc_fix.py --corpus corpus --eval eval.jsonl --out runs/parent-child.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/parent-child.json")
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import torch
    torch.set_num_threads(3)
    from sentence_transformers import SentenceTransformer
    from eval_advanced import load_docs, chunk_section, split_sentences, doc_metrics, agg

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer(args.model)

    cache_dir = Path("runs/emb-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def encode(texts, tag):
        parts = []
        for s in range(0, len(texts), 128):
            part = texts[s:s + 128]
            h = hashlib.sha256("\n".join(part).encode()).hexdigest()[:16]
            cp = cache_dir / f"{tag}-{s}-{h}.npy"
            if cp.exists():
                parts.append(np.load(cp))
            else:
                vecs = model.encode(part, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
                np.save(cp, vecs)
                parts.append(vecs)
        return np.vstack(parts)

    # 子块：句子；父块：该句所在的节。同一节在不同文档中以 (doc_id, 节序) 唯一标识。
    child_texts, child_parent, child_doc = [], [], []
    parent_texts: dict[tuple, str] = {}
    for doc_id, text in docs.items():
        for si, section in enumerate(chunk_section(text)):
            key = (doc_id, si)
            parent_texts[key] = section
            for sent in split_sentences(section):
                child_texts.append(sent)
                child_parent.append(key)
                child_doc.append(doc_id)
    print(f"children={len(child_texts)} parents={len(parent_texts)}", flush=True)

    child_emb = encode(child_texts, "sent")
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True, show_progress_bar=False)

    per_q = []
    for qi, e in enumerate(evals):
        order = list(np.argsort(-(child_emb @ q_emb[qi])))
        parent_order, seen = [], set()
        ranked_docs, seen_d = [], set()
        for u in order:
            if child_parent[u] not in seen:
                seen.add(child_parent[u])
                parent_order.append(child_parent[u])
            if child_doc[u] not in seen_d:
                seen_d.add(child_doc[u])
                ranked_docs.append(child_doc[u])
        gold_parents = {k for k, t in parent_texts.items()
                        if k[0] in e["gold"] and e["answer"] in t}
        unit = {"R@1": 1.0 if parent_order and parent_order[0] in gold_parents else 0.0,
                "R@5": 1.0 if any(k in gold_parents for k in parent_order[:5]) else 0.0,
                "R@10": 1.0 if any(k in gold_parents for k in parent_order[:10]) else 0.0,
                "MRR": next((1.0 / (i + 1) for i, k in enumerate(parent_order) if k in gold_parents), 0.0)}
        per_q.append({"qid": e["qid"], "type": e["type"], "doc": doc_metrics(ranked_docs, e["gold"]),
                      "unit": unit})
    keys = ("R@1", "R@5", "R@10", "MRR")
    summary = {"children": len(child_texts), "parents": len(parent_texts)}
    for level in ("doc", "unit"):
        summary[level] = {}
        for scope in ("all", "fact", "fault", "version"):
            rows = [q[level] for q in per_q if scope == "all" or q["type"] == scope]
            summary[level][scope] = agg(rows, keys)
    out = {"model": args.model, "parent_child_sentence_section": summary,
           "per_q": per_q}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""扩展对照实验（第 3、4 章共用）：

- dims：bge-m3 向量截断到 512/256/128/64 维（截断后重新归一化）的召回代价曲线。
- xling：英文查询（eval_en.jsonl）检索中文语料，三模型对照。
- semantic-sweep：语义切分阈值 0.45/0.55/0.65 × 两模型（bge-m3、bge-small-zh-v1.5）。

切分统一为按节切分加标题前置（dims、xling）；指标口径同 eval_chunking2.py。

用法：python eval_extra.py <dims|xling|semantic-sweep> --out runs/<...>.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from eval_chunking2 import (chunk_section_title, chunk_semantic, load_docs,
                            metrics, norm, split_sentences)


def build_chunks(docs):
    chunks, chunk_doc, embed_texts = [], [], []
    for did, text in docs.items():
        for c, s, e, emb in chunk_section_title(text):
            chunks.append(c)
            chunk_doc.append(did)
            embed_texts.append(emb)
    return chunks, chunk_doc, embed_texts


def gold_sets(evals, chunks, chunk_doc):
    out = []
    for e in evals:
        ans = norm(e["answer"])
        out.append({i for i, (c, d) in enumerate(zip(chunks, chunk_doc))
                    if d in e["gold"] and ans in norm(c)})
    return out


def evaluate(c_emb, q_emb, evals, chunk_doc, golds):
    per_q = []
    for qi, e in enumerate(evals):
        order = np.argsort(-(c_emb @ q_emb[qi]))
        cf = [1 if int(i) in golds[qi] else 0 for i in order]
        best = {}
        for i in order:
            d = chunk_doc[int(i)]
            if d not in best:
                best[d] = len(best)
        df = [1 if d in e["gold"] else 0 for d in sorted(best, key=lambda d: best[d])]
        cm, dm = metrics(cf), metrics(df)
        if cm and dm:
            per_q.append({"type": e["type"], "chunk": cm, "doc": dm})

    def agg(rows, level):
        return {k: round(float(np.mean([r[level][k] for r in rows])), 4)
                for k in ("R@1", "R@5", "R@10", "MRR")}

    out = {}
    for level in ("chunk", "doc"):
        out[level] = {"all": agg(per_q, level)}
        for scope in ("fact", "fault", "version"):
            rows = [q for q in per_q if q["type"] == scope]
            if rows:
                out[level][scope] = agg(rows, level)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["dims", "xling", "semantic-sweep"])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    results = {}

    if args.task == "dims":
        model = SentenceTransformer("BAAI/bge-m3")
        chunks, chunk_doc, embed_texts = build_chunks(docs)
        golds = gold_sets(evals, chunks, chunk_doc)
        c_full = model.encode(embed_texts, normalize_embeddings=True, batch_size=32,
                              show_progress_bar=False)
        q_full = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                              show_progress_bar=False)
        for dim in (1024, 512, 256, 128, 64):
            def cut(v):
                w = v[:, :dim].copy()
                return w / np.linalg.norm(w, axis=1, keepdims=True)
            results[str(dim)] = evaluate(cut(c_full), cut(q_full), evals, chunk_doc, golds)
            print(f"[dim {dim}] chunkR@5={results[str(dim)]['chunk']['all']['R@5']} "
                  f"docR@5={results[str(dim)]['doc']['all']['R@5']}", flush=True)

    elif args.task == "xling":
        chunks, chunk_doc, embed_texts = build_chunks(docs)
        golds = gold_sets(evals, chunks, chunk_doc)
        for name in ("BAAI/bge-m3", "BAAI/bge-large-zh-v1.5", "BAAI/bge-small-zh-v1.5"):
            model = SentenceTransformer(name)
            c_emb = model.encode(embed_texts, normalize_embeddings=True, batch_size=32,
                                 show_progress_bar=False)
            q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                                 show_progress_bar=False)
            results[name] = evaluate(c_emb, q_emb, evals, chunk_doc, golds)
            print(f"[{name}] chunkR@5={results[name]['chunk']['all']['R@5']} "
                  f"docR@5={results[name]['doc']['all']['R@5']}", flush=True)
            del model

    elif args.task == "semantic-sweep":
        for name in ("BAAI/bge-m3", "BAAI/bge-small-zh-v1.5"):
            model = SentenceTransformer(name)
            all_sents, index = [], []
            for did, text in docs.items():
                sents = split_sentences(text)
                index.append((did, len(sents)))
                all_sents.extend(sents)
            embs = model.encode(all_sents, normalize_embeddings=True, batch_size=32,
                                show_progress_bar=False)
            sent_cache, p = {}, 0
            for did, n in index:
                sent_cache[did] = embs[p:p + n]
                p += n
            q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                                 show_progress_bar=False)
            results[name] = {}
            for thr in (0.45, 0.55, 0.65):
                chunks, chunk_doc = [], []
                for did, text in docs.items():
                    for c, s, e in chunk_semantic(text, sent_cache[did], thr):
                        chunks.append(c)
                        chunk_doc.append(did)
                golds = gold_sets(evals, chunks, chunk_doc)
                c_emb = model.encode(chunks, normalize_embeddings=True, batch_size=32,
                                     show_progress_bar=False)
                r = evaluate(c_emb, q_emb, evals, chunk_doc, golds)
                r["chunks"] = len(chunks)
                results[name][str(thr)] = r
                print(f"[{name} thr={thr}] chunks={len(chunks)} chunkR@5={r['chunk']['all']['R@5']} "
                      f"docR@5={r['doc']['all']['R@5']}", flush=True)
            del model

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

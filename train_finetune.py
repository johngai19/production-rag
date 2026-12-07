#!/usr/bin/env python3
"""嵌入微调对照：以 facts.jsonl 派生训练对（问题模板改写 → 金标节文本），
难负例取同型号异事项、同事项异版本的节文本，用 MultipleNegativesRankingLoss
对 bge-small-zh-v1.5 做小步数微调，比较微调前后在评估集上的块级与文档级指标。

训练对与评估集的问题不重叠：训练问句用与 gen_eval.py 不同的措辞模板生成。

用法：python train_finetune.py --out runs/finetune-small.json --epochs 3
产出微调后模型目录 models/bge-small-zh-ft/（不进版本库）。
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from eval_chunking2 import chunk_section_title, load_docs, metrics, norm

TEMPLATES = [
    "{p}的{it}应在什么周期执行？",
    "请查{p}{it}的标准周期",
    "{p}做{it}的间隔是多久？",
    "{p}的{it}间隔时间是多少？",
]


def build_pairs(docs, facts, rng):
    sec_text = {}
    for did, text in docs.items():
        for c, s, e, emb in chunk_section_title(text):
            if norm("周期") in norm(c) or norm("每") in norm(c):
                sec_text.setdefault(did, emb)
    pairs, negs = [], []
    maint = [f for f in facts if f["kind"] == "maint"]
    for f in maint:
        pos = sec_text.get(f["doc_id"])
        if not pos:
            continue
        q = rng.choice(TEMPLATES).format(p=f["product"], it=f["item"])
        # 难负例：同型号异事项、同事项异版本
        hard = [g for g in maint if g["doc_id"] != f["doc_id"] and
                ((g["product"] == f["product"] and g["item"] != f["item"]) or
                 (g["item"] == f["item"] and g["version"] != f["version"]))]
        neg_texts = [sec_text[g["doc_id"]] for g in rng.sample(hard, min(2, len(hard)))
                     if g["doc_id"] in sec_text]
        if neg_texts:
            pairs.append((q, pos))
            negs.append(neg_texts)
    return pairs, negs


def evaluate(model, docs, evals):
    chunks, chunk_doc, embed_texts = [], [], []
    for did, text in docs.items():
        for c, s, e, emb in chunk_section_title(text):
            chunks.append(c)
            chunk_doc.append(did)
            embed_texts.append(emb)
    golds = []
    for e in evals:
        ans = norm(e["answer"])
        golds.append({i for i, (c, d) in enumerate(zip(chunks, chunk_doc))
                      if d in e["gold"] and ans in norm(c)})
    c_emb = model.encode(embed_texts, normalize_embeddings=True, batch_size=32,
                         show_progress_bar=False)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True,
                         show_progress_bar=False)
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
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--base", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", default="runs/finetune-small.json")
    ap.add_argument("--model-out", default="models/bge-small-zh-ft")
    args = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer,
                                       SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments)
    from sentence_transformers.losses import MultipleNegativesRankingLoss

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = random.Random(20261207)
    pairs, negs = build_pairs(docs, facts, rng)
    print(f"train pairs={len(pairs)}", flush=True)

    model = SentenceTransformer(args.base)
    before = evaluate(model, docs, evals)
    print(f"[before] chunkR@5={before['chunk']['all']['R@5']} docR@5={before['doc']['all']['R@5']}", flush=True)

    ds = Dataset.from_dict({
        "anchor": [p[0] for p in pairs],
        "positive": [p[1] for p in pairs],
        "negative": [n[0] for n in negs],
    })
    loss = MultipleNegativesRankingLoss(model=model)
    targs = SentenceTransformerTrainingArguments(
        output_dir="models/ft-tmp",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        save_strategy="no",
        report_to=[],
        seed=20261207,
    )
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds, loss=loss)
    trainer.train()
    model.save(args.model_out)

    after = evaluate(model, docs, evals)
    print(f"[after] chunkR@5={after['chunk']['all']['R@5']} docR@5={after['doc']['all']['R@5']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"base": args.base, "pairs": len(pairs), "epochs": args.epochs,
         "before": before, "after": after}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

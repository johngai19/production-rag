#!/usr/bin/env python3
"""摘要索引与假设问题索引评估，并构造口语化改写问题子集做对照。

对照对象（文档级 Recall@1/5、MRR）：
- section 基线（结构切分，稠密检索）
- summary：只用摘要文本建索引，命中后映射回文档
- hypq：只用假设问题建索引（每篇 3 条），命中后映射回文档
评估集：原始 120 条 + 改写子集 30 条（由事实表按口语模板派生，措辞与
文档原文错开：周期问「多久做一次」、扭矩问「拧到多少牛米」等）。

用法：python eval_gen_index.py --corpus corpus --eval eval.jsonl \
        --gen-index runs/gen-index-source.json --out runs/gen-index.json
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np


def doc_metrics(ranked, gold):
    gold_set = set(gold)
    out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = len(gold_set & set(ranked[:kk])) / len(gold_set)
    out["MRR"] = next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gold_set), 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--gen-index", default="runs/gen-index-source.json")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/gen-index.json")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(3)
    from sentence_transformers import SentenceTransformer

    docs = {}
    for p in sorted(Path(args.corpus).rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    gen = json.loads(Path(args.gen_index).read_text(encoding="utf-8"))

    # 改写子集：与 gen_eval.py 同种子同抽样口径，模板换口语说法
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = random.Random(20261206)
    maint = [f for f in facts if f["kind"] == "maint" and f["version"] == "V3.0"]
    torque = [f for f in facts if f["kind"] == "torque"]
    faults = [f for f in facts if f["kind"] == "fault"]
    para = []
    for f in rng.sample(maint, 10):
        para.append({"q": f"{f['product']}的{f['item']}，多久做一次？", "gold": [f["doc_id"]],
                     "type": "fact", "answer": f"{f['value']} {f['unit']}"})
    for f in rng.sample(torque, 10):
        para.append({"q": f"{f['product']}的{f['part']}要拧到多少牛米？", "gold": [f["doc_id"]],
                     "type": "fact", "answer": f"{f['value']} N·m"})
    for f in rng.sample(faults, 10):
        para.append({"q": f"{f['product']}出现{f['code']}报警怎么办？", "gold": [f["doc_id"]],
                     "type": "fault", "answer": f["fix"]})
    for i, q in enumerate(para, 1):
        q["qid"] = f"P{i:02d}"

    model = SentenceTransformer(args.model)

    # 与 eval_advanced.py 同一内容寻址缓存：分块哈希命中时不产生新推理，
    # section 块与第 11、13 章其他实验共用同一批向量。
    cache_dir = Path("runs/emb-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def encode(texts, tag):
        import hashlib
        parts = []
        for s in range(0, len(texts), 128):
            part = texts[s:s + 128]
            h = hashlib.sha256("\n".join(part).encode()).hexdigest()[:16]
            cp = cache_dir / f"{tag}-{s}-{h}.npy"
            if cp.exists():
                parts.append(np.load(cp))
                print(f"encode {tag}[{s}]: cache hit", flush=True)
                continue
            vecs = model.encode(part, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
            np.save(cp, vecs)
            parts.append(vecs)
            print(f"encode {tag}[{s}]: done", flush=True)
        return np.vstack(parts)

    def chunk_section(text):
        return [p for p in re.split(r"\n(?=## )", text) if p.strip()]

    sec_units, sec_doc = [], []
    sum_units, sum_doc = [], []
    hyp_units, hyp_doc = [], []
    for doc_id, text in docs.items():
        for s in chunk_section(text):
            sec_units.append(s)
            sec_doc.append(doc_id)
        sum_units.append(gen[doc_id]["summary"])
        sum_doc.append(doc_id)
        for q in gen[doc_id]["questions"]:
            hyp_units.append(q)
            hyp_doc.append(doc_id)

    indexes = {"section": (encode(sec_units, "sec"), sec_doc),
               "summary": (encode(sum_units, "sum"), sum_doc),
               "hypq": (encode(hyp_units, "hyp"), hyp_doc)}

    def run(qitems, qtag):
        q_emb = encode([e["q"] for e in qitems], qtag)
        res = {}
        for name, (emb, unit_doc) in indexes.items():
            per_q = []
            for qi, e in enumerate(qitems):
                order = list(np.argsort(-(emb @ q_emb[qi])))
                ranked, seen = [], set()
                for u in order:
                    if unit_doc[u] not in seen:
                        seen.add(unit_doc[u])
                        ranked.append(unit_doc[u])
                per_q.append({"qid": e["qid"], **doc_metrics(ranked, e["gold"]),
                              "gold_rank": next((i + 1 for i, d in enumerate(ranked) if d in e["gold"]), None)})
            keys = ("R@1", "R@5", "R@10", "MRR")
            res[name] = {"agg": {k: round(float(np.mean([r[k] for r in per_q])), 4) for k in keys},
                         "per_q": per_q}
            print(f"{name}: R@1={res[name]['agg']['R@1']} R@5={res[name]['agg']['R@5']} MRR={res[name]['agg']['MRR']}")
        return res

    print("== original 120 ==")
    orig = run(evals, "gq120")
    print("== paraphrase 30 ==")
    par = run(para, "gq30")
    out = {"model": args.model, "original": orig, "paraphrase": par, "paraphrase_set": para}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

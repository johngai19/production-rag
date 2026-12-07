#!/usr/bin/env python3
"""专项切分对照：通用切分（固定 200、递归 400）与专项切分在表格/列表/条文
三类文档上的块级与文档级指标。专项切分规则：表格按数据行切分并逐块重复
表头行；编号列表按条目切分；条文按「第X条」切分；其余文本退回按节切分。
金标块口径：块出自金标文档且包含 gold_line（条目原文）。

用法：python eval_special.py --data special --out runs/special-chunking.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from eval_chunking2 import chunk_fixed, chunk_recursive, chunk_section, metrics, norm


def chunk_special(text):
    out = []
    for sec, s, e in chunk_section(text):
        lines = [ln for ln in sec.split("\n") if ln.strip()]
        header = [ln for ln in lines if ln.startswith("|")][:2]
        data_rows = [ln for ln in lines if ln.startswith("|")][2:]
        items = [ln for ln in lines if re.match(r"\d+\.\s", ln.strip())]
        clauses = re.split(r"\n(?=第.条\s)", sec)
        clauses = [c for c in clauses if c.strip()]
        if data_rows:
            head_text = "\n".join(header)
            title = lines[0] if lines else ""
            for r in data_rows:
                out.append(f"{title}\n{head_text}\n{r}")
        elif len(items) >= 2:
            title = lines[0] if lines else ""
            out.extend(f"{title}\n{it}" for it in items)
        elif len(clauses) >= 2 and clauses[0].strip().startswith("第"):
            title = lines[0] if lines else ""
            out.extend(f"{title}\n{c.strip()}" for c in clauses)
        else:
            out.append(sec)
    return out


STRATS = {
    "fixed200": lambda t: [c for c, _, _ in chunk_fixed(t, 200, 0)],
    "recursive400": lambda t: [c for c, _, _ in chunk_recursive(t, 400, 80)],
    "section": lambda t: [c for c, _, _ in chunk_section(t)],
    "special": chunk_special,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="special")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/special-chunking.json")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    root = Path(args.data)
    docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted((root / "corpus").glob("*.md"))}
    evals = [json.loads(x) for x in (root / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer(args.model)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True, show_progress_bar=False)

    results = {}
    for name, fn in STRATS.items():
        chunks, chunk_doc = [], []
        for did, text in docs.items():
            for c in fn(text):
                chunks.append(c)
                chunk_doc.append(did)
        golds = []
        for e in evals:
            gl = norm(e["gold_line"])
            golds.append({i for i, (c, d) in enumerate(zip(chunks, chunk_doc))
                          if d in e["gold"] and gl in norm(c)})
        cov = sum(1 for g in golds if g)
        c_emb = model.encode(chunks, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        per_q = []
        for qi, e in enumerate(evals):
            if not golds[qi]:
                continue
            order = np.argsort(-(c_emb @ q_emb[qi]))
            cf = [1 if int(i) in golds[qi] else 0 for i in order]
            best = {}
            for i in order:
                d = chunk_doc[int(i)]
                if d not in best:
                    best[d] = len(best)
            df = [1 if d in e["gold"] else 0 for d in sorted(best, key=lambda d: best[d])]
            per_q.append({"type": e["type"], "chunk": metrics(cf), "doc": metrics(df)})

        def agg(rows, level):
            return {k: round(float(np.mean([r[level][k] for r in rows])), 4)
                    for k in ("R@1", "R@5", "R@10", "MRR")} if rows else None

        entry = {"chunks": len(chunks), "gold_coverage": cov, "agg": {}}
        for level in ("chunk", "doc"):
            entry["agg"][level] = {"all": agg(per_q, level)}
            for scope in ("table", "list", "clause"):
                entry["agg"][level][scope] = agg([q for q in per_q if q["type"] == scope], level)
        results[name] = entry
        print(f"[{name}] chunks={len(chunks)} cov={cov} chunkR@5={entry['agg']['chunk']['all']['R@5']} "
              f"docR@5={entry['agg']['doc']['all']['R@5']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

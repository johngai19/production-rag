#!/usr/bin/env python3
"""第16章租户隔离实测（整篇切分版）：240 篇文档整篇一块，查询批量嵌入。
文档编号末位奇数=租户乙，偶数=租户甲。以甲身份查询乙的金标问题 30 条，
比较无过滤与元数据前置过滤时乙文档进入前 10 名的比例；另查甲的金标问题 30 条，
记录过滤后金标仍在前 5 的比例。
"""
import json, os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from pathlib import Path
import numpy as np

BASE = Path.home() / "rag2" / "code"

def rank_docs(scores, chunk_doc):
    best = {}
    for s, d in zip(scores, chunk_doc):
        if d not in best or s > best[d]:
            best[d] = float(s)
    return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]

def main():
    from sentence_transformers import SentenceTransformer
    docs = {}
    for p in sorted((BASE / "corpus").rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    evals = [json.loads(x) for x in (BASE / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    doc_ids = list(docs)
    model = SentenceTransformer("BAAI/bge-m3")
    c_emb = model.encode([docs[d] for d in doc_ids], batch_size=64,
                         normalize_embeddings=True, show_progress_bar=False)
    print("chunks encoded", len(doc_ids), flush=True)
    tenant = {did: ("B" if int(did.split("-")[1]) % 2 == 1 else "A") for did in doc_ids}
    allowed_a = {d for d, t in tenant.items() if t == "A"}
    mask = np.array([d in allowed_a for d in doc_ids])
    b_qs = [e for e in evals if tenant[e["gold"][0]] == "B"][:30]
    a_qs = [e for e in evals if tenant[e["gold"][0]] == "A"][:30]
    qs = b_qs + a_qs
    q_emb = model.encode([e["q"] for e in qs], batch_size=64,
                         normalize_embeddings=True, show_progress_bar=False)
    def retrieve(i, filtered):
        scores = c_emb @ q_emb[i]
        if filtered:
            scores = np.where(mask, scores, -1e9)
        return rank_docs(scores, doc_ids)
    leak_raw = sum(int(any(tenant[d] == "B" for d in retrieve(i, False)[:10])) for i in range(len(b_qs)))
    leak_f = sum(int(any(tenant[d] == "B" for d in retrieve(i, True)[:10])) for i in range(len(b_qs)))
    off = len(b_qs)
    kept_f = sum(int(qs[off + j]["gold"][0] in retrieve(off + j, True)[:5]) for j in range(len(a_qs)))
    kept_r = sum(int(qs[off + j]["gold"][0] in retrieve(off + j, False)[:5]) for j in range(len(a_qs)))
    out = {"chunking": "whole", "n_docs": len(doc_ids), "n_b_queries": len(b_qs),
           "leak_top10_no_filter": leak_raw, "leak_top10_filtered": leak_f,
           "n_a_queries": len(a_qs), "a_gold_in_top5_filtered": kept_f,
           "a_gold_in_top5_no_filter": kept_r}
    (BASE / "runs" / "tenant-ch16.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))

if __name__ == "__main__":
    main()

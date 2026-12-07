#!/usr/bin/env python3
"""第15章实验：批量吞吐、向量量化对召回的影响、单查询延迟拆解。
环境：本地工作站 CPU, OMP_NUM_THREADS=6, bge-m3 fp32, section 切分 1056 块, 评估集 120 条。
"""
import json, os, re, time
os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "runs"

def load_docs():
    docs = {}
    for p in sorted((BASE / "corpus").rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    return docs

def chunk_section(text):
    return [p for p in re.split(r"\n(?=## )", text) if p.strip()]

def metrics(ranked, gold):
    gs = set(gold); out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = len(gs & set(ranked[:kk])) / len(gs)
    out["MRR"] = next((1.0/(i+1) for i, d in enumerate(ranked) if d in gs), 0.0)
    return out

def rank_docs(scores, chunk_doc):
    best = {}
    for s, d in zip(scores, chunk_doc):
        if d not in best or s > best[d]:
            best[d] = float(s)
    return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]

def agg(per_q):
    return {k: round(float(np.mean([r[k] for r in per_q])), 4) for k in ("R@1","R@5","R@10","MRR")}

def main():
    import torch; torch.set_num_threads(6)
    from sentence_transformers import SentenceTransformer
    docs = load_docs()
    evals = [json.loads(x) for x in (BASE / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    chunks, chunk_doc = [], []
    for did, text in docs.items():
        for c in chunk_section(text):
            chunks.append(c); chunk_doc.append(did)
    model = SentenceTransformer("BAAI/bge-m3")
    print("loaded docs", flush=True)
    result = {"env": {"threads": 6, "model": "BAAI/bge-m3", "chunks": len(chunks), "queries": len(evals)}}

    # 1) 批量大小与吞吐：取前 256 块，预热 1 批后计时
    thr = {}
    for bs, n in ((1, 8), (8, 64), (32, 256), (64, 256), (128, 256)):
        sample = chunks[:n]
        model.encode(sample[:bs], normalize_embeddings=True, show_progress_bar=False)
        t0 = time.perf_counter()
        model.encode(sample, batch_size=bs, normalize_embeddings=True, show_progress_bar=False)
        dt = time.perf_counter() - t0
        thr[str(bs)] = {"n_chunks": n, "seconds": round(dt, 3), "chunks_per_sec": round(n/dt, 2)}
        print("bs done", bs, thr[str(bs)], flush=True)
    result["batch_throughput"] = thr
    print("batch done", thr, flush=True)

    # 全量嵌入（fp32 基准）
    c_emb = model.encode(chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q_emb = model.encode([e["q"] for e in evals], batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    # 2) 量化：fp32 / fp16 / int8 标量量化（逐维 min-max）/ 二值
    def quant_int8(x):
        lo, hi = x.min(axis=0), x.max(axis=0)
        scale = (hi - lo) / 255.0; scale[scale == 0] = 1.0
        q = np.round((x - lo) / scale).astype(np.uint8)
        return (q.astype(np.float32) * scale + lo)
    variants = {
        "fp32": (c_emb, q_emb),
        "fp16": (c_emb.astype(np.float16).astype(np.float32), q_emb.astype(np.float16).astype(np.float32)),
        "int8": (quant_int8(c_emb), quant_int8(q_emb)),
    }
    qres = {}
    for name, (ce, qe) in variants.items():
        ce_n = ce / np.linalg.norm(ce, axis=1, keepdims=True)
        qe_n = qe / np.linalg.norm(qe, axis=1, keepdims=True)
        per_q = [metrics(rank_docs(ce_n @ qe_n[i], chunk_doc), e["gold"]) for i, e in enumerate(evals)]
        qres[name] = agg(per_q)
    qres["index_bytes"] = {"fp32": int(c_emb.nbytes), "fp16": int(c_emb.astype(np.float16).nbytes),
                           "int8": int(len(chunks) * c_emb.shape[1])}
    result["quantization_recall"] = qres
    print("quant done", qres, flush=True)

    # 3) 单查询延迟拆解（30 条查询，逐段计时，中位数与 P95）
    from rank_bm25 import BM25Okapi
    def tokenize(s):
        return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", s.lower())
    bm25 = BM25Okapi([tokenize(c) for c in chunks])
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
    qs = evals[:12]
    seg = {"embed": [], "dense_search": [], "bm25": [], "rerank20": []}
    for e in qs:
        t0 = time.perf_counter(); qe1 = model.encode([e["q"]], normalize_embeddings=True, show_progress_bar=False); seg["embed"].append(time.perf_counter()-t0)
        t0 = time.perf_counter(); ranked = rank_docs(c_emb @ qe1[0], chunk_doc); seg["dense_search"].append(time.perf_counter()-t0)
        t0 = time.perf_counter(); bm25.get_scores(tokenize(e["q"])); seg["bm25"].append(time.perf_counter()-t0)
        top_chunks = []
        seen = set()
        for d in ranked[:20]:
            for c, cd in zip(chunks, chunk_doc):
                if cd == d and c not in seen:
                    top_chunks.append(c); seen.add(c); break
        t0 = time.perf_counter(); reranker.predict([(e["q"], c) for c in top_chunks], show_progress_bar=False); seg["rerank20"].append(time.perf_counter()-t0)
    def stats(v):
        a = np.array(v) * 1000
        return {"median_ms": round(float(np.median(a)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2)}
    result["latency_segments_12q"] = {k: stats(v) for k, v in seg.items()}
    OUT.mkdir(exist_ok=True)
    (OUT / "perf-ch15.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

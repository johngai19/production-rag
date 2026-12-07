#!/usr/bin/env python3
"""HyDE 定版补算：generations 文件里 HyDE 文本经两轮补生成后已全部非空，
本脚本只编码发生变化的 HyDE 文本，其余复用 query-embed-cache，
重算 hyde_only 与 hyde_fused_with_original 并回写 query-processing.json。
同时把 llm_call_stats 合并为两轮生成的完整口径（见 STATS 常量，
数值来自两轮生成的日志统计）。

用法：python hyde_final.py
"""
import json
from pathlib import Path

import numpy as np

from eval_retrieval import load_docs, chunk_section, metrics, rank_docs_rrf
from query_eval2 import agg, tokenize  # noqa: F401  (复用聚合与分词口径)

STATS = {
    "rewrite": {"calls": 120, "latency_mean_s": 1.131, "latency_p50_s": 0.995,
                "latency_p95_s": 1.89},
    "multiquery": {"calls": 240, "latency_mean_s": 2.165, "latency_p50_s": 2.099,
                   "latency_p95_s": 2.977},
    "hyde": {"calls": 107, "latency_mean_s": 4.16, "latency_p50_s": 3.558,
             "latency_p95_s": 7.481,
             "note": "第二轮补生成（加大输出上限）的成功调用统计；第一轮多数响应因推理占满输出上限返回空文本"},
    "decompose": {"calls": 28, "latency_mean_s": 1.059, "latency_p50_s": 1.017,
                  "latency_p95_s": 1.575},
    "extract": {"calls": 120, "latency_mean_s": 0.923, "latency_p50_s": 0.873,
                "latency_p95_s": 1.318},
}


def main() -> None:
    import torch
    torch.set_num_threads(6)
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path("corpus"))
    chunks, chunk_doc = [], []
    for doc_id, text in docs.items():
        title = text.splitlines()[0].lstrip("# ").strip()
        for c in chunk_section(text):
            chunks.append(f"{title}\n{c}")
            chunk_doc.append(doc_id)
    c_emb = np.load("runs/embed-cache.npz")["c_emb"]
    qz = np.load("runs/query-embed-cache.npz", allow_pickle=True)
    qmap = {t: qz["emb"][i] for i, t in enumerate(qz["texts"])}

    evals = [json.loads(x) for x in Path("eval.jsonl").read_text(encoding="utf-8").splitlines()]
    gen = json.loads(Path("runs/query-generations.json").read_text(encoding="utf-8"))
    missing = [gen["hyde"][e["qid"]] for e in evals
               if gen["hyde"][e["qid"]] not in qmap]
    print("hyde texts to encode:", len(missing), flush=True)
    if missing:
        model = SentenceTransformer("BAAI/bge-m3")
        vecs = model.encode(missing, normalize_embeddings=True, batch_size=32,
                            show_progress_bar=False)
        for t, v in zip(missing, vecs):
            qmap[t] = v

    def rank_from_scores(scores):
        best: dict[str, float] = {}
        for s, d in zip(scores, chunk_doc):
            if d not in best or s > best[d]:
                best[d] = float(s)
        return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]

    def dense(text):
        return rank_from_scores(c_emb @ qmap[text])

    def evaluate(items, rank_fn):
        rows = []
        for e in items:
            m = metrics(rank_fn(e), e["gold"])
            m["type"] = e["type"]
            rows.append(m)
        return rows

    out_path = Path("runs/query-processing.json")
    results = json.loads(out_path.read_text(encoding="utf-8"))
    results["hyde_only"] = agg(evaluate(evals, lambda e: dense(gen["hyde"][e["qid"]])))
    results["hyde_fused_with_original"] = agg(evaluate(
        evals, lambda e: rank_docs_rrf([dense(e["q"]), dense(gen["hyde"][e["qid"]])])))
    results["hyde_example"] = {"q": evals[1]["q"],
                               "hypothetical": gen["hyde"][evals[1]["qid"]]}
    results["llm_call_stats"] = STATS
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"hyde_only": results["hyde_only"]["all"],
                      "hyde_fused": results["hyde_fused_with_original"]["all"]},
                     ensure_ascii=False, indent=2))
    print("hyde example:", results["hyde_example"]["hypothetical"][:200])


if __name__ == "__main__":
    main()

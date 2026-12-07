#!/usr/bin/env python3
"""查询处理实验的评估阶段：读 query_gen.py 的生成结果，批量编码后离线复算全部指标。

所有查询文本（原问、口语问、改写、扩展、假设文档、子问题）先统一批量编码
（分片落盘、可续跑），再用缓存的块向量与 BM25 逐项计算，避免逐条编码的开销。

用法：python query_eval2.py --out runs/query-processing.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval_retrieval import load_docs, chunk_section, metrics, rank_docs_rrf

PRODUCT_RE = re.compile(r"HY-[A-Z]\d+")
VERSION_RE = re.compile(r"V\d+\.\d+")
FAULT_RE = re.compile(r"[A-Z]{2}\d{2}")
TYPE_BY_PREFIX = {"MAN": "manual", "PRO": "procedure", "NOT": "notice"}


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", s.lower())


def agg(rows: list[dict], types=("fact", "fault", "version")) -> dict:
    out = {}
    for scope in ("all",) + types:
        sel = [r for r in rows if scope == "all" or r["type"] == scope]
        if sel:
            out[scope] = {k: round(float(np.mean([r[k] for r in sel])), 4)
                          for k in ("R@1", "R@5", "R@10", "MRR")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--variants", default="runs/query-variants.json")
    ap.add_argument("--generations", default="runs/query-generations.json")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--cache", default="runs/embed-cache.npz")
    ap.add_argument("--qcache", default="runs/query-embed-cache.npz")
    ap.add_argument("--out", default="runs/query-processing.json")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(6)
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    facts = {}
    for line in Path(args.corpus, "facts.jsonl").read_text(encoding="utf-8").splitlines():
        f = json.loads(line)
        facts[f["doc_id"]] = f

    def doc_version(doc_id: str):
        if "version" in facts[doc_id]:
            return facts[doc_id]["version"]
        m = re.search(r"版本：(V[\d.]+)", docs[doc_id])
        return m.group(1) if m else None

    doc_meta = {d: {"product": facts[d]["product"], "version": doc_version(d),
                    "type": TYPE_BY_PREFIX[d.split("-")[0]]} for d in docs}

    chunks, chunk_doc = [], []
    for doc_id, text in docs.items():
        title = text.splitlines()[0].lstrip("# ").strip()
        for c in chunk_section(text):
            chunks.append(f"{title}\n{c}")
            chunk_doc.append(doc_id)
    z = np.load(args.cache)
    c_emb = z["c_emb"]
    assert list(z["chunk_doc"]) == chunk_doc
    bm25 = BM25Okapi([tokenize(c) for c in chunks])

    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    variants = json.loads(Path(args.variants).read_text(encoding="utf-8"))
    colloq, composite = variants["colloquial"], variants["composite"]
    gen = json.loads(Path(args.generations).read_text(encoding="utf-8"))

    # ---- 收集全部待编码文本并批量编码（分片续跑） ----
    texts: list[str] = []

    def reg(t: str) -> str:
        if t not in texts:
            texts.append(t)
        return t

    for e in evals:
        reg(e["q"])
    for e in colloq:
        reg(e["q"])
    for v in gen["rewrite"].values():
        reg(v)
    for group in ("multiquery_original", "multiquery_colloquial"):
        for qs in gen[group].values():
            for t in qs:
                reg(t)
    for v in gen["hyde"].values():
        reg(v)
    for subs in gen["decompose"].values():
        for t in subs:
            reg(t)
    for e in composite:
        reg(e["q"])
    print(f"texts to encode: {len(texts)}", flush=True)

    q_path = Path(args.qcache)
    q_emb_map = {}
    if q_path.exists():
        qz = np.load(q_path, allow_pickle=True)
        q_emb_map = {t: qz["emb"][i] for i, t in enumerate(qz["texts"])}
    missing = [t for t in texts if t not in q_emb_map]
    if missing:
        emb_model = SentenceTransformer(args.model)
        SLICE = 128
        for s in range(0, len(missing), SLICE):
            part = Path(f"runs/qemb2-part-{s}.npy")
            if part.exists() and np.load(part).shape[0] == len(missing[s:s + SLICE]):
                vecs = np.load(part)
            else:
                vecs = emb_model.encode(missing[s:s + SLICE], normalize_embeddings=True,
                                        batch_size=32, show_progress_bar=False)
                np.save(part, vecs)
            for i, t in enumerate(missing[s:s + SLICE]):
                q_emb_map[t] = vecs[i]
            print(f"encoded slice {s}", flush=True)
        np.savez(q_path, emb=np.array([q_emb_map[t] for t in texts]),
                 texts=np.array(texts))
    print("embeddings ready", flush=True)

    def rank_from_scores(scores: np.ndarray, allowed: set[str] | None = None) -> list[str]:
        best: dict[str, float] = {}
        for s, d in zip(scores, chunk_doc):
            if allowed is not None and d not in allowed:
                continue
            if d not in best or s > best[d]:
                best[d] = float(s)
        return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]

    def dense(text: str, allowed: set[str] | None = None) -> list[str]:
        return rank_from_scores(c_emb @ q_emb_map[text], allowed)

    def bm25_rank(text: str) -> list[str]:
        return rank_from_scores(np.asarray(bm25.get_scores(tokenize(text)), dtype=float))

    def evaluate(items, rank_fn):
        rows = []
        for e in items:
            m = metrics(rank_fn(e), e["gold"])
            m["type"] = e["type"]
            rows.append(m)
        return rows

    results: dict = {"embed": args.model, "llm": gen.get("llm"),
                     "chunks": len(chunks), "llm_call_stats": gen.get("llm_call_stats")}

    results["baseline_original"] = agg(evaluate(evals, lambda e: dense(e["q"])))
    results["bm25_original"] = agg(evaluate(evals, lambda e: bm25_rank(e["q"])))
    results["colloquial_baseline"] = agg(evaluate(colloq, lambda e: dense(e["q"])))
    rw = gen["rewrite"]
    results["rewrite_only"] = agg(evaluate(colloq, lambda e: dense(rw[e["qid"]])))
    results["rewrite_fused_with_original"] = agg(evaluate(
        colloq, lambda e: rank_docs_rrf([dense(e["q"]), dense(rw[e["qid"]])])))
    results["rewrite_examples"] = [{"q": e["q"], "rewritten": rw[e["qid"]]}
                                   for e in colloq[:5]]

    for name, items in (("original", evals), ("colloquial", colloq)):
        mq = gen[f"multiquery_{name}"]
        results[f"multiquery_{name}"] = agg(evaluate(
            items, lambda e: rank_docs_rrf([dense(t) for t in mq[e["qid"]]])))

    hyde = gen["hyde"]
    results["hyde_only"] = agg(evaluate(evals, lambda e: dense(hyde[e["qid"]])))
    results["hyde_fused_with_original"] = agg(evaluate(
        evals, lambda e: rank_docs_rrf([dense(e["q"]), dense(hyde[e["qid"]])])))
    results["hyde_example"] = {"q": evals[1]["q"], "hypothetical": hyde[evals[1]["qid"]]}

    def comp_metrics(ranked, gold):
        m = metrics(ranked, gold)
        m["both@5"] = 1.0 if set(gold) <= set(ranked[:5]) else 0.0
        m["both@10"] = 1.0 if set(gold) <= set(ranked[:10]) else 0.0
        return m

    single_rows, decomp_rows = [], []
    for e in composite:
        single_rows.append({**comp_metrics(dense(e["q"]), e["gold"]), "type": "composite"})
        sub_ranks = [dense(s)[:5] for s in gen["decompose"][e["qid"]]]
        merged: list[str] = []
        for i in range(5):
            for r in sub_ranks:
                if i < len(r) and r[i] not in merged:
                    merged.append(r[i])
        decomp_rows.append({**comp_metrics(merged, e["gold"]), "type": "composite"})
    for name, rows in (("composite_single", single_rows), ("composite_decomposed", decomp_rows)):
        results[name] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                         for k in ("R@1", "R@5", "R@10", "MRR", "both@5", "both@10")}
    results["composite_count"] = len(composite)
    results["decompose_example"] = {"q": composite[0]["q"],
                                    "subquestions": gen["decompose"][composite[0]["qid"]]}

    def rule_extract(q: str) -> dict:
        p = PRODUCT_RE.search(q)
        v = VERSION_RE.search(q)
        if "故障码" in q or "报故障" in q:
            t = "procedure"
        elif "通告" in q:
            t = "notice"
        elif "手册" in q:
            t = "manual"
        else:
            t = None
        return {"product": p.group(0) if p else None,
                "version": v.group(0) if v else None, "type": t}

    def extract_accuracy(fn) -> dict:
        hit = defaultdict(int)
        for e in evals:
            p = PRODUCT_RE.search(e["q"])
            v = VERSION_RE.search(e["q"])
            expected = {"product": p.group(0) if p else None,
                        "version": v.group(0) if v else None,
                        "type": doc_meta[e["gold"][0]]["type"]}
            got = fn(e)
            for field in ("product", "version", "type"):
                if got.get(field) == expected[field]:
                    hit[field] += 1
        return {f: round(hit[f] / len(evals), 4) for f in ("product", "version", "type")}

    results["extract_rule_accuracy"] = extract_accuracy(lambda e: rule_extract(e["q"]))
    results["extract_llm_accuracy"] = extract_accuracy(lambda e: gen["extract"][e["qid"]])

    def filtered_rank(e, fields):
        allowed = {d for d, meta in doc_meta.items()
                   if (fields["product"] is None or meta["product"] == fields["product"])
                   and (fields["version"] is None or meta["version"] == fields["version"])}
        if not allowed:
            return dense(e["q"])
        return dense(e["q"], allowed)

    results["filtered_rule"] = agg(evaluate(
        evals, lambda e: filtered_rank(e, rule_extract(e["q"]))))
    results["filtered_llm"] = agg(evaluate(
        evals, lambda e: filtered_rank(e, gen["extract"][e["qid"]])))

    def route_rank(e):
        q = e["q"]
        if FAULT_RE.search(q) and "故障码" in q:
            return bm25_rank(q)
        if VERSION_RE.search(q):
            return bm25_rank(q)
        return dense(q)

    results["routed"] = agg(evaluate(evals, route_rank))

    # 诊断一：版本过滤的上限。fact 问题不带版本号，金标的同型号同事项异版本
    # 姊妹文档与金标近乎同分；以金标版本作过滤条件（模拟版本由会话上下文
    # 或用户补充给出的情形），量过滤能消除多少姊妹混淆。此为上限口径。
    def oracle_filter_rank(e):
        meta = doc_meta[e["gold"][0]]
        allowed = {d for d, m in doc_meta.items()
                   if m["product"] == meta["product"] and m["version"] == meta["version"]}
        return dense(e["q"], allowed)

    results["filtered_oracle_version"] = agg(evaluate(evals, oracle_filter_rank))

    # 诊断二：口语化真正改变了排序的子集（原问与口语问的 Top5 不同），
    # 在该子集上比较口语基线、改写与融合，避免全集平均稀释改写效果。
    changed = []
    for orig, coll in zip(evals, colloq):
        if dense(orig["q"])[:5] != dense(coll["q"])[:5]:
            changed.append(coll)
    results["colloquial_changed_subset_size"] = len(changed)
    if changed:
        results["subset_colloquial_baseline"] = agg(evaluate(changed, lambda e: dense(e["q"])))
        results["subset_rewrite_only"] = agg(evaluate(changed, lambda e: dense(rw[e["qid"]])))
        results["subset_rewrite_fused"] = agg(evaluate(
            changed, lambda e: rank_docs_rrf([dense(e["q"]), dense(rw[e["qid"]])])))

    # 诊断三：fact 问题里金标未居首位时，第一位是否为同型号同事项的异版本姊妹文档
    sib = 0
    fact_rows = [e for e in evals if e["type"] == "fact"]
    for e in fact_rows:
        top = dense(e["q"])[0]
        if top != e["gold"][0]:
            gm, tm = doc_meta[e["gold"][0]], doc_meta[top]
            if gm["product"] == tm["product"] and gm["version"] != tm["version"]:
                sib += 1
    results["fact_top1_wrong_version_sibling"] = {"count": sib, "fact_total": len(fact_rows)}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

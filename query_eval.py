#!/usr/bin/env python3
"""查询处理对照评估：同语料（按节切分＋标题前置）、同评估集、稠密 bge-m3 基线。

技术与测法：
- rewrite    口语变体集上，LLM 改写为书面自包含查询；单改写检索与「原问＋改写」融合各一份
- multiquery 原问集与口语集上，LLM 生成 3 条扩展查询，原问＋扩展共 4 路 RRF 融合
- hyde       原问集上，LLM 生成假设文档段落；假设文档单独检索与「原问＋HyDE」融合各一份
- decompose  复合问题集上，单查询检索与 LLM 分解为子问题后分别检索合并各一份
- extract    规则抽取与 LLM 抽取（型号/版本/文档类型）对金标元数据的字段准确率；
             抽取结果转元数据过滤后做稠密检索，与无过滤对照
- route      规则路由（带故障码或版本号走 BM25，其余走稠密）与单一稠密、单一 BM25 对照

生成调用走环境变量 OLLAMA_API_KEY 指向的 Ollama Cloud（OpenAI 兼容端点），
每次调用记录延迟，汇总均值与 p50/p95 写进结果 JSON。

用法：OLLAMA_API_KEY=... python query_eval.py --out runs/query-processing.json
"""
import argparse
import json
import os
import re
import time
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


class LLM:
    def __init__(self, model: str):
        from openai import OpenAI
        self.client = OpenAI(base_url="https://ollama.com/v1",
                             api_key=os.environ["OLLAMA_API_KEY"])
        self.model = model
        self.latencies: list[float] = []
        self.calls = 0

    def ask(self, prompt: str, max_tokens: int = 400) -> str:
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model, max_tokens=max_tokens, temperature=0,
            messages=[{"role": "user", "content": prompt}])
        self.latencies.append(time.perf_counter() - t0)
        self.calls += 1
        return (r.choices[0].message.content or "").strip()

    def stats(self) -> dict:
        return self.segment_stats(0)

    def mark(self) -> int:
        return len(self.latencies)

    def segment_stats(self, start: int) -> dict:
        seg = self.latencies[start:]
        if not seg:
            return {"calls": 0}
        lat = np.array(seg)
        return {"calls": len(seg), "latency_mean_s": round(float(lat.mean()), 3),
                "latency_p50_s": round(float(np.percentile(lat, 50)), 3),
                "latency_p95_s": round(float(np.percentile(lat, 95)), 3)}


def agg(rows: list[dict], types: list[str]) -> dict:
    out = {}
    for scope in ["all"] + types:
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
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--llm", default="deepseek-v4.1-flash")
    ap.add_argument("--cache", default="runs/embed-cache.npz")
    ap.add_argument("--out", default="runs/query-processing.json")
    args = ap.parse_args()

    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    facts = {}
    for line in Path(args.corpus, "facts.jsonl").read_text(encoding="utf-8").splitlines():
        f = json.loads(line)
        facts[f["doc_id"]] = f
    def doc_version(doc_id: str) -> str | None:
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

    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    variants = json.loads(Path(args.variants).read_text(encoding="utf-8"))
    colloq, composite = variants["colloquial"], variants["composite"]

    emb = SentenceTransformer(args.model)
    if Path(args.cache).exists():
        z = np.load(args.cache)
        c_emb, chunk_doc_c = z["c_emb"], list(z["chunk_doc"])
        assert chunk_doc_c == chunk_doc, "cache chunk order mismatch"
    else:
        c_emb = emb.encode(chunks, normalize_embeddings=True, batch_size=64,
                           show_progress_bar=False)
        np.savez(args.cache, c_emb=c_emb, chunk_doc=np.array(chunk_doc))
    bm25 = BM25Okapi([tokenize(c) for c in chunks])

    def rank_from_scores(scores: np.ndarray, allowed: set[str] | None = None) -> list[str]:
        best: dict[str, float] = {}
        for s, d in zip(scores, chunk_doc):
            if allowed is not None and d not in allowed:
                continue
            if d not in best or s > best[d]:
                best[d] = float(s)
        return [d for d, _ in sorted(best.items(), key=lambda kv: -kv[1])]

    _emb_cache: dict[str, np.ndarray] = {}

    def dense(text: str, allowed: set[str] | None = None) -> list[str]:
        if text not in _emb_cache:
            _emb_cache[text] = emb.encode([text], normalize_embeddings=True,
                                          show_progress_bar=False)[0]
        return rank_from_scores(c_emb @ _emb_cache[text], allowed)

    def bm25_rank(text: str) -> list[str]:
        return rank_from_scores(np.asarray(bm25.get_scores(tokenize(text)), dtype=float))

    def evaluate(items, rank_fn, types=("fact", "fault", "version")):
        rows = []
        for e in items:
            ranked = rank_fn(e)
            m = metrics(ranked, e["gold"])
            m["type"] = e["type"]
            rows.append(m)
        return rows

    results: dict = {"embed": args.model, "llm": args.llm, "chunks": len(chunks)}
    llm = LLM(args.llm)
    print("setup done, chunks encoded", flush=True)

    # ---------- 基线：原始评估集 ----------
    base_rows = evaluate(evals, lambda e: dense(e["q"]))
    results["baseline_original"] = agg(base_rows, ["fact", "fault", "version"])
    bm25_rows = evaluate(evals, lambda e: bm25_rank(e["q"]))
    results["bm25_original"] = agg(bm25_rows, ["fact", "fault", "version"])

    # ---------- 改写（口语集） ----------
    coll_base = evaluate(colloq, lambda e: dense(e["q"]))
    results["colloquial_baseline"] = agg(coll_base, ["fact", "fault", "version"])
    rewritten = {}
    mark0 = llm.mark()
    for e in colloq:
        txt = llm.ask(
            "把下面这句口语化的问题改写成一句书面、自包含的设备知识库检索问题："
            "保留型号、故障码与版本号，把口语说法换成手册里的标准说法"
            "（例如「多久换一次」改写为「更换周期是多少」、「要拧多紧」改写为「紧固扭矩应为多少」）。"
            "只输出改写后的问题，不要解释。\n问题：" + e["q"], max_tokens=120)
        rewritten[e["qid"]] = txt.splitlines()[0] if txt else e["q"]
    results["rewrite_llm_stats"] = llm.segment_stats(mark0)
    rw_rows = evaluate(colloq, lambda e: dense(rewritten[e["qid"]]))
    results["rewrite_only"] = agg(rw_rows, ["fact", "fault", "version"])
    rw_fuse = evaluate(colloq, lambda e: rank_docs_rrf([dense(e["q"]), dense(rewritten[e["qid"]])]))
    results["rewrite_fused_with_original"] = agg(rw_fuse, ["fact", "fault", "version"])
    print("rewrite done", flush=True)
    results["rewrite_examples"] = [{"q": e["q"], "rewritten": rewritten[e["qid"]]}
                                   for e in colloq[:5]]

    # ---------- 多查询扩展（原问集与口语集各一份） ----------
    def multi_queries(q: str) -> list[str]:
        txt = llm.ask(
            "为下面这个问题生成 3 条检索查询，分别从同义说法、上下位概念、部件与事项的"
            "侧面改写，保留型号与故障码。每行一条，只输出查询本身。\n问题：" + q,
            max_tokens=200)
        qs = [x.strip("-• 0123456789.") for x in txt.splitlines() if x.strip()]
        return [q] + qs[:3]

    for name, items in (("original", evals), ("colloquial", colloq)):
        mark0 = llm.mark()
        cache_mq: dict[str, list[str]] = {}
        def mq_rank(e, _c=cache_mq):
            if e["qid"] not in _c:
                _c[e["qid"]] = multi_queries(e["q"])
            return rank_docs_rrf([dense(t) for t in _c[e["qid"]]])
        rows = evaluate(items, mq_rank)
        results[f"multiquery_{name}"] = agg(rows, ["fact", "fault", "version"])
        results[f"multiquery_{name}_llm_stats"] = llm.segment_stats(mark0)

    # ---------- HyDE（原问集） ----------
    def hyde_doc(q: str) -> str:
        return llm.ask(
            "假定你是设备维护手册的编写者，请写一段 80 字左右的手册正文，直接陈述"
            "能回答下面问题的事实（包含周期、数值或处理步骤的占位表述），不要出现"
            "「本节」「如下」等元话语。\n问题：" + q, max_tokens=220)

    mark0 = llm.mark()
    hyde_cache: dict[str, str] = {}
    def hyde_rank(e):
        if e["qid"] not in hyde_cache:
            hyde_cache[e["qid"]] = hyde_doc(e["q"])
        return dense(hyde_cache[e["qid"]])
    results["hyde_only"] = agg(evaluate(evals, hyde_rank), ["fact", "fault", "version"])
    def hyde_fuse(e):
        return rank_docs_rrf([dense(e["q"]), hyde_rank(e)])
    results["hyde_fused_with_original"] = agg(evaluate(evals, hyde_fuse),
                                              ["fact", "fault", "version"])
    print("multiquery done", flush=True)
    results["hyde_example"] = {"q": evals[1]["q"], "hypothetical": hyde_cache[evals[1]["qid"]]}
    results["hyde_llm_stats"] = llm.segment_stats(mark0)

    # ---------- 问题分解（复合集） ----------
    def comp_metrics(ranked: list[str], gold: list[str]) -> dict:
        m = metrics(ranked, gold)
        m["both@5"] = 1.0 if set(gold) <= set(ranked[:5]) else 0.0
        m["both@10"] = 1.0 if set(gold) <= set(ranked[:10]) else 0.0
        return m
    mark0 = llm.mark()
    single_rows, decomp_rows = [], []
    for e in composite:
        single_rows.append({**comp_metrics(dense(e["q"]), e["gold"]), "type": "composite"})
        txt = llm.ask(
            "把下面这条复合问题拆成两个自包含的子问题（各自带型号与事项），每行一个，"
            "只输出子问题。\n问题：" + e["q"], max_tokens=160)
        subs = [x.strip("-• 0123456789.") for x in txt.splitlines() if x.strip()][:2]
        merged: list[str] = []
        for s in subs:
            for d in dense(s)[:5]:
                if d not in merged:
                    merged.append(d)
        decomp_rows.append({**comp_metrics(merged, e["gold"]), "type": "composite"})
    for name, rows in (("composite_single", single_rows), ("composite_decomposed", decomp_rows)):
        results[name] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                         for k in ("R@1", "R@5", "R@10", "MRR", "both@5", "both@10")}
    print("hyde+decompose done", flush=True)
    results["composite_count"] = len(composite)
    results["decompose_llm_stats"] = llm.segment_stats(mark0)

    # ---------- 结构化抽取 ----------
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

    _extract_cache: dict[str, dict] = {}

    def llm_extract(q: str) -> dict:
        if q in _extract_cache:
            return _extract_cache[q]
        txt = llm.ask(
            '从问题中抽取字段，只输出 JSON：{"product": 型号或 null, "version": 版本号或 null, '
            '"type": "manual"|"procedure"|"notice"|null}。type 表示答案所在文档类型：'
            "维护周期与参数查手册填 manual，故障处理填 procedure，扭矩类通告填 notice。\n问题：" + q,
            max_tokens=120)
        m = re.search(r"\{.*\}", txt, re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            d = {}
        out = {"product": d.get("product"), "version": d.get("version"), "type": d.get("type")}
        _extract_cache[q] = out
        return out

    def extract_accuracy(fn) -> dict:
        # 期望值口径：型号与版本以问题文本中实际出现的为准（未出现的期望为 None，
        # 抽出值即为幻觉）；文档类型以金标文档的实际类型为准（问题语义隐含该类型）。
        hit = defaultdict(int)
        n = len(evals)
        for e in evals:
            p = PRODUCT_RE.search(e["q"])
            v = VERSION_RE.search(e["q"])
            expected = {"product": p.group(0) if p else None,
                        "version": v.group(0) if v else None,
                        "type": doc_meta[e["gold"][0]]["type"]}
            got = fn(e["q"])
            for field in ("product", "version", "type"):
                if got.get(field) == expected[field]:
                    hit[field] += 1
        return {f: round(hit[f] / n, 4) for f in ("product", "version", "type")}

    results["extract_rule_accuracy"] = extract_accuracy(rule_extract)
    mark0 = llm.mark()
    results["extract_llm_accuracy"] = extract_accuracy(llm_extract)
    results["extract_llm_stats"] = llm.segment_stats(mark0)

    def filtered_rank(e, fn):
        got = fn(e["q"])
        allowed = {d for d, meta in doc_meta.items()
                   if (got["product"] is None or meta["product"] == got["product"])
                   and (got["version"] is None or meta["version"] == got["version"])}
        if not allowed:
            return dense(e["q"])
        return dense(e["q"], allowed)
    results["filtered_rule"] = agg(evaluate(evals, lambda e: filtered_rank(e, rule_extract)),
                                   ["fact", "fault", "version"])
    results["filtered_llm"] = agg(evaluate(evals, lambda e: filtered_rank(e, llm_extract)),
                                  ["fact", "fault", "version"])

    # ---------- 路由 ----------
    def route_rank(e):
        q = e["q"]
        if FAULT_RE.search(q) and "故障码" in q:
            return bm25_rank(q)
        if VERSION_RE.search(q):
            return bm25_rank(q)
        return dense(q)
    results["routed"] = agg(evaluate(evals, route_rank), ["fact", "fault", "version"])

    results["llm_call_stats"] = llm.stats()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

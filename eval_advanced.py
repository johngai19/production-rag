#!/usr/bin/env python3
"""进阶结构与块级评估：同语料、同评估集，比较基线切分、父子块、句子窗口，
并产出逐题名次（供手算演示与 bootstrap 置信区间使用）。

金标口径：
- 文档级：eval.jsonl 的 gold 文档编号。
- 块级：包含该题 answer 原文的块为金标块（答案字符串在语料中逐字出现，
  由 gen_eval.py 的事实表派生保证）。窗口与父块同理，以返回单元是否
  包含答案原文判定。

用法：python eval_advanced.py --corpus corpus --eval eval.jsonl \
        --model BAAI/bge-m3 --out runs/advanced.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def load_docs(corpus: Path) -> dict[str, str]:
    docs = {}
    for p in sorted(corpus.rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    return docs


def chunk_fixed(text: str, size: int, overlap: int) -> list[str]:
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += max(1, size - overlap)
    return [c for c in chunks if c.strip()]


def chunk_section(text: str) -> list[str]:
    parts = re.split(r"\n(?=## )", text)
    return [p for p in parts if p.strip()]


def split_sentences(text: str) -> list[str]:
    body = re.sub(r"^#.*$", "", text, flags=re.M)
    body = re.sub(r"^文档编号.*$", "", body, flags=re.M)
    sents = [s.strip() for s in re.split(r"(?<=[。；])", body) if s.strip()]
    return sents


def doc_metrics(ranked: list[str], gold: list[str]) -> dict:
    gold_set = set(gold)
    out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = len(gold_set & set(ranked[:kk])) / len(gold_set)
    out["MRR"] = next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gold_set), 0.0)
    return out


def unit_metrics(ranked_units: list[int], gold_units: set[int]) -> dict:
    out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = (len(gold_units & set(ranked_units[:kk])) / len(gold_units)) if gold_units else 0.0
    out["MRR"] = next((1.0 / (i + 1) for i, u in enumerate(ranked_units) if u in gold_units), 0.0)
    return out


def rank_from_scores(scores: np.ndarray) -> list[int]:
    return list(np.argsort(-scores))


def agg(rows: list[dict], keys: tuple[str, ...]) -> dict:
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 20261206) -> dict:
    """配对 bootstrap：a、b 为同一批问题上两种方法的逐题指标。"""
    rng = np.random.default_rng(seed)
    diff = a - b
    m = len(diff)
    means = np.array([diff[rng.integers(0, m, m)].mean() for _ in range(n)])
    return {"mean_diff": round(float(diff.mean()), 4),
            "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(means, 97.5)), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/advanced.json")
    ap.add_argument("--gen-index", default=None, help="摘要/假设问题索引 JSON（可选）")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(3)
    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs)
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer(args.model)
    q_emb = model.encode([e["q"] for e in evals], normalize_embeddings=True, show_progress_bar=False)

    # ---- 构造各结构的单元 ----
    # section 基线（第 3 章结构切分）
    sec_units, sec_doc = [], []
    # fixed400 单层
    f4_units, f4_doc = [], []
    # 父子块：子块 fixed400，父块为子块所在的 section
    child_units, child_parent = [], []  # parent = (doc_id, parent_text)
    # 句子窗口：单元为单句，返回窗口 ±1 句
    sent_units, sent_doc, sent_win = [], [], []  # sent_win: 窗口文本

    for doc_id, text in docs.items():
        sections = chunk_section(text)
        for s in sections:
            sec_units.append(s)
            sec_doc.append(doc_id)
        for c in chunk_fixed(text, 400, 80):
            f4_units.append(c)
            f4_doc.append(doc_id)
        for s in sections:
            for c in chunk_fixed(s, 400, 80):
                child_units.append(c)
                child_parent.append((doc_id, s))
        sents = split_sentences(text)
        for i, s in enumerate(sents):
            sent_units.append(s)
            sent_doc.append(doc_id)
            lo, hi = max(0, i - 1), min(len(sents), i + 2)
            sent_win.append("".join(sents[lo:hi]))

    cache_dir = Path("runs/emb-cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def encode(texts, tag):
        import hashlib
        parts = []
        step = 128
        for s in range(0, len(texts), step):
            part = texts[s:s + step]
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

    sec_emb = encode(sec_units, "sec")
    f4_emb = encode(f4_units, "f4")
    child_emb = encode(child_units, "child")
    sent_emb = encode(sent_units, "sent")

    strategies = {}
    per_q_all = {}

    def run_strategy(name, emb, unit_doc, unit_texts, parent_texts=None):
        per_q = []
        for qi, e in enumerate(evals):
            order = rank_from_scores(emb @ q_emb[qi])
            if parent_texts is None:
                ranked_units = order
                ranked_docs = []
                seen = set()
                for u in order:
                    if unit_doc[u] not in seen:
                        seen.add(unit_doc[u])
                        ranked_docs.append(unit_doc[u])
                gold_units = {i for i, t in enumerate(unit_texts)
                              if unit_doc[i] in e["gold"] and e["answer"] in t}
            else:
                # 父子块：命中子块，返回父块；父块按子块最高分排序去重
                ranked_units, ranked_docs, seen_p = [], [], set()
                for u in order:
                    key = (unit_doc[u], parent_texts[u])
                    if key not in seen_p:
                        seen_p.add(key)
                        ranked_units.append(u)
                    if unit_doc[u] not in seen_p and False:
                        pass
                    if unit_doc[u] not in ranked_docs:
                        ranked_docs.append(unit_doc[u])
                gold_units = {i for i, t in enumerate(parent_texts)
                              if unit_doc[i] in e["gold"] and e["answer"] in t}
                # 块级口径以返回的父块序列计：重建父块名次
                parent_order, seen_p2 = [], set()
                for u in order:
                    key = (unit_doc[u], parent_texts[u])
                    if key not in seen_p2:
                        seen_p2.add(key)
                        parent_order.append(key)
                gold_parents = {(unit_doc[i], parent_texts[i]) for i in range(len(parent_texts))
                                if unit_doc[i] in e["gold"] and e["answer"] in parent_texts[i]}
                pm = unit_metrics(list(range(len(parent_order))),
                                  set())  # 占位，下面直接算
                pr = next((1.0 / (i + 1) for i, k in enumerate(parent_order) if k in gold_parents), 0.0)
                pr5 = 1.0 if any(k in gold_parents for k in parent_order[:5]) else 0.0
                pr1 = 1.0 if parent_order and parent_order[0] in gold_parents else 0.0
                per_q.append({"qid": e["qid"], "type": e["type"],
                              "doc": doc_metrics(ranked_docs, e["gold"]),
                              "unit": {"R@1": pr1, "R@5": pr5,
                                       "R@10": 1.0 if any(k in gold_parents for k in parent_order[:10]) else 0.0,
                                       "MRR": pr},
                              "gold_rank_doc": next((i + 1 for i, d in enumerate(ranked_docs) if d in e["gold"]), None),
                              "top5_docs": ranked_docs[:5]})
                continue
            per_q.append({"qid": e["qid"], "type": e["type"],
                          "doc": doc_metrics(ranked_docs, e["gold"]),
                          "unit": unit_metrics(ranked_units, gold_units),
                          "gold_rank_doc": next((i + 1 for i, d in enumerate(ranked_docs) if d in e["gold"]), None),
                          "top5_docs": ranked_docs[:5]})
        keys = ("R@1", "R@5", "R@10", "MRR")
        summary = {"units": len(unit_texts)}
        for level in ("doc", "unit"):
            summary[level] = {}
            for scope in ("all", "fact", "fault", "version"):
                rows = [q[level] for q in per_q if scope == "all" or q["type"] == scope]
                summary[level][scope] = agg(rows, keys)
        strategies[name] = summary
        per_q_all[name] = per_q
        print(f"[{name}] units={len(unit_texts)} doc R@1={summary['doc']['all']['R@1']} "
              f"unit R@1={summary['unit']['all']['R@1']} unit R@5={summary['unit']['all']['R@5']}")

    run_strategy("section", sec_emb, sec_doc, sec_units)
    run_strategy("fixed400", f4_emb, f4_doc, f4_units)
    run_strategy("parent_child", child_emb, [p[0] for p in child_parent], child_units,
                 parent_texts=[p[1] for p in child_parent])

    # 句子窗口：命中单句，返回窗口；块级以窗口是否含答案计，文档级以句所属文档计
    per_q = []
    for qi, e in enumerate(evals):
        order = rank_from_scores(sent_emb @ q_emb[qi])
        ranked_docs, seen = [], set()
        for u in order:
            if sent_doc[u] not in seen:
                seen.add(sent_doc[u])
                ranked_docs.append(sent_doc[u])
        win_order, seen_w = [], set()
        for u in order:
            if sent_win[u] not in seen_w:
                seen_w.add(sent_win[u])
                win_order.append(sent_win[u])
        gold_wins = {w for i, w in enumerate(sent_win) if sent_doc[i] in e["gold"] and e["answer"] in w}
        wm = {"R@1": 1.0 if win_order and win_order[0] in gold_wins else 0.0,
              "R@5": 1.0 if any(w in gold_wins for w in win_order[:5]) else 0.0,
              "R@10": 1.0 if any(w in gold_wins for w in win_order[:10]) else 0.0,
              "MRR": next((1.0 / (i + 1) for i, w in enumerate(win_order) if w in gold_wins), 0.0)}
        per_q.append({"qid": e["qid"], "type": e["type"], "doc": doc_metrics(ranked_docs, e["gold"]),
                      "unit": wm,
                      "gold_rank_doc": next((i + 1 for i, d in enumerate(ranked_docs) if d in e["gold"]), None),
                      "top5_docs": ranked_docs[:5]})
    keys = ("R@1", "R@5", "R@10", "MRR")
    summary = {"units": len(sent_units)}
    for level in ("doc", "unit"):
        summary[level] = {}
        for scope in ("all", "fact", "fault", "version"):
            rows = [q[level] for q in per_q if scope == "all" or q["type"] == scope]
            summary[level][scope] = agg(rows, keys)
    strategies["sentence_window"] = summary
    per_q_all["sentence_window"] = per_q
    print(f"[sentence_window] units={len(sent_units)} doc R@1={summary['doc']['all']['R@1']} "
          f"unit R@1={summary['unit']['all']['R@1']} unit R@5={summary['unit']['all']['R@5']}")

    # ---- 第 11 章：手算演示题的完整名次（whole 文档级，稠密与 BM25） ----
    whole_emb = encode([docs[d] for d in doc_ids], "whole")
    from rank_bm25 import BM25Okapi

    def tokenize(s: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", s.lower())

    bm25 = BM25Okapi([tokenize(docs[d]) for d in doc_ids])
    hand = {}
    for qi, e in enumerate(evals):
        if e["qid"] in ("Q001", "Q004"):
            dense_order = rank_from_scores(whole_emb @ q_emb[qi])
            bm_order = rank_from_scores(np.asarray(bm25.get_scores(tokenize(e["q"])), dtype=float))
            hand[e["qid"]] = {"q": e["q"], "gold": e["gold"], "answer": e["answer"],
                              "dense_top10": [doc_ids[i] for i in dense_order[:10]],
                              "bm25_top10": [doc_ids[i] for i in bm_order[:10]]}
    # 逐题名次全量留存（whole/dense 与 whole/bm25），供误差重合与 bootstrap
    whole_per_q = []
    for qi, e in enumerate(evals):
        dense_order = rank_from_scores(whole_emb @ q_emb[qi])
        bm_order = rank_from_scores(np.asarray(bm25.get_scores(tokenize(e["q"])), dtype=float))
        dense_ranked = [doc_ids[i] for i in dense_order]
        bm_ranked = [doc_ids[i] for i in bm_order]
        whole_per_q.append({"qid": e["qid"], "type": e["type"],
                            "dense": doc_metrics(dense_ranked, e["gold"]),
                            "bm25": doc_metrics(bm_ranked, e["gold"]),
                            "dense_rank": next((i + 1 for i, d in enumerate(dense_ranked) if d in e["gold"]), None),
                            "bm25_rank": next((i + 1 for i, d in enumerate(bm_ranked) if d in e["gold"]), None)})

    def arr(rows, method, key):
        return np.array([r[method][key] for r in rows], dtype=float)

    boot = {
        "whole_dense_vs_bm25_R@1": bootstrap_ci(arr(whole_per_q, "dense", "R@1"), arr(whole_per_q, "bm25", "R@1")),
        "whole_dense_vs_bm25_MRR": bootstrap_ci(arr(whole_per_q, "dense", "MRR"), arr(whole_per_q, "bm25", "MRR")),
        "whole_dense_vs_bm25_R@5": bootstrap_ci(arr(whole_per_q, "dense", "R@5"), arr(whole_per_q, "bm25", "R@5")),
        "section_vs_fixed400_unit_R@1": bootstrap_ci(
            np.array([q["unit"]["R@1"] for q in per_q_all["section"]]),
            np.array([q["unit"]["R@1"] for q in per_q_all["fixed400"]])),
        "parentchild_vs_fixed400_unit_MRR": bootstrap_ci(
            np.array([q["unit"]["MRR"] for q in per_q_all["parent_child"]]),
            np.array([q["unit"]["MRR"] for q in per_q_all["fixed400"]])),
    }
    # 误差集合重合（文档级 R@5 未命中集合）
    def err_set(rows, method=None):
        s = set()
        for r in rows:
            m = r[method] if method else r["doc"]
            if m["R@5"] < 1.0:
                s.add(r["qid"])
        return s

    overlap = {
        "whole_dense_err": sorted(err_set(whole_per_q, "dense")),
        "whole_bm25_err": sorted(err_set(whole_per_q, "bm25")),
        "section_unit_err": sorted(err_set(per_q_all["section"], None) - set()) if False else
            sorted(q["qid"] for q in per_q_all["section"] if q["unit"]["R@5"] < 1.0),
        "fixed400_unit_err": sorted(q["qid"] for q in per_q_all["fixed400"] if q["unit"]["R@5"] < 1.0),
    }

    out = {"model": args.model, "strategies": strategies, "hand_example": hand,
           "whole_per_q": whole_per_q, "bootstrap": boot, "error_overlap": overlap,
           "per_q": {k: [{"qid": q["qid"], "type": q["type"], "doc": q["doc"], "unit": q["unit"],
                          "gold_rank_doc": q["gold_rank_doc"], "top5_docs": q["top5_docs"]} for q in v]
                     for k, v in per_q_all.items()}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""第 10 章上下文组装评估：排序位置、截断预算、压缩保真度、去重与扩展。

子命令：
  order       金标证据在上下文中的位置（相关度序/随机序/首/中/尾）对答案正确率的影响
  truncate    证据条数 1/3/5/10 四档截断下的正确率与金标保留率
  compress    抽取式与生成式压缩的关键事实保留率与下游正确率
  dedup       节级块的近重复统计、去重与相邻扩展对召回的影响（纯检索侧，无生成调用）

用法：OLLAMA_API_KEY=... python context_assembly_eval.py <子命令> --out runs/<name>.json
"""
import argparse
import json
import random
import re
from pathlib import Path

from genlib import approx_tokens, bm25_rank, chat, context_block, load_docs, run_many, save
from gen_constraints_eval import entities, e_value_ok

PROMPT = "你是设备运维知识库问答系统。只能依据下列证据回答问题，给出简短答案。\n\n证据：\n{ctx}\n\n问题：{q}"


def prep(evals, docs, n, types=("fact",)):
    # 只用事实类问题：故障类问题的处置文本在多个型号间相同，
    # 无法区分模型读的是金标证据还是同文的干扰证据，规则判分会高估正确率。
    sel = [e for e in evals if e["type"] in types][:n]
    items = []
    for e in sel:
        rank = bm25_rank(docs, e["q"])
        pool = rank[:10]
        if e["gold"][0] not in pool:
            pool[-1] = e["gold"][0]
        items.append({"e": e, "pool": pool, "gold_rank": pool.index(e["gold"][0])})
    return items


def cmd_order(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    items = prep(evals, docs, 40)
    rng = random.Random(20261206)
    jobs, meta = [], {}
    for it in items:
        e, pool, gold = it["e"], it["pool"], it["e"]["gold"][0]
        others = [d for d in pool if d != gold]
        variants = {
            "relevance": pool,
            "gold_first": [gold] + others,
            "gold_middle": others[:4] + [gold] + others[4:],
            "gold_last": others + [gold],
            "shuffled": rng.sample(pool, len(pool)),
        }
        for name, order in variants.items():
            key = f"{name}|{e['qid']}"
            meta[key] = {"answer": e["answer"], "type": e["type"]}
            jobs.append((key, [{"role": "user", "content": PROMPT.format(
                ctx=context_block(order, docs, numbered=False), q=e["q"])}], 0.0))
    outs = run_many(jobs)
    stats, rows = {}, []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        ok = e_value_ok(ans, m["answer"])
        s = stats.setdefault(key.split("|")[0], {"n": 0, "ok": 0})
        s["n"] += 1
        s["ok"] += int(ok)
        rows.append({"key": key, "ok": ok, "output": ans})
    save({"model": "deepseek-v4.1-flash", "stats": stats, "rows": rows}, args.out)


def cmd_truncate(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    items = prep(evals, docs, 30)
    jobs, meta = [], {}
    for it in items:
        e, pool = it["e"], it["pool"]
        for k in (1, 3, 5, 10):
            key = f"k{k}|{e['qid']}"
            ctx_ids = pool[:k]
            # gold_in 取「含金标答案串的文档是否入选」：同事项的另一版本文档数值相同，
            # 只按文档编号统计会低估证据充分性。
            meta[key] = {"answer": e["answer"],
                         "gold_in": any(e["answer"] in docs[d] for d in ctx_ids),
                         "gold_doc_in": e["gold"][0] in ctx_ids,
                         "tokens": approx_tokens(context_block(ctx_ids, docs, numbered=False))}
            jobs.append((key, [{"role": "user", "content": PROMPT.format(
                ctx=context_block(ctx_ids, docs, numbered=False), q=e["q"])}], 0.0))
    outs = run_many(jobs)
    stats, rows = {}, []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        ok = e_value_ok(ans, m["answer"])
        s = stats.setdefault(key.split("|")[0], {"n": 0, "ok": 0, "gold_in": 0, "tokens": []})
        s["n"] += 1
        s["ok"] += int(ok)
        s["gold_in"] += int(m["gold_in"])
        s["tokens"].append(m["tokens"])
        rows.append({"key": key, "ok": ok, "output": ans})
    for s in stats.values():
        s["avg_tokens"] = round(sum(s.pop("tokens")) / max(1, s["n"]), 1)
    save({"model": "deepseek-v4.1-flash", "stats": stats, "rows": rows}, args.out)


def split_sentences(text: str):
    return [s for s in re.split(r"(?<=[。；])", text) if s.strip()]


def cmd_compress(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    items = prep(evals, docs, 30)
    # 抽取式压缩：按问题相关性逐句打分，保留高分句，总量约为原文四成
    from rank_bm25 import BM25Okapi
    from genlib import tokenize
    extr = {}
    for it in items:
        e = it["e"]
        full = context_block(it["pool"][:5], docs, numbered=False)
        sents = split_sentences(full)
        bm = BM25Okapi([tokenize(s) for s in sents])
        sc = bm.get_scores(tokenize(e["q"]))
        order = sorted(range(len(sents)), key=lambda i: -sc[i])
        budget = max(1, int(len(full) * 0.4))
        keep, used = set(), 0
        for i in order:
            if used + len(sents[i]) > budget and keep:
                continue
            keep.add(i)
            used += len(sents[i])
        extr[e["qid"]] = "".join(s for i, s in enumerate(sents) if i in keep)
    # 生成式压缩：模型改写为要点式摘要
    jobs = []
    for it in items:
        e = it["e"]
        full = context_block(it["pool"][:5], docs, numbered=False)
        prompt = ("把下列证据压缩为要点式摘要，长度不超过原文四成。"
                  "所有数值、型号、故障码、条件句必须原样保留，不得改写或省略条件。\n\n" + full)
        jobs.append((e["qid"], [{"role": "user", "content": prompt}], 0.0))
    gen_out = run_many(jobs)
    # 下游问答：三种上下文
    jobs2, meta = [], {}
    for it in items:
        e = it["e"]
        full = context_block(it["pool"][:5], docs, numbered=False)
        variants = {"full": full, "extractive": extr[e["qid"]],
                    "generative": gen_out.get(e["qid"]) if isinstance(gen_out.get(e["qid"]), str) else ""}
        for name, ctx in variants.items():
            key = f"{name}|{e['qid']}"
            meta[key] = {"answer": e["answer"]}
            jobs2.append((key, [{"role": "user", "content": PROMPT.format(ctx=ctx, q=e["q"])}], 0.0))
    outs2 = run_many(jobs2)
    stats, rows = {}, []
    for it in items:
        e = it["e"]
        full = context_block(it["pool"][:5], docs, numbered=False)
        gold_doc_text = docs[e["gold"][0]]
        key_ents = entities(gold_doc_text)
        for name, ctx in (("extractive", extr[e["qid"]]),
                          ("generative", gen_out.get(e["qid"]) if isinstance(gen_out.get(e["qid"]), str) else "")):
            kept = entities(ctx)
            s = stats.setdefault(name, {"n": 0, "fact_kept": 0, "ent_sum": 0.0, "len_ratio": []})
            s["n"] += 1
            s["fact_kept"] += int(e_value_ok(ctx, e["answer"]))
            s["ent_sum"] += len(key_ents & kept) / max(1, len(key_ents))
            s["len_ratio"].append(len(ctx) / max(1, len(full)))
    for key, m in meta.items():
        ans = outs2.get(key)
        if not isinstance(ans, str):
            continue
        name = key.split("|")[0]
        s = stats.setdefault(name, {"n": 0, "fact_kept": 0, "ent_sum": 0.0, "len_ratio": []})
        qa = s.setdefault("qa", {"n": 0, "ok": 0})
        qa["n"] += 1
        qa["ok"] += int(e_value_ok(ans, m["answer"]))
        rows.append({"key": key, "output": ans})
    for s in stats.values():
        if s.get("len_ratio"):
            s["avg_len_ratio"] = round(sum(s.pop("len_ratio")) / s["n"], 3)
    save({"model": "deepseek-v4.1-flash", "stats": stats,
          "compressed": {it["e"]["qid"]: {"extractive": extr[it["e"]["qid"]],
                                          "generative": gen_out.get(it["e"]["qid"])} for it in items},
          "rows": rows}, args.out)


def cmd_order2(args):
    """难负例长上下文：30 篇证据，金标与同型号其他事项、同事项其他型号混排，
    比较金标位于第 1/10/20/30 位与相关度序时的正确率。"""
    docs = load_docs(Path(args.corpus))
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    prod_docs, item_docs = {}, {}
    for f in facts:
        prod_docs.setdefault(f["product"], set()).add(f["doc_id"])
        key = f.get("item") or f.get("part") or f.get("code")
        item_docs.setdefault(key, set()).add(f["doc_id"])
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = [e for e in evals if e["type"] == "fact"][:40]
    jobs, meta = [], {}
    for e in sel:
        gold = e["gold"][0]
        gf = next(f for f in facts if f["doc_id"] == gold)
        gkey = gf.get("item") or gf.get("part") or gf.get("code")
        rank = bm25_rank(docs, e["q"])
        hard = [d for d in rank if d in (prod_docs.get(gf["product"], set()) | item_docs.get(gkey, set())) and d != gold]
        rest = [d for d in rank if d != gold and d not in hard]
        pool_others = (hard + rest)[:29]
        variants = {"relevance": [d for d in rank if d == gold or d in pool_others][:30]}
        for pos in (1, 10, 20, 30):
            o = pool_others.copy()
            o.insert(pos - 1, gold)
            variants[f"pos{pos}"] = o
        for name, order in variants.items():
            key = f"{name}|{e['qid']}"
            meta[key] = {"answer": e["answer"]}
            jobs.append((key, [{"role": "user", "content": PROMPT.format(
                ctx=context_block(order, docs, numbered=False), q=e["q"])}], 0.0))
    outs = run_many(jobs)
    stats, rows = {}, []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        ok = e_value_ok(ans, m["answer"]) if ans.strip() else False
        s = stats.setdefault(key.split("|")[0], {"n": 0, "ok": 0})
        s["n"] += 1
        s["ok"] += int(ok)
        rows.append({"key": key, "ok": ok, "output": ans})
    save({"model": "deepseek-v4.1-flash", "stats": stats, "rows": rows}, args.out)


def cmd_dedup(args):
    """节级块：统计 top10 近重复、去重与相邻扩展对金标节召回的影响。"""
    from rank_bm25 import BM25Okapi
    from genlib import tokenize
    docs = load_docs(Path(args.corpus))
    chunks, owner, idx_in_doc = [], [], []
    for doc_id, text in docs.items():
        parts = [p for p in re.split(r"\n(?=## )", text) if p.strip()]
        for i, p in enumerate(parts):
            chunks.append(p)
            owner.append(doc_id)
            idx_in_doc.append(i)
    bm = BM25Okapi([tokenize(c) for c in chunks])
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    facts = {}
    for line in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines():
        f = json.loads(line)
        facts[f["doc_id"]] = f
    def body_tokens(c: str):
        lines = [ln for ln in c.splitlines() if not ln.startswith("#") and "文档编号" not in ln]
        return set(tokenize(" ".join(lines)))

    agg = {"n": 0, "top10_chunks": 0, "same_doc_extra": 0, "overlap_pairs": 0,
           "base_doc_R@5": 0, "base_doc_R@10": 0,
           "expand_hit@5": 0, "base_chunk_hit@5": 0, "dedup_chunk_hit@5": 0,
           "distinct_docs_top5_sum": 0}
    for e in evals:
        sc = bm.get_scores(tokenize(e["q"]))
        rank = sorted(range(len(chunks)), key=lambda i: -sc[i])
        top10 = rank[:10]
        agg["n"] += 1
        agg["top10_chunks"] += len(top10)
        seen_docs = set()
        for c in top10:
            if owner[c] in seen_docs:
                agg["same_doc_extra"] += 1
            seen_docs.add(owner[c])
        for a in range(len(top10)):
            for b in range(a + 1, len(top10)):
                ta, tb = body_tokens(chunks[top10[a]]), body_tokens(chunks[top10[b]])
                if ta and tb and len(ta & tb) / min(len(ta), len(tb)) > 0.5:
                    agg["overlap_pairs"] += 1
        gold = e["gold"][0]
        gold_chunks = {i for i, d in enumerate(owner) if d == gold}
        # 金标节：含金标答案串的节优先，否则该文档全部节
        gold_key = {i for i in gold_chunks if e["answer"] in chunks[i]} or gold_chunks
        doc_rank = []
        for c in rank:
            if owner[c] not in doc_rank:
                doc_rank.append(owner[c])
        agg["base_doc_R@5"] += int(gold in doc_rank[:5])
        agg["base_doc_R@10"] += int(gold in doc_rank[:10])
        top5 = rank[:5]
        agg["distinct_docs_top5_sum"] += len({owner[c] for c in top5})
        dedup_fill = []
        seen = set()
        for c in rank:
            if owner[c] not in seen:
                seen.add(owner[c])
                dedup_fill.append(c)
            if len(dedup_fill) == 5:
                break
        agg["dedup_chunk_hit@5"] += int(bool(set(dedup_fill) & gold_key))
        agg["base_chunk_hit@5"] += int(bool(set(top5) & gold_key))
        expanded = set(top5)
        pos = {c: j for j, c in enumerate(chunks)}
        by_doc = {}
        for i, d in enumerate(owner):
            by_doc.setdefault(d, []).append(i)
        for c in top5:
            sibs = by_doc[owner[c]]
            j = sibs.index(c)
            for nb in (j - 1, j + 1):
                if 0 <= nb < len(sibs):
                    expanded.add(sibs[nb])
        agg["expand_hit@5"] += int(bool(expanded & gold_key))
    save({"agg": agg}, args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["order", "order2", "truncate", "compress", "dedup"])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    {"order": cmd_order, "order2": cmd_order2, "truncate": cmd_truncate,
     "compress": cmd_compress, "dedup": cmd_dedup}[args.cmd](args)


if __name__ == "__main__":
    main()

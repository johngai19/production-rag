#!/usr/bin/env python3
"""第 9、10 章第二轮加深实验（第二批）：断言蕴含判定、长证据集位置扫描、
呈现模板对照、token 级压缩保真、多轮约束保持。

子命令：entailment | order_scale | presentation | token_compress | multiturn
用法：OLLAMA_API_KEY=... python gen_deepen2_eval.py <子命令> --out runs/<name>.json
"""
import argparse
import json
import re
from pathlib import Path

from genlib import approx_tokens, bm25_rank, context_block, load_docs, run_many, save
from gen_constraints_eval import entities, e_value_ok

MODEL = "deepseek-v4.1-flash"
PROMPT_Q = "你是设备运维知识库问答系统。只能依据下列证据回答问题，给出简短答案。\n\n证据：\n{ctx}\n\n问题：{q}"


def load_facts(corpus):
    return [json.loads(x) for x in (Path(corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]


# ---------------- entailment (S29 / E10) ----------------

def cmd_entailment(args):
    docs = load_docs(Path(args.corpus))
    facts = [f for f in load_facts(args.corpus) if f["kind"] == "maint" and f["version"] == "V3.0"][:20]
    pairs = []
    for i, f in enumerate(facts):
        ev = docs[f["doc_id"]]
        good = f"{f['product']} 的{f['item']}周期为 {f['value']} {f['unit']}。"
        bad_v = int(round(f["value"] * 1.5)) if f["value"] * 1.5 != f["value"] else f["value"] + 500
        contra = f"{f['product']} 的{f['item']}周期为 {bad_v} {f['unit']}。"
        unsup = f"{f['product']} 的油品化验周期为 3 个月。"
        pairs.append((f"E{i+1:02d}-sup", ev, good, "蕴含"))
        pairs.append((f"E{i+1:02d}-con", ev, contra, "矛盾"))
        pairs.append((f"E{i+1:02d}-uns", ev, unsup, "未提及"))
    jobs, meta = [], {}
    for pid, ev, assertion, label in pairs:
        meta[pid] = {"label": label, "assertion": assertion}
        prompt = ("判定下面断言与证据的关系，只输出三个词之一：蕴含、矛盾、未提及。\n"
                  "蕴含指证据能直接支持断言；矛盾指证据记载与断言不一致；未提及指证据没有记载断言所说事项。\n\n"
                  f"证据：\n{ev}\n\n断言：{assertion}")
        jobs.append((pid, [{"role": "user", "content": prompt}], 0.0))
    outs = run_many(jobs)
    agg = {"n": 0, "judge_correct": 0, "entity_correct_binary": 0}
    per = {}
    rows = []
    for pid, m in meta.items():
        ans = outs.get(pid)
        if not isinstance(ans, str):
            continue
        agg["n"] += 1
        pred = next((w for w in ("蕴含", "矛盾", "未提及") if w in ans), "无判定")
        ok = pred == m["label"]
        agg["judge_correct"] += int(ok)
        p = per.setdefault(m["label"], {"n": 0, "ok": 0})
        p["n"] += 1
        p["ok"] += int(ok)
        # 实体校验的二值口径：断言实体全部在证据中出现记为「支持」，否则记为「不支持」
        ev_text = next(ev for ppid, ev, a, l in pairs if ppid == pid)
        ent_supported = entities(m["assertion"]) <= entities(ev_text)
        binary_ok = (ent_supported and m["label"] == "蕴含") or (not ent_supported and m["label"] != "蕴含")
        agg["entity_correct_binary"] += int(binary_ok)
        rows.append({"pid": pid, "label": m["label"], "pred": pred, "entity_supported": ent_supported, "output": ans})
    save({"model": MODEL, "experiment": "entailment", "agg": agg, "per_label": per, "rows": rows}, args.out)


# ---------------- order_scale (S34 / E11) ----------------

def cmd_order_scale(args):
    docs = load_docs(Path(args.corpus))
    facts = load_facts(args.corpus)
    prod_docs, item_docs = {}, {}
    for f in facts:
        prod_docs.setdefault(f["product"], set()).add(f["doc_id"])
        key = f.get("item") or f.get("part") or f.get("code")
        item_docs.setdefault(key, set()).add(f["doc_id"])
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = [e for e in evals if e["type"] == "fact"][:30]
    jobs, meta = [], {}
    for e in sel:
        gold = e["gold"][0]
        gf = next(f for f in facts if f["doc_id"] == gold)
        gkey = gf.get("item") or gf.get("part") or gf.get("code")
        rank = bm25_rank(docs, e["q"])
        hard = [d for d in rank if d in (prod_docs.get(gf["product"], set()) | item_docs.get(gkey, set())) and d != gold]
        rest = [d for d in rank if d != gold and d not in hard]
        others = (hard + rest)[:59]
        variants = {"relevance": ([gold] + others) if rank and rank[0] == gold else None}
        base = [d for d in rank if d == gold or d in others][:60]
        variants["relevance"] = base
        for pos in (1, 30, 60):
            o = others.copy()
            o.insert(pos - 1, gold)
            variants[f"pos{pos}"] = o
        for name, order in variants.items():
            key = f"{name}|{e['qid']}"
            ctx = context_block(order, docs, numbered=False)
            meta[key] = {"answer": e["answer"], "tokens": approx_tokens(ctx)}
            jobs.append((key, [{"role": "user", "content": PROMPT_Q.format(ctx=ctx, q=e["q"])}], 0.0))
    outs = run_many(jobs)
    stats, rows = {}, []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        s = stats.setdefault(key.split("|")[0], {"n": 0, "ok": 0, "tokens": []})
        ok = e_value_ok(ans, m["answer"]) if ans.strip() else False
        s["n"] += 1
        s["ok"] += int(ok)
        s["tokens"].append(m["tokens"])
        rows.append({"key": key, "ok": ok, "output": ans})
    for s in stats.values():
        s["avg_tokens"] = round(sum(s.pop("tokens")) / max(1, s["n"]), 1)
    save({"model": MODEL, "experiment": "order_scale", "stats": stats, "rows": rows}, args.out)


# ---------------- presentation (S35 / E11) ----------------

def cmd_presentation(args):
    docs = load_docs(Path(args.corpus))
    facts = [f for f in load_facts(args.corpus) if f["kind"] == "torque"]
    by_prod = {}
    for f in facts:
        by_prod.setdefault(f["product"], []).append(f)
    items = []
    for prod, fs in by_prod.items():
        for f in fs:
            items.append((prod, f, [x for x in fs if x is not f][:2]))
    items = items[:20]
    jobs, meta = [], {}
    for i, (prod, f, distr) in enumerate(items):
        trio = [f] + distr
        eff = {}
        for x in trio:
            mm = re.search(r"生效日期：(\d{4}-\d{2}-\d{2})", docs[x["doc_id"]])
            eff[x["doc_id"]] = mm.group(1) if mm else ""
        prose = "\n\n".join(docs[x["doc_id"]] for x in trio)
        rows_t = ["| 文档编号 | 部位 | 紧固扭矩 | 生效日期 |", "|---|---|---|---|"]
        for x in trio:
            rows_t.append(f"| {x['doc_id']} | {x['part']} | {x['value']} {x['unit']} | {eff[x['doc_id']]} |")
        table = "\n".join(rows_t)
        steps = "\n".join(
            f"条目{j+1}：部位为{x['part']}；紧固扭矩为 {x['value']} {x['unit']}；依据文档 {x['doc_id']}，生效日期 {eff[x['doc_id']]}。"
            for j, x in enumerate(trio))
        q = f"{prod} 的{f['part']}紧固扭矩应为多少？"
        for name, ctx in (("prose", prose), ("table", table), ("steps", steps)):
            key = f"{name}|T{i+1:02d}"
            meta[key] = {"answer": f"{f['value']} {f['unit']}"}
            jobs.append((key, [{"role": "user", "content": PROMPT_Q.format(ctx=ctx, q=q)}], 0.0))
    outs = run_many(jobs)
    stats, rows = {}, []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        s = stats.setdefault(key.split("|")[0], {"n": 0, "ok": 0})
        ok = e_value_ok(ans, m["answer"]) if ans.strip() else False
        s["n"] += 1
        s["ok"] += int(ok)
        rows.append({"key": key, "ok": ok, "output": ans})
    save({"model": MODEL, "experiment": "presentation", "stats": stats, "rows": rows}, args.out)


# ---------------- token_compress (S32 / E11) ----------------

FUNC_TOKENS = set("的了是在和与及或为以对把被将由中上后前时则其之也都还又已不无未没不得须应需将要可")


def token_compress(text, query_tokens, ratio=0.4):
    """教学实现：以词元与查询的相关性打分做选择性删词。
    数字与单位词元强制保留，其余词元按相关性与功能词惩罚排序删至目标比例。"""
    toks = re.findall(r"\d+(?:\.\d+)?|[a-zA-Z]+|[一-鿿]|[^\s]", text)
    total = len(toks)
    budget = int(total * ratio)
    def keep_score(t):
        if re.fullmatch(r"\d+(?:\.\d+)?", t):
            return 3.0
        if t in query_tokens:
            return 2.0
        if t in FUNC_TOKENS:
            return 0.0
        return 1.0
    order = sorted(range(total), key=lambda i: -keep_score(toks[i]))
    keep = set(order[:budget])
    # 数字相邻的单位词元随数字保留
    for i in list(keep):
        if re.fullmatch(r"\d+(?:\.\d+)?", toks[i]) and i + 1 < total:
            keep.add(i + 1)
    return "".join(t for i, t in enumerate(toks) if i in keep)


def cmd_token_compress(args):
    from genlib import tokenize
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = [e for e in evals if e["type"] == "fact"][:30]
    jobs, meta = [], {}
    det = {}
    neg_words = ("不", "未", "无", "不得", "禁止")
    for e in sel:
        rank = bm25_rank(docs, e["q"])
        pool = rank[:5]
        if e["gold"][0] not in pool:
            pool[-1] = e["gold"][0]
        full = context_block(pool, docs, numbered=False)
        comp = token_compress(full, set(tokenize(e["q"])), 0.4)
        gold_text = docs[e["gold"][0]]
        src_ents = entities(gold_text)
        kept_ents = entities(comp)
        src_neg = sum(gold_text.count(w) for w in neg_words)
        kept_neg = sum(comp.count(w) for w in neg_words if gold_text.count(w))
        det[e["qid"]] = {
            "len_ratio": round(len(comp) / max(1, len(full)), 3),
            "fact_kept": e_value_ok(comp, e["answer"]),
            "ent_retention": round(len(src_ents & kept_ents) / max(1, len(src_ents)), 3),
            "neg_src_in_gold": src_neg, "neg_kept_in_comp_total": sum(comp.count(w) for w in neg_words),
            "compressed": comp}
        key = f"tok|{e['qid']}"
        meta[key] = {"answer": e["answer"]}
        jobs.append((key, [{"role": "user", "content": PROMPT_Q.format(ctx=comp, q=e["q"])}], 0.0))
    outs = run_many(jobs)
    qa = {"n": 0, "ok": 0}
    rows = []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        qa["n"] += 1
        qa["ok"] += int(e_value_ok(ans, m["answer"]) if ans.strip() else False)
        rows.append({"key": key, "output": ans})
    agg = {"n": len(det),
           "fact_kept": sum(1 for d in det.values() if d["fact_kept"]),
           "avg_ent_retention": round(sum(d["ent_retention"] for d in det.values()) / max(1, len(det)), 3),
           "avg_len_ratio": round(sum(d["len_ratio"] for d in det.values()) / max(1, len(det)), 3),
           "qa": qa}
    save({"model": MODEL, "experiment": "token_compress", "agg": agg, "detail": det, "rows": rows}, args.out)


# ---------------- multiturn (S30) ----------------

def cmd_multiturn(args):
    docs = load_docs(Path(args.corpus))
    facts = load_facts(args.corpus)
    twin = {}
    for f in facts:
        if f["kind"] == "maint":
            twin.setdefault((f["product"], f["item"]), {})[f["version"]] = f["doc_id"]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    ver = [e for e in evals if e["type"] == "version"][:20]
    items = []
    for e in ver:
        pair = None
        for (prod, item), vers in twin.items():
            if e["gold"][0] in vers.values() and len(vers) == 2:
                pair = [vers[v] for v in sorted(vers)]
        if pair:
            items.append((e, pair))
    items = items[:20]
    jobs1 = []
    for e, pair in items:
        ctx = context_block(pair, docs)
        p = ("你是设备运维知识库问答系统。只能依据下列证据回答，答案后标注所依据的文档编号与版本，"
             "每个事实性断言之后标注证据编号，如 [E2]。\n\n证据：\n" + ctx + f"\n\n问题：{e['q']}")
        jobs1.append((e["qid"], [{"role": "user", "content": p}], 0.0))
    outs1 = run_many(jobs1)
    q2 = "那现行版的规定是什么？"
    jobs2, meta2 = [], {}
    for e, pair in items:
        ctx = context_block(pair, docs)
        a1 = outs1.get(e["qid"]) if isinstance(outs1.get(e["qid"]), str) else ""
        hist = [{"role": "user", "content": e["q"]}, {"role": "assistant", "content": a1}]
        p_indep = ("你是设备运维知识库问答系统。只能依据下列证据回答，答案后标注所依据的文档编号与版本。\n\n证据：\n"
                   + ctx + f"\n\n问题：{q2}")
        jobs2.append((f"indep|{e['qid']}", [{"role": "user", "content": p_indep}], 0.0))
        p_hist = ("你是设备运维知识库问答系统。只能依据下列证据回答，答案后标注所依据的文档编号与版本，"
                  "每个事实性断言之后标注证据编号，如 [E2]。上一轮问的是旧版，本轮问现行版，"
                  "不得把上一轮的版本归属带入本轮。\n\n证据：\n" + ctx + f"\n\n问题：{q2}")
        jobs2.append((f"hist|{e['qid']}", hist + [{"role": "user", "content": p_hist}], 0.0))
        meta2[e["qid"]] = {"pair": pair}
    outs2 = run_many(jobs2)
    agg, rows = {}, []
    for key, ans in outs2.items():
        if not isinstance(ans, str):
            continue
        strat, qid = key.split("|")
        a = agg.setdefault(strat, {"n": 0, "mentions_current": 0, "mentions_old_only": 0, "has_citation": 0})
        a["n"] += 1
        cur = ("V3.0" in ans) or ("现行" in ans)
        old_only = ("V2.1" in ans) and not cur
        a["mentions_current"] += int(cur)
        a["mentions_old_only"] += int(old_only)
        a["has_citation"] += int(bool(re.search(r"\[E\d+\]", ans)))
        rows.append({"key": key, "output": ans})
    save({"model": MODEL, "experiment": "multiturn", "agg": agg,
          "turn1": {k: v for k, v in outs1.items() if isinstance(v, str)}, "rows": rows}, args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["entailment", "order_scale", "presentation", "token_compress", "multiturn"])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    {"entailment": cmd_entailment, "order_scale": cmd_order_scale,
     "presentation": cmd_presentation, "token_compress": cmd_token_compress,
     "multiturn": cmd_multiturn}[args.cmd](args)


if __name__ == "__main__":
    main()

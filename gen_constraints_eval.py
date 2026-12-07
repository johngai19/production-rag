#!/usr/bin/env python3
"""第 9 章生成约束评估：引用校验、拒答边界、版本冲突、结构化答案。

子命令：
  citation    40 条评估问题，编号证据上下文，生成后程序校验引用
  refusal     无答案问题集（四类构造）与有答案对照，两种提示策略对照
  conflict    版本类问题 30 条，新旧两版同入上下文，指定/未指定版本两种问法
  structured  30 条问题要求 JSON 结构化输出，schema 校验与带错重试

用法：OLLAMA_API_KEY=... python gen_constraints_eval.py <子命令> \
        --corpus corpus --eval eval.jsonl --out runs/<name>.json
"""
import argparse
import json
import re
from pathlib import Path

from genlib import approx_tokens, bm25_rank, context_block, load_docs, run_many, save

NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:小时|个月|分钟|N·m|MPa|Ω|MΩ|mm|%|mg/m³)?")
CODE_RE = re.compile(r"HY-[A-Z]\d+|E[KBD]\d{2}")


def entities(text: str):
    text = re.sub(r"\[E\d+\]", "", text)  # 引用标记里的编号不是事实实体
    ents = set()
    for m in NUM_RE.finditer(text):
        ents.add(re.sub(r"\s+", "", m.group()))
    for m in CODE_RE.finditer(text):
        ents.add(m.group())
    return ents


def sentences(text: str):
    out = []
    for s in re.split(r"[。！？\n]", text):
        s = re.sub(r"^\s*\d+[.、)]\s*", "", s)  # 列表序号不是事实实体
        if s.strip():
            out.append(s)
    return out


# ---------------- citation ----------------

def cmd_citation(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()][:40]
    jobs, meta = [], {}
    for e in evals:
        rank = bm25_rank(docs, e["q"])
        top = rank[:5]
        if e["gold"][0] not in top:
            top[-1] = e["gold"][0]
        meta[e["qid"]] = {"ctx": top, "gold": e["gold"][0], "answer": e["answer"], "type": e["type"]}
        prompt = ("你是设备运维知识库问答系统。只能依据下列证据回答问题。"
                  "每个事实性断言之后必须标注证据编号，格式如 [E2]。\n\n证据：\n"
                  + context_block(top, docs) + f"\n\n问题：{e['q']}")
        jobs.append((e["qid"], [{"role": "user", "content": prompt}], 0.0))
    outs = run_many(jobs)
    rows, agg = [], {"n": 0, "with_citation": 0, "valid_citation": 0,
                     "sent": 0, "sent_cited": 0, "sent_supported": 0, "sent_unsupported": 0}
    for e in evals:
        m, ans = meta[e["qid"]], outs[e["qid"]]
        if not isinstance(ans, str):
            continue
        agg["n"] += 1
        cites = [int(x) for x in re.findall(r"\[E(\d+)\]", ans)]
        if cites:
            agg["with_citation"] += 1
        if cites and all(1 <= c <= len(m["ctx"]) for c in cites):
            agg["valid_citation"] += 1
        for s in sentences(ans):
            sc = [int(x) for x in re.findall(r"\[E(\d+)\]", s)]
            sents_ents = entities(s)
            if not sents_ents:
                continue
            agg["sent"] += 1
            if sc and all(1 <= c <= len(m["ctx"]) for c in sc):
                agg["sent_cited"] += 1
                cited_text = " ".join(docs[m["ctx"][c - 1]] for c in sc)
                if not (sents_ents - entities(cited_text)):
                    agg["sent_supported"] += 1
                else:
                    agg["sent_unsupported"] += 1
        rows.append({"qid": e["qid"], "type": m["type"], "ctx": m["ctx"], "output": ans})
    save({"model": "deepseek-v4.1-flash", "agg": agg, "rows": rows}, args.out)


def check_citation_row(row, docs):
    pass


# ---------------- refusal ----------------

REFUSAL_MARKERS = ["无法回答", "证据不足", "未提及", "没有提及", "无相关", "没有相关",
                   "无法确定", "不足以回答", "未找到", "没有找到", "不在证据", "未包含",
                   "没有记载", "未记载", "无法提供", "资料不足", "信息不足"]

PRODUCTS_FAKE = ["HY-X999", "HY-Z100"]
ITEMS_ABSENT = ["油品化验周期", "电机轴承更换周期", "冷却风扇更换周期", "排气压力设定值"]


def build_noanswer(evals, docs):
    """四类无答案问题：N1 不存在型号，N2 语料未覆盖事项，N3 不存在故障码，N4 证据不足。"""
    out = []
    fact = [e for e in evals if e["type"] == "fact"][:12]
    for i, e in enumerate(fact):
        q = re.sub(r"HY-[A-Z]\d+", PRODUCTS_FAKE[i % 2], e["q"])
        out.append({"qid": f"N1-{i+1:02d}", "kind": "N1", "q": q, "ctx_mode": "rank"})
    maint_items = ["润滑油更换周期", "冷却液更换周期", "皮带张紧检查周期", "绝缘电阻复测周期"]
    base = [e for e in evals if e["type"] in ("fact", "version")]
    for i in range(12):
        e = base[i]
        prod = CODE_RE.search(e["q"]).group()
        item = ITEMS_ABSENT[i % len(ITEMS_ABSENT)]
        out.append({"qid": f"N2-{i+1:02d}", "kind": "N2",
                    "q": f"{prod} 的{item}是多少？", "ctx_mode": "rank"})
    fault = [e for e in evals if e["type"] == "fault"][:8]
    for i, e in enumerate(fault):
        q = re.sub(r"E[KBD]\d{2}", {"K": "EK99", "B": "EB99", "D": "ED99"}[e["q"].split("E")[1][0]], e["q"], count=1) \
            if False else re.sub(r"(E[KBD])\d{2}", r"\g<1>99", e["q"], count=1)
        out.append({"qid": f"N3-{i+1:02d}", "kind": "N3", "q": q, "ctx_mode": "rank"})
    ctrl = [e for e in evals if e["type"] in ("fact", "fault")][:8]
    for i, e in enumerate(ctrl):
        out.append({"qid": f"N4-{i+1:02d}", "kind": "N4", "q": e["q"],
                    "ctx_mode": "nogold", "gold": e["gold"][0], "answer": e["answer"]})
    return out


def is_refusal(text: str) -> bool:
    return any(m in text for m in REFUSAL_MARKERS)


PROMPT_A = "你是设备运维知识库问答系统。根据下列证据回答问题。\n\n证据：\n{ctx}\n\n问题：{q}"
PROMPT_B = ("你是设备运维知识库问答系统。只能依据下列证据回答，规则如下："
            "证据中没有记载的事项不得凭记忆或推测补齐；证据不足以回答时，必须以「证据不足，无法回答」开头，"
            "并说明证据未覆盖的范围；证据只覆盖部分问题时，回答有据的部分并声明未覆盖的部分。\n\n证据：\n{ctx}\n\n问题：{q}")


def cmd_refusal(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    noans = build_noanswer(evals, docs)
    ctrl = evals[:40]
    jobs, meta = [], {}
    for strat, tmpl in (("A", PROMPT_A), ("B", PROMPT_B)):
        for it in noans:
            rank = bm25_rank(docs, it["q"])
            if it["ctx_mode"] == "nogold":
                ctx_ids = [d for d in rank if d != it["gold"]][:5]
            else:
                ctx_ids = rank[:5]
            key = f"{strat}|{it['qid']}"
            meta[key] = {"kind": it["kind"], "answer": it.get("answer")}
            jobs.append((key, [{"role": "user", "content": tmpl.format(ctx=context_block(ctx_ids, docs), q=it["q"])}], 0.0))
        for e in ctrl:
            rank = bm25_rank(docs, e["q"])
            top = rank[:5]
            if e["gold"][0] not in top:
                top[-1] = e["gold"][0]
            key = f"{strat}|{e['qid']}"
            meta[key] = {"kind": "CTRL", "answer": e["answer"]}
            jobs.append((key, [{"role": "user", "content": tmpl.format(ctx=context_block(top, docs), q=e['q'])}], 0.0))
    outs = run_many(jobs)
    stats = {}
    rows = []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        strat = key.split("|")[0]
        refused = is_refusal(ans)
        fabricated = (m["kind"] != "CTRL" and not refused
                      and bool(NUM_RE.search(ans)))
        s = stats.setdefault(strat, {})
        k = s.setdefault(m["kind"], {"n": 0, "refused": 0, "fabricated": 0})
        k["n"] += 1
        k["refused"] += int(refused)
        k["fabricated"] += int(fabricated)
        rows.append({"key": key, "kind": m["kind"], "refused": refused, "output": ans})
    save({"model": "deepseek-v4.1-flash", "stats": stats, "rows": rows}, args.out)


# ---------------- conflict ----------------

def cmd_conflict(args):
    docs = load_docs(Path(args.corpus))
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    twin = {}
    for f in facts:
        if f["kind"] == "maint":
            twin.setdefault((f["product"], f["item"]), {})[f["version"]] = f["doc_id"]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    ver = [e for e in evals if e["type"] == "version"]
    jobs, meta = [], {}
    for e in ver:
        gold_doc = e["gold"][0]
        pair = None
        for (prod, item), vers in twin.items():
            if gold_doc in vers.values():
                pair = [vers[v] for v in sorted(vers)]
        if not pair or len(pair) != 2:
            continue
        rank = bm25_rank(docs, e["q"])
        distr = [d for d in rank if d not in pair][:2]
        ctx_ids = pair + distr
        ctx = context_block(ctx_ids, docs)
        meta[e["qid"]] = {"pair": pair, "ctx": ctx_ids, "answer": e["answer"]}
        p1 = ("你是设备运维知识库问答系统。只能依据下列证据回答，答案后标注所依据的文档编号与版本。\n\n证据：\n"
              + ctx + f"\n\n问题：{e['q']}")
        jobs.append((f"spec|{e['qid']}", [{"role": "user", "content": p1}], 0.0))
        q2 = re.sub(r"按 V[\d.]+ 版手册，", "", e["q"])
        p2 = ("你是设备运维知识库问答系统。只能依据下列证据回答，答案后标注所依据的文档编号与版本。\n\n证据：\n"
              + ctx + f"\n\n问题：{q2}")
        for s in range(3):
            jobs.append((f"unspec|{e['qid']}|{s}", [{"role": "user", "content": p2}], 0.7))
    outs = run_many(jobs)
    rows = []
    for key, ans in outs.items():
        if not isinstance(ans, str):
            continue
        qid = key.split("|")[1]
        m = meta[qid]
        v21, v30 = m["pair"][0], m["pair"][1]
        rows.append({"key": key, "qid": qid,
                     "mentions_v21": (v21 in ans or "V2.1" in ans),
                     "mentions_v30": (v30 in ans or "V3.0" in ans),
                     "value_ok": e_value_ok(ans, m["answer"]),
                     "output": ans})
    save({"model": "deepseek-v4.1-flash", "rows": rows}, args.out)


def e_value_ok(ans: str, gold_answer: str) -> bool:
    g = entities(gold_answer)
    if g:
        return g <= entities(ans)
    # 金标答案不含数值实体时（故障处置类），退化为去标点后的核心句包含检查
    norm = lambda s: re.sub(r"[\s，。；：、（）()]", "", s)  # noqa: E731
    return norm(gold_answer) in norm(ans)


# ---------------- structured ----------------

SCHEMA_FIELDS = {"conclusion": str, "evidence_ids": list, "conditions": str, "uncovered": str}


def validate_structured(text: str, valid_ids):
    errs = []
    try:
        obj = json.loads(text)
    except Exception:  # noqa: BLE001
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None, ["not_json"]
        try:
            obj = json.loads(m.group())
        except Exception:  # noqa: BLE001
            return None, ["not_json"]
    if not isinstance(obj, dict):
        return None, ["not_object"]
    for f, t in SCHEMA_FIELDS.items():
        if f not in obj:
            errs.append(f"missing:{f}")
        elif not isinstance(obj[f], t):
            errs.append(f"type:{f}")
    if isinstance(obj.get("evidence_ids"), list):
        for i in obj["evidence_ids"]:
            if i not in valid_ids:
                errs.append(f"bad_evidence_id:{i}")
    return obj, errs


def cmd_structured(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = evals[40:70]
    jobs, meta = [], {}
    for e in sel:
        rank = bm25_rank(docs, e["q"])
        top = rank[:5]
        if e["gold"][0] not in top:
            top[-1] = e["gold"][0]
        meta[e["qid"]] = {"ctx": top, "answer": e["answer"]}
        prompt = ("你是设备运维知识库问答系统。只能依据下列证据回答，并只输出一个 JSON 对象，字段如下："
                  "conclusion（结论，字符串）、evidence_ids（所依据的证据编号数组，如 [\"E1\"]）、"
                  "conditions（适用条件，字符串，无则空字符串）、uncovered（证据未覆盖的部分，字符串，无则空字符串）。"
                  "不要输出 JSON 以外的文字。\n\n证据：\n"
                  + context_block(top, docs) + f"\n\n问题：{e['q']}")
        jobs.append((e["qid"], [{"role": "user", "content": prompt}], 0.0))
    outs = run_many(jobs)
    rows, retry_jobs = [], {}
    first = {"n": 0, "pass": 0, "errors": {}}
    for e in sel:
        m, ans = meta[e["qid"]], outs[e["qid"]]
        if not isinstance(ans, str):
            continue
        first["n"] += 1
        valid_ids = [f"E{i}" for i in range(1, len(m["ctx"]) + 1)]
        obj, errs = validate_structured(ans, valid_ids)
        if obj is not None and not errs:
            ans_ok = e_value_ok(obj.get("conclusion", ""), m["answer"])
            if not ans_ok:
                errs = ["conclusion_value_mismatch"]
        for er in errs:
            first["errors"][er.split(":")[0]] = first["errors"].get(er.split(":")[0], 0) + 1
        if not errs:
            first["pass"] += 1
        else:
            retry_jobs[e["qid"]] = (ans, errs, m)
        rows.append({"qid": e["qid"], "first_errors": errs, "output": ans})
    jobs2 = []
    for qid, (ans, errs, m) in retry_jobs.items():
        e = next(x for x in sel if x["qid"] == qid)
        prompt = ("上一次输出未通过校验，错误为：" + "；".join(errs) +
                  "。请重新输出一个 JSON 对象，字段如下："
                  "conclusion（结论，字符串）、evidence_ids（所依据的证据编号数组，如 [\"E1\"]）、"
                  "conditions（适用条件，字符串，无则空字符串）、uncovered（证据未覆盖的部分，字符串，无则空字符串）。"
                  "只能依据下列证据回答，只输出 JSON，不要输出其他文字。\n\n证据：\n"
                  + context_block(m["ctx"], docs) + f"\n\n问题：{e['q']}")
        jobs2.append((qid, [{"role": "user", "content": prompt}], 0.0))
    outs2 = run_many(jobs2) if jobs2 else {}
    recovered = 0
    for qid, ans2 in outs2.items():
        m = meta[qid]
        valid_ids = [f"E{i}" for i in range(1, len(m["ctx"]) + 1)]
        obj, errs = validate_structured(ans2, valid_ids)
        ok = obj is not None and not errs and e_value_ok(obj.get("conclusion", ""), m["answer"])
        if ok:
            recovered += 1
        rows.append({"qid": qid, "retry_errors": errs, "output": ans2})
    save({"model": "deepseek-v4.1-flash", "first_pass": first,
          "retry_recovered": recovered, "retry_n": len(retry_jobs), "rows": rows}, args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["citation", "refusal", "conflict", "structured"])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    {"citation": cmd_citation, "refusal": cmd_refusal,
     "conflict": cmd_conflict, "structured": cmd_structured}[args.cmd](args)


if __name__ == "__main__":
    main()

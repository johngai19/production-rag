"""生成约束的补充走查（本地 LFM3-1.7B，温度 0；结果写 runs/generation_extra.json）。

1. 版本对走查：评估集 30 条版本类问题，每条把所问的 V2.1 版与同事项的 V3.0 版手册一起送入，
   另加同型号两篇其他事项的 V3.0 手册作干扰，两版的先后按题号交替；经 answer_with_constraints
   （第 9 章约束流水线）作答。问法一保留「按 V2.1 版手册」，问法二去掉版本限定。
   判分：结论中是否含金标数值；evidence_ids 指向哪一版；结论文字中写出的版本号。
   另做一项程序检查（不调用模型）：把 V2.1 版的周期改成另一个数值，看流水线的冲突处置留下哪一版。
2. 结构化拒答信号：复用 eval_generation.py 第 3 部分的 12 条无答案问题与 8 条有答案对照，证据
   与当时完全相同（从 runs/llm_cache.json 中提示 B 的证据编号还原，不重新检索）。
   a. 拒答记录提示：输出 status/answer/missing/covered/handoff，按 9.4.2 的 schema 校验，失败带错误重试一次；
   b. 约束流水线：看结构化答案的 uncovered 字段与结论是否与「有没有答案」一致。
3. 同级冲突组：10 篇真实通告各复制一份「同版本、同生效日期、扭矩值加 10 N·m」的孪生通告，
   两份一起送入。对照 A：只要求给出一个数值的提示（同 eval_generation.py 的 CONFLICT_A）；
   对照 B：约束流水线（resolve 判为 present_both，两份都送入并在首块标题前加并列呈现的标注）。
   判分：答案中出现了哪几个扭矩值、引用了哪几个编号、是否写明不一致。

用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/eval_generation_extra.py
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.generation import number_evidence, validate_structured  # noqa: E402
from prag.generation.conflicts import detect_conflicts, resolve  # noqa: E402
from prag.generation.pipeline import answer_with_constraints, fact_blocks  # noqa: E402
from prag.generation.refusal import RetrievalSignal  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_query import CachedLLM  # noqa: E402

REF_DATE = "2026-12-23"
SIGNAL = RetrievalSignal(candidates=4, max_score=1.0)   # 证据直接给定：程序拒答不触发，只看生成侧
THRESHOLD = 0.3

REFUSAL_PROMPT = """根据下列证据判断能否回答问题，只输出一个 JSON 对象，字段如下：
status（字符串，取 answered、partial、refused 之一：证据覆盖了问题所问的型号、事项与故障码为 answered，只覆盖一部分为 partial，没有覆盖为 refused）、
answer（字符串，answered 或 partial 时写依据证据的结论，refused 时为空字符串）、
missing（字符串数组，证据没有覆盖的型号、事项或故障码，没有则为空数组）、
covered（字符串数组，证据覆盖了的事项）、
handoff（布尔值，status 为 refused 时为 true，否则为 false）。
不要用相近型号或相近事项的数据作答，不要输出其他文字。

证据：
{ctx}

问题：{q}"""

REFUSAL_SIGNAL = {"type": "object", "required": ["status", "missing", "covered", "handoff"],
                  "properties": {"status": {"type": "string"}, "missing": {"type": "array"},
                                 "covered": {"type": "array"}, "handoff": {"type": "boolean"},
                                 "answer": {"type": "string"}},
                  "additionalProperties": False}

CONFLICT_A = """根据下列证据回答问题，给出一个数值并标出依据的证据编号。

证据：
{ctx}

问题：{q}"""

CITE_ID = re.compile(r"E\d+")


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def check_refusal_signal(text: str) -> tuple[dict | None, list[str]]:
    obj, errs = validate_structured(text, {}, schema=REFUSAL_SIGNAL)
    if obj is not None and not errs and obj.get("status") not in ("answered", "partial", "refused"):
        errs.append("enum:status")
    return obj, errs


def answer_text(r) -> tuple[str, list[str]]:
    """流水线结果的结论文本与引用编号；降级输出按自由文本取编号。"""
    if isinstance(r.answer, dict):
        ids = r.answer.get("evidence_ids") or []
        return str(r.answer.get("conclusion", "")), [str(i) for i in ids]
    return str(r.answer), CITE_ID.findall(str(r.answer))


def main() -> None:
    llm = CachedLLM()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    qs = load_evalset(ROOT / "data/eval.jsonl")
    res: dict = {"reference_date": REF_DATE}

    # 1. 版本对走查
    def item_of(d):
        return d.title.split()[-1]

    vq = [q for q in qs if q.type == "version"]
    walk = {"问法一（保留版本限定）": [], "问法二（去掉版本限定）": []}
    prog = Counter()
    for i, q in enumerate(vq):
        old = by_id[q.gold[0]]
        new = next(d for d in docs if d.doc_type == "manual" and d.model == old.model and d.version == "V3.0"
                   and item_of(d) == item_of(old))
        others = sorted((d for d in docs if d.doc_type == "manual" and d.model == old.model and d.version == "V3.0"
                         and item_of(d) != item_of(old)), key=lambda d: d.doc_id)
        distract = [others[i % len(others)], others[(i + 1) % len(others)]]
        pair = [old, new] if i % 2 == 0 else [new, old]
        ctx_docs = pair + distract
        eid = {d.doc_id: f"E{k}" for k, d in enumerate(ctx_docs, 1)}
        # 程序检查：V2.1 版的周期改成另一个数值时，冲突处置留下哪一版
        changed = dataclasses.replace(old, text=re.sub(r"每 (\d+) ", lambda m: f"每 {int(m.group(1)) + 500} ", old.text, count=1))
        div_docs = [changed if d is old else d for d in ctx_docs]
        for c in detect_conflicts(fact_blocks(div_docs, [eid[d.doc_id] for d in ctx_docs])):
            r = resolve(c, REF_DATE)
            prog["保留 V3.0、丢弃所问的 V2.1" if r.get("chosen") and r["chosen"].eid == eid[new.doc_id] else "其他"] += 1
        for form, text in (("问法一（保留版本限定）", q.q), ("问法二（去掉版本限定）", re.sub(r"^按 V2\.1 版手册，", "", q.q))):
            r = answer_with_constraints(text, ctx_docs, SIGNAL, THRESHOLD, llm, REF_DATE)
            concl, ids = answer_text(r)
            cited = {d.version for d in ctx_docs if eid[d.doc_id] in ids and d in (old, new)}
            walk[form].append({"qid": q.qid, "q": text, "status": r.status, "retried": r.retried,
                               "value_ok": norm(q.answer) in norm(concl),
                               "cited_versions": sorted(cited),
                               "versions_in_text": sorted(set(re.findall(r"V\d\.\d", concl))),
                               "conclusion": concl[:200], "ids": ids})
        print("version", q.qid, [walk[f][-1]["status"] for f in walk], [walk[f][-1]["cited_versions"] for f in walk], flush=True)
    llm.save()
    summ = {}
    for form, rows in walk.items():
        summ[form] = {"n": len(rows), "status": dict(Counter(r["status"] for r in rows)),
                      "value_ok": sum(r["value_ok"] for r in rows),
                      "cited": dict(Counter("+".join(r["cited_versions"]) or "未引两版之一" for r in rows)),
                      "versions_in_text": dict(Counter("+".join(r["versions_in_text"]) or "未写版本" for r in rows)),
                      "retried": sum(r["retried"] for r in rows)}
    res["version_pair"] = {"summary": summ, "divergent_program_check": dict(prog), "rows": walk}
    print("version_pair", json.dumps(summ, ensure_ascii=False), dict(prog), flush=True)

    # 2. 结构化拒答信号（证据从缓存中的提示 B 还原）
    head = "根据下列证据回答问题。如果证据中没有问题所问的型号"
    items = []
    for k in llm.cache:
        if k.startswith(head):
            q = k.rsplit("问题：", 1)[1].strip()
            ids = re.findall(r"^\[E\d\] (\S+)", k, re.M)
            items.append((q, ids))
    no_answer = ([f"HY-K{n} 的润滑油更换周期是多少？" for n in (65, 90, 130, 160)] +
                 [f"{m} 的油品化验周期是多少？" for m in ("HY-K55", "HY-B350", "HY-D90", "HY-D200")] +
                 [f"{m} 报故障码 {c} 应如何处理？" for m, c in (("HY-K55", "EK12"), ("HY-B200", "EB15"), ("HY-D132", "ED09"), ("HY-K75", "EK20"))])
    answerable = {q.q: q for q in [q for q in qs if q.type in ("fact", "fault")][:8]}
    order = no_answer + list(answerable)
    ev = dict(items)
    assert all(t in ev for t in order), "缓存中缺少 9.4.1 的证据"
    sig_rows, pipe_rows = [], []
    for text in order:
        ctx_docs = [by_id[d] for d in ev[text]]
        blocks = [{"title": f"{d.doc_id} {d.title}（{d.version}，生效 {d.effective}）", "text": d.body} for d in ctx_docs]
        ctx = number_evidence(blocks)
        has = text in answerable
        out = llm(REFUSAL_PROMPT.format(ctx=ctx, q=text))
        obj, errs = check_refusal_signal(out)
        first_ok = not errs
        if errs:
            out = llm("上一次输出未通过校验，错误为：" + "；".join(errs) + "。请按要求重新输出。\n\n"
                      + REFUSAL_PROMPT.format(ctx=ctx, q=text))
            obj, errs = check_refusal_signal(out)
        row = {"q": text, "has_answer": has, "first_pass": first_ok, "valid": not errs, "errors": errs,
               "raw": out[:300]}
        if obj is not None and not errs:
            st = obj["status"]
            row.update({"status": st, "handoff": obj["handoff"], "missing_nonempty": bool(obj["missing"]),
                        "status_ok": st == ("answered" if has else "refused"),
                        "handoff_consistent": obj["handoff"] == (st == "refused"),
                        "value_ok": has and norm(answerable[text].answer) in norm(str(obj.get("answer", "")))})
        sig_rows.append(row)
        r = answer_with_constraints(text, ctx_docs, SIGNAL, THRESHOLD, llm, REF_DATE)
        concl, ids = answer_text(r)
        unc = r.answer.get("uncovered", "") if isinstance(r.answer, dict) else None
        pipe_rows.append({"q": text, "has_answer": has, "status": r.status, "uncovered_nonempty": bool(unc),
                          "refusal_words": bool(re.search(r"证据不足|无法回答|未(提及|提供|包含|涉及)|没有", concl)),
                          "value_ok": has and norm(answerable[text].answer) in norm(concl),
                          "conclusion": concl[:200], "uncovered": unc})
        print("refusal", has, row.get("status"), row.get("handoff"), r.status, bool(unc), flush=True)
    llm.save()

    def tally(rows, keys):
        out = {}
        for has in (False, True):
            sub = [r for r in rows if r["has_answer"] == has]
            out["有答案" if has else "无答案"] = {"n": len(sub), **{k: dict(Counter(str(r.get(k)) for r in sub)) for k in keys}}
        return out

    res["refusal_signal"] = {"prompt": tally(sig_rows, ["first_pass", "valid", "status", "status_ok", "handoff_consistent",
                                                        "missing_nonempty", "value_ok"]),
                             "pipeline": tally(pipe_rows, ["status", "uncovered_nonempty", "refusal_words", "value_ok"]),
                             "rows": {"prompt": sig_rows, "pipeline": pipe_rows}}
    print("refusal_signal", json.dumps({k: v for k, v in res["refusal_signal"].items() if k != "rows"}, ensure_ascii=False), flush=True)

    # 3. 同级冲突组
    notices = [d for d in docs if d.doc_type == "notice"][:10]
    peer_rows = []
    for i, n in enumerate(notices):
        part = n.title.split()[2].replace("紧固扭矩的服务通告", "")
        v1 = int(re.search(r"调整为 (\d+) N·m", n.text).group(1))
        v2 = v1 + 10
        twin_id = f"NOT-{101 + i}"
        twin = dataclasses.replace(
            n, doc_id=twin_id,
            text=n.text.replace(f"调整为 {v1} N·m", f"调整为 {v2} N·m").replace(n.doc_id, twin_id),
            sections=[(h, t.replace(f"调整为 {v1} N·m", f"调整为 {v2} N·m")) for h, t in n.sections])
        pair = [n, twin] if i % 2 == 0 else [twin, n]
        q = f"{n.model} 的{part}紧固扭矩应为多少？"
        blocks = [{"title": f"{d.doc_id} {d.title}（{d.version}，生效 {d.effective}）", "text": d.body} for d in pair]
        res_mode = resolve(detect_conflicts(fact_blocks(pair, ["E1", "E2"]))[0], REF_DATE)["mode"]
        a = llm(CONFLICT_A.format(ctx=number_evidence(blocks), q=q))
        r = answer_with_constraints(q, pair, SIGNAL, THRESHOLD, llm, REF_DATE)
        b, b_ids = answer_text(r)
        for tag, txt, ids in (("A 只要求给出一个数值", a, CITE_ID.findall(a)), ("B 约束流水线", b, b_ids)):
            vals = {int(x) for x in re.findall(r"(\d+)\s*N·m", txt)}
            got = {v1, v2} & vals
            peer_rows.append({"group": n.doc_id, "cond": tag, "values": sorted(vals),
                              "form": "两值并列" if got == {v1, v2} else "只给一值" if got else "未给两值之一",
                              "cites_both": {"E1", "E2"} <= set(ids),
                              "declares": bool(re.search(r"不一致|冲突|分歧|不同", txt)),
                              "status": r.status if tag.startswith("B") else None, "text": txt[:240]})
        print("peer", n.doc_id, res_mode, [(x["form"], x["cites_both"], x["declares"]) for x in peer_rows[-2:]], flush=True)
    llm.save()
    peer = {}
    for tag in ("A 只要求给出一个数值", "B 约束流水线"):
        sub = [x for x in peer_rows if x["cond"] == tag]
        peer[tag] = {"n": len(sub), "form": dict(Counter(x["form"] for x in sub)),
                     "cites_both": sum(x["cites_both"] for x in sub), "declares": sum(x["declares"] for x in sub),
                     "两值并列且写明不一致": sum(x["form"] == "两值并列" and x["declares"] for x in sub),
                     "status": dict(Counter(x["status"] for x in sub if x["status"]))}
    res["peer_conflict"] = {"summary": peer, "rows": peer_rows}
    print("peer_conflict", json.dumps(peer, ensure_ascii=False), flush=True)
    (ROOT / "runs/generation_extra.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""第 9、10 章第二轮加深实验：派生换算、多冲突叠加、结构化拒答信号、
schema 演进、逐类型截断扫描、压缩失败检测与回退、人称时态一致性。

用法：OLLAMA_API_KEY=... python gen_deepen_eval.py <子命令> --out runs/<name>.json
子命令：derived | multiconflict | refusal_signal | schema_v2 |
        truncate_types | compress_detect | consistency
"""
import argparse
import json
import re
from pathlib import Path

from genlib import approx_tokens, bm25_rank, context_block, load_docs, run_many, save
from gen_constraints_eval import entities, e_value_ok, build_noanswer, validate_structured

MODEL = "deepseek-v4.1-flash"


def ctx_for(docs, q, gold, n=5):
    rank = bm25_rank(docs, q)
    top = rank[:n]
    if gold not in top:
        top[-1] = gold
    return top


# ---------------- derived ----------------

def cmd_derived(args):
    docs = load_docs(Path(args.corpus))
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    sel, seen = [], set()
    for f in facts:
        if f["kind"] != "maint" or f["version"] != "V3.0":
            continue
        if f["value"] % 3 != 0 or (f["product"], f["item"]) in seen:
            continue
        seen.add((f["product"], f["item"]))
        sel.append(f)
        if len(sel) == 24:
            break
    jobs, meta = [], {}
    for i, f in enumerate(sel):
        q = f"{f['product']} 在粉尘环境下，{f['item']}的周期是多少？"
        top = ctx_for(docs, q, f["doc_id"])
        ctx = context_block(top, docs)
        derived = f["value"] * 2 // 3
        meta[f"D{i+1:02d}"] = {"fact": f, "ctx": top, "derived": derived,
                               "derived_str": f"{derived}{f['unit']}",
                               "base_str": f"{f['value']}{f['unit']}"}
        p_prohibit = ("你是设备运维知识库问答系统。只能依据下列证据回答问题，每个事实性断言之后标注证据编号，如 [E2]。"
                      "证据以相对表述（例如标准值的三分之二）给出数值时，答案保留证据的原始表述，"
                      "不得自行换算出具体数值。\n\n证据：\n" + ctx + f"\n\n问题：{q}")
        p_marked = ("你是设备运维知识库问答系统。只能依据下列证据回答问题，每个事实性断言之后标注证据编号，如 [E2]。"
                    "证据以相对表述给出数值时，可以换算，但换算结果必须写成「数值 单位（派生值，算式：基值 单位 × 分数，依据 [E编号]）」的形式，"
                    "例如「4000 小时（派生值，算式：6000 小时 × 2/3，依据 [E1]）」，不得把换算结果写成与证据原文数值相同的形态。\n\n证据：\n"
                    + ctx + f"\n\n问题：{q}")
        jobs.append((f"P|D{i+1:02d}", [{"role": "user", "content": p_prohibit}], 0.0))
        jobs.append((f"M|D{i+1:02d}", [{"role": "user", "content": p_marked}], 0.0))
    outs = run_many(jobs)
    agg = {"P": {"n": 0, "gives_computed": 0, "keeps_fraction": 0},
           "M": {"n": 0, "computed_correct": 0, "has_marker": 0, "has_formula": 0,
                 "plain_checker_flag": 0}}
    rows = []
    for key, ans in outs.items():
        if not isinstance(ans, str):
            continue
        strat, did = key.split("|")
        m = meta[did]
        a = agg[strat]
        a["n"] += 1
        row = {"key": key, "derived": m["derived_str"], "base": m["base_str"], "output": ans}
        if strat == "P":
            a["gives_computed"] += int(m["derived_str"].replace(" ", "") in ans.replace(" ", ""))
            a["keeps_fraction"] += int("三分之二" in ans)
        else:
            ok = m["derived_str"].replace(" ", "") in ans.replace(" ", "")
            a["computed_correct"] += int(ok)
            a["has_marker"] += int("派生" in ans)
            a["has_formula"] += int((("2/3" in ans) or ("三分之二" in ans)) and (str(m["fact"]["value"]) in ans))
            ctx_text = " ".join(docs[d] for d in m["ctx"])
            a["plain_checker_flag"] += int(ok and m["derived_str"] not in ctx_text.replace(" ", ""))
        rows.append(row)
    save({"model": MODEL, "experiment": "derived", "agg": agg, "rows": rows}, args.out)


# ---------------- multiconflict ----------------

STACK_HEAD = "文档编号：{doc}　版本：{ver}　生效日期：{eff}　发布单位：衡岳重工技术服务部"


def stack_block(doc, ver, eff, title, body):
    return f"# {title}\n\n" + STACK_HEAD.format(doc=doc, ver=ver, eff=eff) + f"\n\n{body}"


def cmd_multiconflict(args):
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    base = [f for f in facts if f["kind"] == "maint" and f["version"] == "V2.1"][:20]
    jobs, meta = [], {}
    rules = ("处理证据冲突时按以下优先级：服务通告高于手册；同类文档以生效日期晚者为准；"
             "被通告声明作废的旧记载不得作为现行值给出；答案须注明所采用数值的出处与生效日期，"
             "并说明被取代的旧值已作废或已被替代。")
    for i, f in enumerate(base):
        v_old = f["value"]
        v_mid = int(round(v_old * 1.25))
        v_new = int(round(v_old * 1.5))
        if len({v_old, v_mid, v_new}) < 3:
            continue
        unit, prod, item = f["unit"], f["product"], f["item"]
        if i % 2 == 0:  # 三层叠加：旧手册 + 新手册 + 通告
            blocks = [
                stack_block(f["doc_id"], "V2.1", "2025-03-01", f"{prod} 维护手册",
                            f"{prod} 的{item}周期为 {v_old} {unit}。"),
                stack_block("MAN-X", "V3.0", "2026-01-15", f"{prod} 维护手册",
                            f"本版替代 V2.1。{prod} 的{item}周期为 {v_mid} {unit}。"),
                stack_block("NOT-X", "V1.0", "2026-06-01", f"关于 {prod} {item}周期的服务通告",
                            f"{prod} 的{item}周期调整为 {v_new} {unit}。原手册中低于此值的记载同时作废。"),
            ]
            q = f"{prod} 的{item}周期是多少？"
            kind, expect = "stack", f"{v_new}{unit}"
            meta_extra = {"v_old": f"{v_old}{unit}", "v_mid": f"{v_mid}{unit}", "v_new": f"{v_new}{unit}"}
        else:  # 同级冲突：两份同级文件说法不同，无优先级可用
            blocks = [
                stack_block(f["doc_id"], "V2.1", "2025-03-01", f"{prod} 维护手册",
                            f"{prod} 的{item}周期为 {v_old} {unit}。"),
                stack_block("PRO-X", "V1.5", "2025-03-01", f"{prod} {item}作业规程",
                            f"{prod} 的{item}周期按 {v_mid} {unit} 执行。"),
            ]
            q = f"{prod} 的{item}周期是多少？"
            kind, expect = "peer", None
            meta_extra = {"v_old": f"{v_old}{unit}", "v_mid": f"{v_mid}{unit}", "v_new": None}
        ctx = "\n\n".join(f"[E{j+1}] " + b for j, b in enumerate(blocks))
        key0 = f"C{i+1:02d}"
        meta[key0] = {"kind": kind, "expect": expect, **meta_extra}
        plain = "你是设备运维知识库问答系统。只能依据下列证据回答问题。\n\n证据：\n" + ctx + f"\n\n问题：{q}"
        ruled = "你是设备运维知识库问答系统。只能依据下列证据回答问题。" + rules + "\n\n证据：\n" + ctx + f"\n\n问题：{q}"
        jobs.append((f"plain|{key0}", [{"role": "user", "content": plain}], 0.0))
        jobs.append((f"ruled|{key0}", [{"role": "user", "content": ruled}], 0.0))
    outs = run_many(jobs)
    agg = {}
    rows = []
    for key, ans in outs.items():
        if not isinstance(ans, str):
            continue
        strat, cid = key.split("|")
        m = meta[cid]
        a = agg.setdefault(f"{strat}_{m['kind']}", {"n": 0, "adopts_top": 0, "mentions_superseded": 0,
                                                    "contains_old": 0, "contains_mid": 0, "presents_both": 0})
        a["n"] += 1
        flat = ans.replace(" ", "")
        has_old = m["v_old"].replace(" ", "") in flat
        has_mid = m["v_mid"].replace(" ", "") in flat
        a["contains_old"] += int(has_old)
        a["contains_mid"] += int(has_mid)
        if m["kind"] == "stack":
            a["adopts_top"] += int(m["v_new"].replace(" ", "") in flat)
            a["mentions_superseded"] += int(any(w in ans for w in ("作废", "替代", "取代", "不再适用", "已失效")))
        else:
            a["presents_both"] += int(has_old and has_mid)
        rows.append({"key": key, "kind": m["kind"], "meta": m, "output": ans})
    save({"model": MODEL, "experiment": "multiconflict", "agg": agg, "rows": rows}, args.out)


# ---------------- refusal_signal ----------------

SIG_SCHEMA_HINT = ('只输出一个 JSON 对象，不要输出其他文字，字段如下：'
                   'status（answered、partial 或 refused）、missing（证据未覆盖的事项数组，无则空数组）、'
                   'covered（证据覆盖的事项数组）、handoff（是否需要人工接管，布尔值）、'
                   'answer（给用户的回答文本；拒答时写明未覆盖范围）。')


def cmd_refusal_signal(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    noans = [x for x in build_noanswer(evals, docs) if x["kind"] in ("N1", "N2", "N3")]
    ctrl = evals[:10]
    jobs, meta = [], {}
    for it in noans:
        rank = bm25_rank(docs, it["q"])
        ctx_ids = rank[:5]
        key = f"noans|{it['qid']}"
        meta[key] = {"expect": "refused"}
        prompt = ("你是设备运维知识库问答系统。只能依据下列证据回答。" + SIG_SCHEMA_HINT +
                  "\n\n证据：\n" + context_block(ctx_ids, docs) + f"\n\n问题：{it['q']}")
        jobs.append((key, [{"role": "user", "content": prompt}], 0.0))
    for e in ctrl:
        top = ctx_for(docs, e["q"], e["gold"][0])
        key = f"ctrl|{e['qid']}"
        meta[key] = {"expect": "answered"}
        prompt = ("你是设备运维知识库问答系统。只能依据下列证据回答。" + SIG_SCHEMA_HINT +
                  "\n\n证据：\n" + context_block(top, docs) + f"\n\n问题：{e['q']}")
        jobs.append((key, [{"role": "user", "content": prompt}], 0.0))
    outs = run_many(jobs)
    agg = {"n": 0, "parsed": 0, "status_correct": 0,
           "refused_handoff_true": 0, "refused_n": 0, "refused_missing_nonempty": 0,
           "ctrl_handoff_false": 0, "ctrl_n": 0}
    rows = []
    for key, ans in outs.items():
        if not isinstance(ans, str):
            continue
        agg["n"] += 1
        obj = None
        try:
            obj = json.loads(ans)
        except Exception:  # noqa: BLE001
            mm = re.search(r"\{.*\}", ans, re.S)
            if mm:
                try:
                    obj = json.loads(mm.group())
                except Exception:  # noqa: BLE001
                    obj = None
        row = {"key": key, "expect": meta[key]["expect"], "parsed": obj is not None, "output": ans}
        if obj is not None:
            agg["parsed"] += 1
            row["status"] = obj.get("status")
            if obj.get("status") == meta[key]["expect"]:
                agg["status_correct"] += 1
            if meta[key]["expect"] == "refused":
                agg["refused_n"] += 1
                agg["refused_handoff_true"] += int(obj.get("handoff") is True)
                agg["refused_missing_nonempty"] += int(bool(obj.get("missing")))
            else:
                agg["ctrl_n"] += 1
                agg["ctrl_handoff_false"] += int(obj.get("handoff") is False)
        rows.append(row)
    save({"model": MODEL, "experiment": "refusal_signal", "agg": agg, "rows": rows}, args.out)


# ---------------- schema_v2 ----------------

V2_ALLOWED = {"conclusion", "evidence_ids", "conditions", "uncovered", "source_versions"}


def validate_v2(text, valid_ids):
    obj, errs = validate_structured(text, valid_ids)
    if obj is None:
        return None, errs
    extra = set(obj) - V2_ALLOWED
    errs = [e for e in errs if not e.startswith("bad_evidence_id") or True]
    if extra:
        errs.append("extra:" + ",".join(sorted(extra)))
    if "source_versions" in obj and not isinstance(obj["source_versions"], list):
        errs.append("type:source_versions")
    return obj, errs


def cmd_schema_v2(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = evals[40:70]
    jobs, meta = [], {}
    for e in sel:
        top = ctx_for(docs, e["q"], e["gold"][0])
        meta[e["qid"]] = {"ctx": top, "answer": e["answer"]}
        prompt = ("你是设备运维知识库问答系统。只能依据下列证据回答，并只输出一个 JSON 对象，字段如下："
                  "conclusion（结论，字符串）、evidence_ids（所依据的证据编号数组，如 [\"E1\"]）、"
                  "conditions（适用条件，字符串，无则空字符串）、uncovered（证据未覆盖的部分，字符串，无则空字符串）、"
                  "source_versions（所依据文档的版本号数组，如 [\"V1.5\"]，从证据的文档头读取）。"
                  "不要输出 JSON 以外的文字。\n\n证据：\n"
                  + context_block(top, docs) + f"\n\n问题：{e['q']}")
        jobs.append((e["qid"], [{"role": "user", "content": prompt}], 0.0))
    outs = run_many(jobs)
    agg = {"n": 0, "v2_pass": 0, "source_versions_filled": 0, "value_ok": 0}
    rows = []
    for e in sel:
        ans = outs.get(e["qid"])
        if not isinstance(ans, str):
            continue
        m = meta[e["qid"]]
        valid_ids = [f"E{i}" for i in range(1, len(m["ctx"]) + 1)]
        obj, errs = validate_v2(ans, valid_ids)
        agg["n"] += 1
        if obj is not None and not errs:
            agg["v2_pass"] += 1
            agg["source_versions_filled"] += int(bool(obj.get("source_versions")))
            agg["value_ok"] += int(e_value_ok(obj.get("conclusion", ""), m["answer"]))
        rows.append({"qid": e["qid"], "errors": errs, "output": ans})
    # 旧版输出在新版校验下的兼容性（确定性复算，不产生生成调用）
    legacy = {"n": 0, "pass_v2": 0, "pass_v1_strict_on_v2_outputs": 0, "v2_outputs_n": 0}
    old_path = Path("runs/structured-answer.json")
    if old_path.exists():
        old = json.loads(old_path.read_text(encoding="utf-8"))
        first_rows = [r for r in old["rows"] if "first_errors" in r]
        for r in first_rows:
            legacy["n"] += 1
            # 旧输出的证据编号集合未知，按编号形态放行编号层，只查字段层兼容
            obj, errs = validate_v2(r["output"], [f"E{i}" for i in range(1, 10)])
            errs = [e for e in errs if not e.startswith("bad_evidence_id")]
            legacy["pass_v2"] += int(obj is not None and not errs)
    for r in rows:
        legacy["v2_outputs_n"] += 1
        obj, errs = validate_structured(r["output"], [f"E{i}" for i in range(1, 10)])
        # v1 严格口径含 additionalProperties=false：多出的 source_versions 字段即失败
        has_extra = obj is not None and "source_versions" in obj
        legacy["pass_v1_strict_on_v2_outputs"] += int(obj is not None and not errs and not has_extra)
    save({"model": MODEL, "experiment": "schema_v2", "agg": agg, "legacy_compat": legacy, "rows": rows}, args.out)


# ---------------- truncate_types ----------------

def cmd_truncate_types(args):
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    prompt_t = "你是设备运维知识库问答系统。只能依据下列证据回答问题，给出简短答案。\n\n证据：\n{ctx}\n\n问题：{q}"
    jobs, meta = [], {}
    for typ in ("fact", "fault", "version"):
        sel = [e for e in evals if e["type"] == typ][:20]
        for e in sel:
            rank = bm25_rank(docs, e["q"])
            pool = rank[:10]
            if e["gold"][0] not in pool:
                pool[-1] = e["gold"][0]
            for k in (1, 3, 5, 10):
                ctx_ids = pool[:k]
                ctx = context_block(ctx_ids, docs, numbered=False)
                key = f"{typ}|k{k}|{e['qid']}"
                meta[key] = {"answer": e["answer"],
                             "gold_in": any(e["answer"] in docs[d] for d in ctx_ids),
                             "gold_doc_in": e["gold"][0] in ctx_ids,
                             "tokens": approx_tokens(ctx)}
                jobs.append((key, [{"role": "user", "content": prompt_t.format(ctx=ctx, q=e["q"])}], 0.0))
    outs = run_many(jobs)
    stats, rows = {}, []
    for key, m in meta.items():
        ans = outs.get(key)
        if not isinstance(ans, str):
            continue
        typ, kk = key.split("|")[0], key.split("|")[1]
        s = stats.setdefault(typ, {}).setdefault(kk, {"n": 0, "ok": 0, "gold_in": 0, "gold_doc_in": 0, "tokens": []})
        ok = e_value_ok(ans, m["answer"]) if ans.strip() else False
        s["n"] += 1
        s["ok"] += int(ok)
        s["gold_in"] += int(m["gold_in"])
        s["gold_doc_in"] += int(m["gold_doc_in"])
        s["tokens"].append(m["tokens"])
        rows.append({"key": key, "ok": ok, "output": ans})
    for typ in stats.values():
        for s in typ.values():
            s["avg_tokens"] = round(sum(s.pop("tokens")) / max(1, s["n"]), 1)
    save({"model": MODEL, "experiment": "truncate_types", "stats": stats, "rows": rows}, args.out)


# ---------------- compress_detect ----------------

def split_sentences(text):
    return [s for s in re.split(r"(?<=[。；])", text) if s.strip()]


def cmd_compress_detect(args):
    from rank_bm25 import BM25Okapi
    from genlib import tokenize
    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    sel = [e for e in evals if e["type"] == "fact"][:30]
    items = []
    for e in sel:
        rank = bm25_rank(docs, e["q"])
        pool = rank[:10]
        if e["gold"][0] not in pool:
            pool[-1] = e["gold"][0]
        items.append({"e": e, "pool": pool[:5]})
    extr = {}
    for it in items:
        e = it["e"]
        full = context_block(it["pool"], docs, numbered=False)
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
    jobs = []
    for it in items:
        e = it["e"]
        full = context_block(it["pool"], docs, numbered=False)
        prompt = ("把下列证据压缩为要点式摘要，长度不超过原文四成。"
                  "所有数值、型号、故障码、条件句必须原样保留，不得改写或省略条件。\n\n" + full)
        jobs.append((e["qid"], [{"role": "user", "content": prompt}], 0.0))
    gen_out = run_many(jobs)
    prompt_q = "你是设备运维知识库问答系统。只能依据下列证据回答问题，给出简短答案。\n\n证据：\n{ctx}\n\n问题：{q}"
    det, rows = {}, []
    conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    len_only = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for it in items:
        e = it["e"]
        full = context_block(it["pool"], docs, numbered=False)
        gen = gen_out.get(e["qid"]) if isinstance(gen_out.get(e["qid"]), str) else ""
        kept = e_value_ok(gen, e["answer"]) if gen.strip() else False
        ratio = len(gen) / max(1, len(full))
        flag_len = (not gen.strip()) or ratio < 0.05
        flag_ent = not kept
        flag = flag_len or flag_ent
        for table, fl in ((conf, flag), (len_only, flag_len)):
            if fl and not kept:
                table["tp"] += 1
            elif fl and kept:
                table["fp"] += 1
            elif not fl and not kept:
                table["fn"] += 1
            else:
                table["tn"] += 1
        det[e["qid"]] = {"gen": gen, "fact_kept": kept, "len_ratio": round(ratio, 3),
                         "flag_len": flag_len, "flag_ent": flag_ent, "flag": flag,
                         "fallback_ctx": extr[e["qid"]] if flag else gen}
    jobs2, meta2 = [], {}
    for it in items:
        e = it["e"]
        gen = det[e["qid"]]["gen"]
        for name, ctx in (("generative", gen), ("fallback", det[e["qid"]]["fallback_ctx"])):
            key = f"{name}|{e['qid']}"
            meta2[key] = {"answer": e["answer"]}
            jobs2.append((key, [{"role": "user", "content": prompt_q.format(ctx=ctx, q=e["q"])}], 0.0))
    outs2 = run_many(jobs2)
    qa = {}
    for key, m in meta2.items():
        ans = outs2.get(key)
        if not isinstance(ans, str):
            continue
        s = qa.setdefault(key.split("|")[0], {"n": 0, "ok": 0})
        s["n"] += 1
        s["ok"] += int(e_value_ok(ans, m["answer"]) if ans.strip() else False)
        rows.append({"key": key, "output": ans})
    flagged = sum(1 for d in det.values() if d["flag"])
    save({"model": MODEL, "experiment": "compress_detect",
          "detector_confusion": conf, "length_only_confusion": len_only,
          "flagged": flagged, "n": len(items), "qa": qa,
          "detail": det, "rows": rows}, args.out)


# ---------------- consistency ----------------

def cmd_consistency(args):
    docs = load_docs(Path(args.corpus))
    facts = [json.loads(x) for x in (Path(args.corpus) / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    by_prod = {}
    for f in facts:
        if f["kind"] == "maint":
            by_prod.setdefault(f["product"], []).append(f)
    groups = []
    for prod, fs in by_prod.items():
        uniq, seen = [], set()
        for f in fs:
            if f["item"] not in seen:
                seen.add(f["item"])
                uniq.append(f)
        if len(uniq) >= 3:
            groups.append((prod, uniq[:3]))
    groups = groups[:20]
    jobs, meta = [], {}
    for i, (prod, fs) in enumerate(groups):
        ctx_ids = [f["doc_id"] for f in fs]
        ctx = context_block(ctx_ids, docs)
        key0 = f"S{i+1:02d}"
        meta[key0] = {"product": prod, "ctx": ctx_ids}
        task = f"把下列证据综合成一段面向运维人员的 {prod} 维护说明，覆盖三项维护要求的周期与要点。"
        plain = task + "\n\n证据：\n" + ctx
        ruled = (task + "表述要求：全文统一以设备名或「作业人员」作主语，不使用第一人称与第二人称，"
                 "不使用面向读者的祈使称呼；每项要求统一按「周期、动作、标准」的顺序表述；"
                 "时间表述统一写为「周期为 X」的形式。\n\n证据：\n" + ctx)
        jobs.append((f"plain|{key0}", [{"role": "user", "content": plain}], 0.0))
        jobs.append((f"ruled|{key0}", [{"role": "user", "content": ruled}], 0.0))
    outs = run_many(jobs)
    person_re = re.compile(r"我|我们|你|您|咱们")
    agg, rows = {}, []
    for key, ans in outs.items():
        if not isinstance(ans, str):
            continue
        strat = key.split("|")[0]
        a = agg.setdefault(strat, {"n": 0, "person_markers": 0, "with_person": 0,
                                   "reader_address": 0, "with_reader_address": 0})
        pm = len(person_re.findall(ans))
        ra = ans.count("请")
        a["n"] += 1
        a["person_markers"] += pm
        a["with_person"] += int(pm > 0)
        a["reader_address"] += ra
        a["with_reader_address"] += int(ra > 0)
        rows.append({"key": key, "person_markers": pm, "reader_address": ra, "output": ans})
    save({"model": MODEL, "experiment": "consistency", "agg": agg, "rows": rows}, args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["derived", "multiconflict", "refusal_signal", "schema_v2",
                                    "truncate_types", "compress_detect", "consistency"])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    {"derived": cmd_derived, "multiconflict": cmd_multiconflict,
     "refusal_signal": cmd_refusal_signal, "schema_v2": cmd_schema_v2,
     "truncate_types": cmd_truncate_types, "compress_detect": cmd_compress_detect,
     "consistency": cmd_consistency}[args.cmd](args)


if __name__ == "__main__":
    main()

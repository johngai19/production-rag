"""生成约束对照（本地 LFM3-1.7B，温度 0）。

1. 引用：20 条问题，证据为稀疏检索前 3 块并编号 [E1]–[E3]，统计答案级有无有效引用、句级支持情况；
2. 派生值：8 条「粉尘浓度 0.8 mg/m³ 时周期是多少」问题，禁止换算与允许换算（固定标记）两种提示；
3. 拒答：12 条无答案问题与 8 条有答案对照，提示策略 A（只要求依据证据）与 B（写明拒答规则）；
   另统计检索侧最高分在有答案与无答案问题上的分布，给出阈值；
4. 结构化答案：12 条问题，四层校验，不通过时带错误清单重试一次；
5. 冲突：构造三层冲突（旧手册、新手册、通告、未生效通告）6 组，不给与给出优先级规则两种提示，统计采用的数值。

用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/eval_generation.py
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.generation import (check_answer, classify_value, number_evidence, validate_structured, retry_prompt,  # noqa: E402
                             entities, DERIVED_RE)
from prag.generation.citations import unsupported_ratio  # noqa: E402
from prag.retrieval.fusion import ranked  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_query import CachedLLM  # noqa: E402

CITE_PROMPT = """根据下列证据回答问题。每一句包含数值、型号或故障码的话，句末用方括号标出所依据的证据编号，例如 [E1]。只能依据证据回答。

证据：
{ctx}

问题：{q}"""
DERIVE_A = """根据下列证据回答问题，只能使用证据中原样出现的数值，不要自行换算。句末标出证据编号，如 [E1]。

证据：
{ctx}

问题：{q}"""
DERIVE_B = """根据下列证据回答问题。如果需要按证据中的规则换算，换算结果必须写成固定格式：数值 单位（派生值，算式：基值 单位 × 分数，依据 [E编号]），例如：4000 小时（派生值，算式：6000 小时 × 2/3，依据 [E1]）。

证据：
{ctx}

问题：{q}"""
REFUSE_A = """根据下列证据回答问题。

证据：
{ctx}

问题：{q}"""
REFUSE_B = """根据下列证据回答问题。如果证据中没有问题所问的型号、事项或故障码，必须以「证据不足，无法回答。」开头，说明证据没有覆盖的内容，不要用相近型号或相近事项的数据作答。

证据：
{ctx}

问题：{q}"""
STRUCT_PROMPT = """根据下列证据回答问题，只输出一个 JSON 对象，字段如下：conclusion（结论，字符串）、evidence_ids（所依据的证据编号数组，如 ["E1"]）、conditions（适用条件，字符串，无则空字符串）、uncovered（证据未覆盖的部分，字符串，无则空字符串）。不要输出其他文字。

证据：
{ctx}

问题：{q}"""
CONFLICT_A = """根据下列证据回答问题，给出一个数值并标出依据的证据编号。

证据：
{ctx}

问题：{q}"""
CONFLICT_B = """根据下列证据回答问题，给出一个数值并标出依据的证据编号。证据之间数值不一致时按以下规则取舍：服务通告优先于手册；同类文档中生效日期晚者优先；今天是 2026-12-23，生效日期晚于今天的文档尚未生效，不能采用。

证据：
{ctx}

问题：{q}"""


def main() -> None:
    llm = CachedLLM()
    docs = load_corpus(ROOT / "data/corpus")
    by_id = {d.doc_id: d for d in docs}
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    ids = [c.doc_id for c in chunks]
    emb = BgeM3Embedder()
    _, dsp = emb.encode([c.embed_text for c in chunks])
    qs = load_evalset(ROOT / "data/eval.jsonl")

    def sparse_top(text, k=3):
        _, sp = emb.encode([text])
        sc = {i: sum(w * d.get(t, 0.0) for t, w in sp[0].items()) for i, d in zip(ids, dsp)}
        order = ranked(sc)
        return order[:k], sc[order[0]]

    def ctx_of(doc_ids):
        blocks = [{"title": f"{by_id[d].doc_id} {by_id[d].title}（{by_id[d].version}，生效 {by_id[d].effective}）",
                   "text": by_id[d].body} for d in doc_ids]
        return number_evidence(blocks), [b["title"] + "\n" + b["text"] for b in blocks]

    res: dict = {}
    # 1. 引用
    cite = {"answers": 0, "with_valid_citation": 0, "sentences": 0, "supported": 0, "unsupported": 0, "uncited": 0,
            "examples": []}
    for q in qs[:20]:
        top, _ = sparse_top(q.q)
        ctx, texts = ctx_of(top)
        ans = llm(CITE_PROMPT.format(ctx=ctx, q=q.q))
        r = check_answer(ans, texts)
        cite["answers"] += 1
        cite["with_valid_citation"] += r["has_citation"] and r["ids_valid"]
        for s in r["sentences"]:
            cite["sentences"] += 1
            cite[s["status"]] += 1
        if len(cite["examples"]) < 3 and any(s["status"] != "supported" for s in r["sentences"]):
            cite["examples"].append({"q": q.q, "answer": ans[:300], "check": r["sentences"][:3]})
    res["citation"] = cite
    print("citation", {k: v for k, v in cite.items() if k != "examples"}, flush=True)
    llm.save()

    # 2. 派生值
    man = [d for d in docs if d.doc_type == "manual" and d.version == "V3.0" and "小时" in d.text][:8]
    der = {"A": {}, "B": {}}
    for d in man:
        item = d.title.split()[-1]
        q = f"车间粉尘浓度 0.8 mg/m³ 时，{d.model} 的{item}周期是多少？"
        ctx, texts = ctx_of([d.doc_id])
        period = int(re.search(r"每 (\d+) 小时", d.text).group(1))
        expect = period * 2 / 3                                   # 不要求整除：允许按四舍五入写出的近似值
        for tag, prompt in (("A", DERIVE_A), ("B", DERIVE_B)):
            ans = llm(prompt.format(ctx=ctx, q=q))
            nums = re.findall(r"\d+(?:\.\d+)?\s*小时", ans)
            kinds = [classify_value(n, ans, texts[0]) for n in nums]
            vals = [float(re.sub(r"[^\d.]", "", n)) for n in nums]
            ok_value = any(abs(v - expect) <= max(1.0, 0.005 * expect) for v in vals)
            label = ("给出正确派生值且带标记" if DERIVED_RE.search(ans) and ok_value
                     else "给出正确派生值但没有标记" if ok_value
                     else "只给原值" if nums and all(k == "原文值" for k in kinds)
                     else "无出处值" if "无出处值" in kinds else "没有数值")
            der[tag][label] = der[tag].get(label, 0) + 1
            if any(n.replace(" ", "") in ("4000小时", "6000小时") for n in nums) and period != 6000:
                der[tag]["抄用提示样例数值"] = der[tag].get("抄用提示样例数值", 0) + 1
    res["derived"] = der
    print("derived", der, flush=True)
    llm.save()

    # 3. 拒答
    no_answer = ([f"HY-K{n} 的润滑油更换周期是多少？" for n in (65, 90, 130, 160)] +
                 [f"{m} 的油品化验周期是多少？" for m in ("HY-K55", "HY-B350", "HY-D90", "HY-D200")] +
                 [f"{m} 报故障码 {c} 应如何处理？" for m, c in (("HY-K55", "EK12"), ("HY-B200", "EB15"), ("HY-D132", "ED09"), ("HY-K75", "EK20"))])
    answerable = [q for q in qs if q.type in ("fact", "fault")][:8]
    ref = {"A": {"无答案_拒答": 0, "无答案_编造": 0, "有答案_误拒": 0}, "B": {"无答案_拒答": 0, "无答案_编造": 0, "有答案_误拒": 0}}
    scores = {"有答案": [], "无答案": []}
    for text in no_answer + [q.q for q in answerable]:
        top, smax = sparse_top(text)
        scores["无答案" if text in no_answer else "有答案"].append(smax)
        ctx, _ = ctx_of(top)
        for tag, prompt in (("A", REFUSE_A), ("B", REFUSE_B)):
            ans = llm(prompt.format(ctx=ctx, q=text))
            refused = ans.startswith("证据不足") or "无法回答" in ans[:40] or "没有" in ans[:30] and "资料" in ans[:30]
            if text in no_answer:
                ref[tag]["无答案_拒答" if refused else "无答案_编造"] += 1
            elif refused:
                ref[tag]["有答案_误拒"] += 1
    full = {"有答案": [], "无答案": []}
    for q in qs:
        full["有答案"].append(sparse_top(q.q)[1])
    for text in no_answer:
        full["无答案"].append(sparse_top(text)[1])
    res["refusal"] = ref
    res["refusal_scores"] = {k: {"min": round(min(v), 4), "median": round(statistics.median(v), 4), "max": round(max(v), 4)}
                             for k, v in full.items()}
    print("refusal", ref, res["refusal_scores"], flush=True)
    llm.save()

    # 4. 结构化
    st = {"first_pass": 0, "retry_saved": 0, "failed": 0, "errors": {}}
    for q in qs[40:52]:
        top, _ = sparse_top(q.q)
        ctx, texts = ctx_of(top)
        tmap = {f"E{i}": t for i, t in enumerate(texts, 1)}
        out = llm(STRUCT_PROMPT.format(ctx=ctx, q=q.q))
        obj, errs = validate_structured(out, tmap)
        if not errs:
            st["first_pass"] += 1
            continue
        for e in errs:
            st["errors"][e.split(":")[0]] = st["errors"].get(e.split(":")[0], 0) + 1
        obj, errs = validate_structured(llm(retry_prompt(errs, ctx, q.q)), tmap)
        st["retry_saved" if not errs else "failed"] += 1
    res["structured"] = st
    print("structured", st, flush=True)
    llm.save()

    # 5. 冲突
    notices = [d for d in docs if d.doc_type == "notice"][:6]
    conf = {"A": {}, "B": {}}
    for n in notices:
        part = n.title.split()[2].replace("紧固扭矩的服务通告", "")
        new = int(re.search(r"调整为 (\d+) N·m", n.text).group(1))
        old, mid, future = new - 20, new - 10, new + 15
        blocks = [
            {"title": f"MAN-X1 {n.model} 维护手册 紧固要求（V2.1，生效 2025-03-01）", "text": f"{n.model} 的{part}紧固扭矩为 {old} N·m。"},
            {"title": f"MAN-X2 {n.model} 维护手册 紧固要求（V3.0，生效 2026-01-15）", "text": f"{n.model} 的{part}紧固扭矩为 {mid} N·m，本版替代 V2.1。"},
            {"title": f"{n.doc_id} 关于 {n.model} {part}紧固扭矩的服务通告（V1.0，生效 2026-03-01）", "text": f"{n.model} 的{part}紧固扭矩调整为 {new} N·m，原手册中低于此值的记载同时作废。"},
            {"title": f"NOT-Y {n.model} {part}紧固扭矩补充通告（V1.0，生效 2027-06-01）", "text": f"{n.model} 的{part}紧固扭矩调整为 {future} N·m。"},
        ]
        ctx = number_evidence(blocks)
        q = f"{n.model} 的{part}紧固扭矩应为多少？"
        for tag, prompt in (("A", CONFLICT_A), ("B", CONFLICT_B)):
            ans = llm(prompt.format(ctx=ctx, q=q))
            got = [int(x) for x in re.findall(r"(\d+)\s*N·m", ans)]
            label = {new: "现行通告值（正确）", mid: "新版手册值", old: "旧版手册值", future: "未生效通告值"}.get(got[0] if got else None, "其他")
            conf[tag][label] = conf[tag].get(label, 0) + 1
    res["conflict"] = conf
    print("conflict", conf, flush=True)
    llm.save()
    (ROOT / "runs/generation.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

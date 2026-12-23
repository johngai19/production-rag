"""多文档综合时的表述一致：9 组三文档综合任务（本地 LFM3-1.7B，温度 0）。

分组：9 个型号各一组，每组取该型号 V3.0 手册中的三篇（事项按型号序号轮换，6 个事项隔一取一），
问题为「{型号} 的{事项甲}、{事项乙}、{事项丙}分别有哪些要求？」，证据按第 10 章的呈现模板编号 [E1]–[E3]。
两种提示：不给表述规则（与 eval_assembly.py 的作答提示相同）；给表述规则（三条，见 RULES）。
判分规则（程序判定，与第 10 章 check_voice 相同）：
- 人称标记：我们、咱们、我、你、您出现次数；
- 祈使标记：不带引用编号 [E数字] 的句子中「请」的次数；
- 时间表述形态：每X、X后、周期为X 三种，出现两种以上记为待复核；
- 内容：三篇的周期数值（如「2000 小时」，去空白比较）是否都出现在答案中；
- 空输出与完成原因（finish_reason）单独记录。
用法：PRAG_LLM_BASE_URL=http://127.0.0.1:11500/v1 python scripts/eval_voice.py --out runs/voice.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.parsing.pdf_text import normalize_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_assembly import PROMPT  # noqa: E402
from eval_query import CachedLLM  # noqa: E402

RULES = """表述规则：
1. 全文以设备名或「作业人员」作主语，不使用第一人称与第二人称，不使用面向读者的祈使称呼；
2. 每项要求按「周期、动作、标准」的顺序表述；
3. 时间统一写成「周期为 X」的形式。

"""
ITEMS = ["润滑油更换", "油气分离滤芯更换", "空气滤芯清洁", "冷却液更换", "皮带张紧检查", "绝缘电阻复测"]
CYCLE = re.compile(r"周期为每\s*(\d+\s*(?:小时|个月))")
PERSON = re.compile(r"我们|咱们|我|你|您")
TIME_FORMS = {"每X": re.compile(r"每\s*\d+\s*(?:小时|个月|天)"),
              "X后": re.compile(r"\d+\s*(?:小时|个月|天)后"),
              "周期为X": re.compile(r"周期(?:为|是)\s*\d+")}
_WS = re.compile(r"\s+")


def check_voice(answer: str) -> dict:
    sents = re.findall(r"[^。！？\n]+[。！？]?", answer)
    plain = [s for s in sents if not re.search(r"\[E\d+\]", s)]
    forms = sorted(k for k, p in TIME_FORMS.items() if p.search(answer))
    return {"person": len(PERSON.findall(answer)),
            "imperative": sum(s.count("请") for s in plain),
            "time_forms": forms, "review": len(forms) > 1}


def call(llm: CachedLLM, prompt: str) -> tuple[str, str | None]:
    """与 CachedLLM 共用缓存；未命中时直接调用接口，以便记录完成原因。"""
    if prompt in llm.cache:
        return llm.cache[prompt], "cached"
    c = llm.llm.config
    resp = llm.llm.client.chat.completions.create(
        model=c.model, messages=[{"role": "user", "content": prompt}], temperature=c.temperature,
        max_tokens=c.max_tokens, **({"reasoning_effort": c.reasoning_effort} if c.reasoning_effort else {}))
    text = normalize_text(resp.choices[0].message.content or "").strip()
    llm.cache[prompt] = text
    return text, resp.choices[0].finish_reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/voice.json")
    args = ap.parse_args()
    llm = CachedLLM()
    docs = [d for d in load_corpus(ROOT / "data/corpus") if d.doc_type == "manual" and d.version == "V3.0"]
    models = sorted({d.model for d in docs})
    groups = []
    for g, m in enumerate(models):
        items = [ITEMS[(g + j * 2) % 6] for j in range(3)]
        picked = [next(d for d in docs if d.model == m and items[j] in d.title) for j in range(3)]
        q = f"{m} 的{'、'.join(items)}分别有哪些要求？"
        ctx = "\n\n".join(f"[E{i}] {d.title}（{d.version}，生效 {d.effective}）\n{d.body.strip()}"
                          for i, d in enumerate(picked, 1))
        cycles = [CYCLE.search(d.body).group(1) for d in picked]
        groups.append({"model": m, "docs": [d.doc_id for d in picked], "q": q, "ctx": ctx, "cycles": cycles})

    res: dict = {"n_groups": len(groups), "groups": [], "summary": {}}
    for mode in ("无规则", "有规则"):
        s = {"empty": 0, "person_nonzero": 0, "imperative_nonzero": 0, "review": 0,
             "all_cycles": 0, "uses_周期为X": 0, "cites": 0, "finish_reasons": {}}
        for g in groups:
            prompt = (RULES if mode == "有规则" else "") + PROMPT.format(ctx=g["ctx"], q=g["q"])
            ans, fin = call(llm, prompt)
            v = check_voice(ans)
            ok = sum(_WS.sub("", c) in _WS.sub("", ans) for c in g["cycles"])
            s["empty"] += not ans
            s["person_nonzero"] += v["person"] > 0
            s["imperative_nonzero"] += v["imperative"] > 0
            s["review"] += v["review"]
            s["all_cycles"] += ok == 3
            s["uses_周期为X"] += "周期为X" in v["time_forms"]
            s["cites"] += bool(re.search(r"\[E\d\]", ans))
            s["finish_reasons"][str(fin)] = s["finish_reasons"].get(str(fin), 0) + 1
            res["groups"].append({"mode": mode, "model": g["model"], "docs": g["docs"], "q": g["q"],
                                  "cycles": g["cycles"], "cycles_found": ok, "finish_reason": fin,
                                  "voice": v, "len": len(_WS.sub("", ans)), "answer": ans})
            print(mode, g["model"], fin, v, "cycles", ok, flush=True)
            llm.save()                      # 每次调用后落盘：本机共享、进程可能被中断
        res["summary"][mode] = s
        print(mode, s, flush=True)
        llm.save()
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

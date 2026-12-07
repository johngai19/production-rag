#!/usr/bin/env python3
"""查询处理实验的生成阶段：只做 LLM 调用，结果落盘，评估阶段离线复算。

生成内容：口语集的改写、原问集与口语集的多查询扩展、原问集的 HyDE 假设文档、
复合集的分解子问题、原问集的模型抽取。每类调用单独记录延迟分布。
断点续跑：已生成的结果在输出文件里逐条保存，重跑时跳过已有条目。

用法：OLLAMA_API_KEY=... python query_gen.py --out runs/query-generations.json
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np


class LLM:
    def __init__(self, model: str):
        from openai import OpenAI
        self.client = OpenAI(base_url="https://ollama.com/v1",
                             api_key=os.environ["OLLAMA_API_KEY"])
        self.model = model
        self.seg: dict[str, list[float]] = {}

    def ask(self, kind: str, prompt: str, max_tokens: int = 400) -> str:
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(
            model=self.model, max_tokens=max_tokens, temperature=0,
            messages=[{"role": "user", "content": prompt}])
        self.seg.setdefault(kind, []).append(time.perf_counter() - t0)
        return (r.choices[0].message.content or "").strip()

    def stats(self) -> dict:
        out = {}
        for kind, lat in self.seg.items():
            a = np.array(lat)
            out[kind] = {"calls": len(lat), "latency_mean_s": round(float(a.mean()), 3),
                         "latency_p50_s": round(float(np.percentile(a, 50)), 3),
                         "latency_p95_s": round(float(np.percentile(a, 95)), 3)}
        return out


REWRITE_PROMPT = ("把下面这句口语化的问题改写成一句书面、自包含的设备知识库检索问题："
                  "保留型号、故障码与版本号，把口语说法换成手册里的标准说法"
                  "（例如「多久换一次」改写为「更换周期是多少」、「要拧多紧」改写为「紧固扭矩应为多少」）。"
                  "只输出改写后的问题，不要解释。\n问题：")
MULTI_PROMPT = ("为下面这个问题生成 3 条检索查询，分别从同义说法、上下位概念、部件与事项的"
                "侧面改写，保留型号与故障码。每行一条，只输出查询本身。\n问题：")
HYDE_PROMPT = ("假定你是设备维护手册的编写者，请写一段 80 字左右的手册正文，直接陈述"
               "能回答下面问题的事实（包含周期、数值或处理步骤的占位表述），不要出现"
               "「本节」「如下」等元话语。\n问题：")
DECOMP_PROMPT = ("把下面这条复合问题拆成两个自包含的子问题（各自带型号与事项），每行一个，"
                 "只输出子问题。\n问题：")
EXTRACT_PROMPT = ('从问题中抽取字段，只输出 JSON：{"product": 型号或 null, "version": 版本号或 null, '
                  '"type": "manual"|"procedure"|"notice"|null}。type 表示答案所在文档类型：'
                  "维护周期与参数查手册填 manual，故障处理填 procedure，扭矩类通告填 notice。\n问题：")


def lines(txt: str) -> list[str]:
    return [x.strip("-• 0123456789.、") for x in txt.splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--variants", default="runs/query-variants.json")
    ap.add_argument("--llm", default="deepseek-v4.1-flash")
    ap.add_argument("--out", default="runs/query-generations.json")
    args = ap.parse_args()

    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    variants = json.loads(Path(args.variants).read_text(encoding="utf-8"))
    colloq, composite = variants["colloquial"], variants["composite"]
    out_path = Path(args.out)
    gen: dict = {"llm": args.llm, "rewrite": {}, "multiquery_original": {},
                 "multiquery_colloquial": {}, "hyde": {}, "decompose": {}, "extract": {}}
    if out_path.exists():
        gen.update(json.loads(out_path.read_text(encoding="utf-8")))

    def save() -> None:
        gen["llm_call_stats"] = llm.stats()
        out_path.write_text(json.dumps(gen, ensure_ascii=False, indent=2), encoding="utf-8")

    llm = LLM(args.llm)

    for e in colloq:
        if e["qid"] not in gen["rewrite"]:
            txt = llm.ask("rewrite", REWRITE_PROMPT + e["q"], max_tokens=800)
            gen["rewrite"][e["qid"]] = (txt.splitlines()[0] if txt else e["q"])
            save()
    print("rewrite done", flush=True)

    for name, items in (("multiquery_original", evals), ("multiquery_colloquial", colloq)):
        for e in items:
            if e["qid"] not in gen[name] or len(gen[name][e["qid"]]) < 4:
                txt = llm.ask("multiquery", MULTI_PROMPT + e["q"], max_tokens=1200)
                gen[name][e["qid"]] = [e["q"]] + lines(txt)[:3]
                save()
        print(name, "done", flush=True)

    for e in evals:
        if e["qid"] not in gen["hyde"] or not gen["hyde"][e["qid"]].strip():
            gen["hyde"][e["qid"]] = llm.ask("hyde", HYDE_PROMPT + e["q"], max_tokens=1500)
            save()
    print("hyde done", flush=True)

    for e in composite:
        if e["qid"] not in gen["decompose"]:
            txt = llm.ask("decompose", DECOMP_PROMPT + e["q"], max_tokens=800)
            gen["decompose"][e["qid"]] = lines(txt)[:2]
            save()
    print("decompose done", flush=True)

    for e in evals:
        if e["qid"] not in gen["extract"]:
            txt = llm.ask("extract", EXTRACT_PROMPT + e["q"], max_tokens=800)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                d = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                d = {}
            gen["extract"][e["qid"]] = {"product": d.get("product"),
                                        "version": d.get("version"),
                                        "type": d.get("type")}
            save()
    print("extract done", flush=True)
    save()
    print(json.dumps(llm.stats(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

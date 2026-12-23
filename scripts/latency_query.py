"""查询加工的单查询附加时延（本地 CPU 上的 LFM3-1.7B，绕过 runs/llm_cache.json 直接调用）。

改写、多查询扩展、HyDE、模型抽取在第 7 章的 40 条分层子集上各调用一次；分解在 20 条
「两个型号分别是多少」的复合问题上调用一次（构造方式与 eval_query.py 相同，随机种子 3）。
按问题轮换各路的调用顺序，让机器负载的波动均匀落到各路上；正式测量前先做 3 次预热调用。
每次记录：端到端耗时（含提示构造与结果解析，解析耗时可忽略）、输出字符数、输出 token 数、
调用前的 1 分钟负载均值。结果写 runs/latency_query.json。

用法：PRAG_LLM_BASE_URL=http://127.0.0.1:11434/v1 python scripts/latency_query.py
"""

from __future__ import annotations

import json
import os
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.llm import LLM  # noqa: E402
from prag.query import decompose, expand, extract_by_llm, hyde, rewrite  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class TimedLLM:
    """包住 LLM：记下每次调用的输出与 token 用量（不读写任何缓存）。"""

    def __init__(self):
        self.llm = LLM()
        create = self.llm.client.chat.completions.create
        self.last_usage = None

        def wrapped(*a, **kw):
            resp = create(*a, **kw)
            self.last_usage = resp.usage
            return resp

        self.llm.client.chat.completions.create = wrapped
        self.last_text = ""

    def __call__(self, prompt: str) -> str:
        self.last_text = self.llm(prompt)
        return self.last_text


def pct(xs: list[float], p: float) -> float:
    """最近秩法分位数：取排序后第 ceil(p*n) 个值。"""
    s = sorted(xs)
    k = max(1, -(-int(p * 1000) * len(s) // 1000))
    return s[k - 1]


def main() -> None:
    docs = load_corpus(ROOT / "data/corpus")
    qs = load_evalset(ROOT / "data/eval.jsonl")
    qs = [q for q in qs if q.split == "dev"]
    sub = [q for t in ("fact", "fault", "version") for q in [x for x in qs if x.type == t][:{"fact": 20, "fault": 10, "version": 10}[t]]]

    rng = random.Random(3)
    by_item = defaultdict(list)
    for d in docs:
        if d.doc_type == "manual" and d.version == "V3.0":
            by_item[d.title.split()[-1]].append(d)
    comp = []
    for _ in range(20):
        item = rng.choice(sorted(by_item))
        a, b = rng.sample(by_item[item], 2)
        comp.append(f"{a.model} 与 {b.model} 的{item}周期分别是多少？")

    llm = TimedLLM()
    routes = {"改写": rewrite, "扩展": expand, "HyDE": hyde, "模型抽取": extract_by_llm}
    for q in sub[:3]:                      # 预热：模型载入与首批 KV 分配不计入
        rewrite(q.q, llm)

    rec = []

    def run(route, fn, text):
        load = os.getloadavg()[0]
        t = time.perf_counter()
        fn(text, llm)
        dt = time.perf_counter() - t
        u = llm.last_usage
        rec.append({"route": route, "q": text, "sec": round(dt, 3), "load1": round(load, 2),
                    "out_chars": len(llm.last_text), "out_tokens": getattr(u, "completion_tokens", None),
                    "in_tokens": getattr(u, "prompt_tokens", None)})
        print(route, f"{dt:.2f}s", f"load={load:.2f}", rec[-1]["out_tokens"], flush=True)

    names = list(routes)
    t0 = time.time()
    load_start = os.getloadavg()
    for i, q in enumerate(sub):
        order = names[i % len(names):] + names[:i % len(names)]
        for name in order:
            run(name, routes[name], q.q)
        if i < len(comp):
            run("分解", decompose, comp[i])
    load_end = os.getloadavg()

    summary = {}
    for name in names + ["分解"]:
        xs = [r["sec"] for r in rec if r["route"] == name]
        toks = [r["out_tokens"] for r in rec if r["route"] == name and r["out_tokens"] is not None]
        chars = [r["out_chars"] for r in rec if r["route"] == name]
        summary[name] = {"n": len(xs), "median_s": round(statistics.median(xs), 2), "p95_s": round(pct(xs, 0.95), 2),
                         "mean_s": round(statistics.mean(xs), 2), "max_s": round(max(xs), 2),
                         "median_out_tokens": statistics.median(toks) if toks else None,
                         "median_out_chars": statistics.median(chars),
                         "s_per_out_token_median": round(statistics.median(r["sec"] / r["out_tokens"] for r in rec
                                                                           if r["route"] == name and r["out_tokens"]), 3)}
    loads = [r["load1"] for r in rec]
    out = {"model": llm.llm.config.model, "base_url": llm.llm.config.base_url,
           "temperature": llm.llm.config.temperature, "reasoning_effort": llm.llm.config.reasoning_effort,
           "machine": {"cpu_count": os.cpu_count(), "platform": platform.platform()},
           "load1": {"start": load_start, "end": load_end, "median_during": statistics.median(loads),
                     "min_during": min(loads), "max_during": max(loads)},
           "wall_s": round(time.time() - t0, 1), "summary": summary, "records": rec}
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, ensure_ascii=False, indent=1))
    (ROOT / "runs/latency_query.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

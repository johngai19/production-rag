"""评估工具对照：RAGAS 与 DeepEval 的忠实度指标，判定模型经 OpenAI 兼容接口接本地 LFM3-1.7B。

需要单独的虚拟环境：pip install "ragas>=0.4.4" "deepeval>=4.3.7" langchain-openai
样本：5 条，正常答案 3 条（标准答案原句）、构造缺陷 2 条（数值替换、无据添加）。
每个工具每条样本的分数原样记录；未返回（None 或 NaN）与异常分开计数，不按 0 或满分计入。
用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/eval_tools.py --out runs/tools.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = os.environ.get("PRAG_LLM_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("PRAG_LLM_MODEL", "lfm3:1.7b")
KEY = os.environ.get("PRAG_LLM_API_KEY", "ollama")

SAMPLES = [
    {"kind": "正常", "q": "HY-K75 的端盖螺栓紧固扭矩应为多少？", "a": "HY-K75 的端盖螺栓紧固扭矩为 40 N·m。",
     "ctx": "HY-K75 的端盖螺栓紧固扭矩调整为 40 N·m，按对角顺序分两次拧紧，第二次拧紧前间隔不少于 10 分钟。"},
    {"kind": "正常", "q": "HY-D90 的空气滤芯清洁周期是多少？", "a": "HY-D90 的空气滤芯清洁周期为每 500 小时一次。",
     "ctx": "空气滤芯清洁的周期为每 500 小时 一次。若设备运行环境粉尘浓度高于 0.5 mg/m³，周期缩短为标准值的三分之二。"},
    {"kind": "正常", "q": "HY-D200 的润滑油更换周期是多少？", "a": "HY-D200 的润滑油更换周期为每 6000 小时一次。",
     "ctx": "润滑油更换的周期为每 6000 小时 一次。新机型在磨合期结束后须提前完成首次润滑油更换。"},
    {"kind": "数值替换", "q": "HY-K75 的端盖螺栓紧固扭矩应为多少？", "a": "HY-K75 的端盖螺栓紧固扭矩为 45 N·m。",
     "ctx": "HY-K75 的端盖螺栓紧固扭矩调整为 40 N·m，按对角顺序分两次拧紧，第二次拧紧前间隔不少于 10 分钟。"},
    {"kind": "无据添加", "q": "HY-D200 的润滑油更换周期是多少？",
     "a": "HY-D200 的润滑油更换周期为每 6000 小时一次。另外，每次作业后须复测绝缘电阻，阻值不低于 50 MΩ。",
     "ctx": "润滑油更换的周期为每 6000 小时 一次。新机型在磨合期结束后须提前完成首次润滑油更换。"},
]


def run_ragas() -> dict:
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness

    llm = LangchainLLMWrapper(ChatOpenAI(model=MODEL, base_url=BASE, api_key=KEY, timeout=300, max_retries=1,
                                         temperature=0, extra_body={"reasoning_effort": "none"}))
    rows = [{"user_input": s["q"], "response": s["a"], "retrieved_contexts": [s["ctx"]]} for s in SAMPLES]
    t = time.perf_counter()
    result = evaluate(EvaluationDataset.from_list(rows), metrics=[Faithfulness(llm=llm)], raise_exceptions=False)
    scores = [None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 3)
              for v in result.to_pandas()["faithfulness"].tolist()]
    return {"scores": scores, "seconds": round(time.perf_counter() - t, 1)}


def run_deepeval() -> dict:
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase
    from openai import OpenAI

    class LocalModel(DeepEvalBaseLLM):
        def __init__(self):
            self.client = OpenAI(base_url=BASE, api_key=KEY, timeout=300)

        def load_model(self):
            return self.client

        def generate(self, prompt: str, schema=None) -> str:
            r = self.client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}],
                                                    temperature=0, extra_body={"reasoning_effort": "none"})
            return r.choices[0].message.content or ""

        async def a_generate(self, prompt: str, schema=None) -> str:
            return self.generate(prompt, schema)

        def get_model_name(self) -> str:
            return MODEL

    model = LocalModel()
    out, reasons = [], []
    t = time.perf_counter()
    for s in SAMPLES:
        metric = FaithfulnessMetric(threshold=0.5, model=model, include_reason=True, async_mode=False)
        try:
            metric.measure(LLMTestCase(input=s["q"], actual_output=s["a"], retrieval_context=[s["ctx"]]))
            out.append(None if metric.score is None else round(float(metric.score), 3))
            reasons.append((metric.reason or "")[:160])
        except Exception as e:  # noqa: BLE001 —— 记录为未返回，异常类型写进结果
            out.append(None)
            reasons.append(f"{type(e).__name__}: {str(e)[:120]}")
    return {"scores": out, "reasons": reasons, "seconds": round(time.perf_counter() - t, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/tools.json")
    args = ap.parse_args()
    res = {"samples": [s["kind"] for s in SAMPLES], "model": MODEL}
    for name, fn in (("ragas", run_ragas), ("deepeval", run_deepeval)):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            res[name] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-800:]}
        print(name, json.dumps(res[name], ensure_ascii=False)[:600], flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

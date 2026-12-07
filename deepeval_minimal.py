#!/usr/bin/env python3
"""第 12 章 DeepEval 最小评估脚本：对 5 条问答计算 FaithfulnessMetric 与
AnswerRelevancyMetric，判定模型经 OpenAI 兼容接口接入（环境变量 OLLAMA_API_KEY）。

用法：OLLAMA_API_KEY=... python deepeval_minimal.py --out runs/deepeval-minimal.json
"""
import argparse
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="runs/judge-items.json")
    ap.add_argument("--out", default="runs/deepeval-minimal.json")
    args = ap.parse_args()

    os.environ.setdefault("OPENAI_API_KEY", os.environ.get("OLLAMA_API_KEY", ""))
    os.environ.setdefault("OPENAI_BASE_URL", "https://ollama.com/v1")

    from deepeval.models.base_model import DeepEvalBaseLLM
    from openai import OpenAI

    class OllamaCloudModel(DeepEvalBaseLLM):
        def __init__(self):
            self.client = OpenAI(base_url="https://ollama.com/v1",
                                 api_key=os.environ["OPENAI_API_KEY"])

        def load_model(self):
            return self.client

        def generate(self, prompt: str, schema=None) -> str:
            r = self.client.chat.completions.create(
                model="deepseek-v4.1-flash",
                messages=[{"role": "user", "content": prompt}], temperature=0)
            return r.choices[0].message.content

        async def a_generate(self, prompt: str, schema=None) -> str:
            return self.generate(prompt, schema)

        def get_model_name(self):
            return "deepseek-v4.1-flash"

    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    items = json.loads(Path(args.answers).read_text(encoding="utf-8"))["items"][:5]
    model = OllamaCloudModel()
    fm = FaithfulnessMetric(threshold=0.5, model=model)
    am = AnswerRelevancyMetric(threshold=0.5, model=model)
    rows = []
    for it in items:
        tc = LLMTestCase(input=it["q"], actual_output=it["answer"],
                         retrieval_context=[it["ctx"]], expected_output=it["gold_answer"])
        fm.measure(tc)
        am.measure(tc)
        rows.append({"id": it["id"], "faithfulness": fm.score, "faithfulness_reason": fm.reason,
                     "answer_relevancy": am.score, "answer_relevancy_reason": am.reason})
    out = {"scores": {
        "faithfulness": round(sum(r["faithfulness"] for r in rows) / len(rows), 4),
        "answer_relevancy": round(sum(r["answer_relevancy"] for r in rows) / len(rows), 4)},
        "per_item": rows}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["scores"], ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""第 12 章 RAGAS 最小评估脚本：对 5 条问答计算 faithfulness 与 answer_relevancy。

判定模型经 OpenAI 兼容接口接入（环境变量 OLLAMA_API_KEY），嵌入用本地 bge-m3。
用法：OLLAMA_API_KEY=... python ragas_minimal.py --out runs/ragas-minimal.json
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--answers", default="runs/judge-items.json")
    ap.add_argument("--out", default="runs/ragas-minimal.json")
    ap.add_argument("--faithfulness-only", action="store_true")
    args = ap.parse_args()

    import os
    os.environ.setdefault("OPENAI_API_KEY", os.environ.get("OLLAMA_API_KEY", ""))
    os.environ.setdefault("OPENAI_BASE_URL", "https://ollama.com/v1")

    from datasets import Dataset
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, faithfulness

    items = json.loads(Path(args.answers).read_text(encoding="utf-8"))["items"][:5]
    data = {"question": [it["q"] for it in items],
            "answer": [it["answer"] for it in items],
            "contexts": [[it["ctx"]] for it in items],
            "ground_truth": [it["gold_answer"] for it in items]}
    llm = LangchainLLMWrapper(ChatOpenAI(model="deepseek-v4.1-flash",
                                         openai_api_base="https://ollama.com/v1",
                                         openai_api_key=os.environ["OPENAI_API_KEY"],
                                         max_tokens=4000, timeout=90, max_retries=1))
    metrics = [faithfulness] if args.faithfulness_only else [faithfulness, answer_relevancy]
    emb = None
    if not args.faithfulness_only:
        emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="BAAI/bge-m3"))
    result = evaluate(Dataset.from_dict(data), metrics=metrics,
                      llm=llm, embeddings=emb)
    df = result.to_pandas()
    cols = [c for c in ("faithfulness", "answer_relevancy") if c in df]
    out = {"scores": {c: (None if df[c].isna().all() else round(float(df[c].mean()), 4))
                      for c in cols},
           "per_item": df[cols].round(4).to_dict("records")}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()

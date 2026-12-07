#!/usr/bin/env python3
"""生成侧实验共用驱动：经 OpenAI 兼容接口调用云端模型。

API 钥从环境变量 OLLAMA_API_KEY 读取，代码内不含凭据。
上下文构造共用 BM25 文档级排序（与 eval_retrieval.py 相同的分词）。
"""
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = os.environ.get("OLLAMA_BASE", "https://ollama.com/v1")
MODEL = os.environ.get("GEN_MODEL", "deepseek-v4.1-flash")
KEY = os.environ.get("OLLAMA_API_KEY", "")


def chat(messages, temperature=0.0, max_tokens=4000):
    # 该模型为推理型：先输出推理内容再输出正文，max_tokens 需同时覆盖两者，
    # 预算过小时 finish_reason=length 且正文为空。
    body = json.dumps({"model": MODEL, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body, headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def run_many(jobs, workers=8):
    """jobs: list of (key, messages, temperature). Returns {key: output or None}."""
    out = {}
    def one(job):
        k, msgs, t = job
        try:
            return k, chat(msgs, temperature=t)
        except Exception as e:  # noqa: BLE001
            return k, {"error": str(e)}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, v in ex.map(one, jobs):
            out[k] = v
    return out


def load_docs(corpus: Path) -> dict:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def tokenize(s: str):
    return re.findall(r"[a-zA-Z0-9]+|[一-鿿]", s.lower())


def bm25_rank(docs: dict, query: str):
    from rank_bm25 import BM25Okapi
    ids = list(docs)
    bm = BM25Okapi([tokenize(docs[i]) for i in ids])
    scores = bm.get_scores(tokenize(query))
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])]


def approx_tokens(text: str) -> int:
    """近似 token 数：汉字每字计 1，英文与数字按词计，标点不计。"""
    return len(tokenize(text))


def context_block(doc_ids, docs, numbered=True):
    parts = []
    for i, d in enumerate(doc_ids, 1):
        tag = f"[E{i}] " if numbered else ""
        parts.append(tag + docs[d])
    return "\n\n".join(parts)


def save(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path)

#!/usr/bin/env python3
"""为全部文档生成摘要与假设问题（第 13 章摘要索引与假设问题索引的索引数据）。

调用 OpenAI 兼容接口，钥从环境变量 OLLAMA_API_KEY 读，不落盘。
输出 JSON：{doc_id: {"summary": ..., "questions": [...]}}，支持断点续跑。

用法：OLLAMA_API_KEY=... python gen_index.py --corpus corpus --out runs/gen-index-source.json
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import requests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--out", default="runs/gen-index-source.json")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--endpoint", default="https://ollama.com/v1")
    ap.add_argument("--batch", type=int, default=6)
    args = ap.parse_args()
    key = os.environ["OLLAMA_API_KEY"]

    docs = {}
    for p in sorted(Path(args.corpus).rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    out_path = Path(args.out)
    done = {}
    if out_path.exists():
        done = json.loads(out_path.read_text(encoding="utf-8"))
    ids = [d for d in docs if d not in done]
    print(f"docs={len(docs)} todo={len(ids)}", flush=True)

    head = (
        "为下面每篇设备文档生成索引数据。严格输出 JSON 数组，每篇一项，不要输出其他文字。\n"
        "每项格式：{\"doc_id\": \"编号\", \"summary\": \"不超过80字的一段摘要，保留型号、对象与关键数值\", "
        "\"questions\": [\"这篇文档能回答的问题1\", \"问题2\", \"问题3\"]}\n"
        "问题写成用户提问的口吻，共 3 个，覆盖文档的主要事实。\n\n"
    )
    for i in range(0, len(ids), args.batch):
        batch = ids[i:i + args.batch]
        body = "\n\n".join("[%s]\n%s" % (d, docs[d]) for d in batch)
        r = requests.post(
            args.endpoint + "/chat/completions",
            headers={"Authorization": "Bearer " + key},
            json={"model": args.model,
                  "messages": [{"role": "user", "content": head + body}],
                  "temperature": 0.2},
            timeout=300)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        m = re.search(r"\[.*\]", text, re.S)
        items = json.loads(m.group(0))
        for it in items:
            done[it["doc_id"]] = {"summary": it["summary"], "questions": it["questions"]}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(done, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{i + len(batch)}/{len(ids)} ok", flush=True)
        time.sleep(0.5)
    print(f"wrote {args.out} total={len(done)}")


if __name__ == "__main__":
    main()

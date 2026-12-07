#!/usr/bin/env python3
"""第15章实验：证据总量对生成延迟的影响。Ollama Cloud deepseek-v4.1-flash。
证据按目标输入 token 档位组装（用 API 返回的 usage.prompt_tokens 记录实际值），
每档 3 次，temperature=0，max_tokens=200，同一问题同一证据池。
"""
import json, os, time, urllib.request
from pathlib import Path

BASE = Path.home() / "rag2" / "code"
KEY = os.environ["OLLAMA_API_KEY"]
URL = "https://ollama.com/v1/chat/completions"
MODEL = "deepseek-v4.1-flash"

def call(messages, max_tokens=200):
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0,
                       "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read())
    return time.perf_counter() - t0, data.get("usage", {}), data["choices"][0]["message"]["content"]

def main():
    docs = {}
    for p in sorted((BASE / "corpus").rglob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    q = "HY-K75 空压机的润滑油更换周期是多少？"
    gold_text = next(t for t in docs.values() if "HY-K75" in t and "润滑油更换" in t)
    filler = [t for did, t in docs.items() if t is not gold_text]
    # 证据池：金标文档在前，其余文档依次填充；按字符数近似控制规模，四档目标字符数
    targets = [1500, 4500, 9000, 18000]
    rows = []
    for target in targets:
        parts, n = [gold_text], len(gold_text)
        for t in filler:
            if n >= target: break
            parts.append(t); n += len(t)
        evidence = "\n\n".join(parts)
        msgs = [{"role": "system", "content": "依据给定资料回答问题，给出数值与单位。"},
                {"role": "user", "content": f"资料：\n{evidence}\n\n问题：{q}"}]
        for rep in range(3):
            dt, usage, ans = call(msgs)
            rows.append({"target_chars": target, "evidence_chars": len(evidence), "rep": rep,
                         "seconds": round(dt, 3), "prompt_tokens": usage.get("prompt_tokens"),
                         "completion_tokens": usage.get("completion_tokens"),
                         "answer_has_4000": "4000" in ans})
            print(rows[-1], flush=True)
    out = {"model": MODEL, "question": q, "rows": rows}
    (BASE / "runs" / "gen-latency-ch15.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote runs/gen-latency-ch15.json")

if __name__ == "__main__":
    main()

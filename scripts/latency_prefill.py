"""证据规模与生成时延：预填充与解码分开计时（本地 LFM3-1.7B，Ollama 原生接口）。

固定同一个问题（评估集 Q001），证据取 BM25 前 k 篇整篇文档，按第 10 章的呈现模板编号，
提示与 eval_assembly.py 的作答提示相同。k 分四档（3、10、25、50 篇），每档调用 3 次，
各轮内按档位轮换顺序，让机器负载的波动均匀落到各档上；正式测量前做 1 次预热调用。

Ollama 会复用与上一次请求相同的提示前缀的 KV 缓存，同一档重复调用时预填充几乎为零。
为了每次都测到完整的预填充，提示开头加一行各不相同的请求编号，前缀从第一个词元起就不同。

每次记录（来自 /api/chat 的返回字段）：输入词元数 prompt_eval_count、预填充耗时
prompt_eval_duration、输出词元数 eval_count、解码耗时 eval_duration、总耗时 total_duration，
以及调用前的 1 分钟负载均值与答案是否含金标字符串。上下文窗口设为 32,768，输出上限 512，温度 0。

用法：OLLAMA_URL=http://127.0.0.1:11500 python scripts/latency_prefill.py --out runs/latency_prefill.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_assembly import PROMPT  # noqa: E402

TIERS = (3, 10, 25, 50)
ROUNDS = 3


def chat(url: str, model: str, prompt: str) -> dict:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                       "options": {"temperature": 0, "num_ctx": 32768, "num_predict": 512}}).encode()
    req = urllib.request.Request(url + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    out["wall_s"] = time.perf_counter() - t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/latency_prefill.json")
    ap.add_argument("--model", default="lfm3:1.7b")
    args = ap.parse_args()
    url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11500")
    docs = load_corpus(ROOT / "data/corpus")
    q = next(x for x in load_evalset(ROOT / "data/eval.jsonl") if x.qid == "Q001")
    bm = BM25Index([d.text for d in docs])
    ranked = [docs[h.idx] for h in bm.search(q.q, max(TIERS))]

    def ctx(k: int) -> str:
        return "\n\n".join(f"[E{i}] {d.title}（{d.version}，生效 {d.effective}）\n{d.body.strip()}"
                           for i, d in enumerate(ranked[:k], 1))

    n = re.compile(r"\s+")
    seq = 0

    def call(k: int) -> dict:
        nonlocal seq
        seq += 1
        prompt = f"请求编号 r{seq:03d}\n" + PROMPT.format(ctx=ctx(k), q=q.q)
        load = os.getloadavg()[0]
        r = chat(url, args.model, prompt)
        ans = r["message"]["content"]
        rec = {"k": k, "seq": seq, "load1": round(load, 2), "in_chars": len(n.sub("", prompt)),
               "prompt_tokens": r.get("prompt_eval_count"), "prefill_s": round(r.get("prompt_eval_duration", 0) / 1e9, 3),
               "out_tokens": r.get("eval_count"), "decode_s": round(r.get("eval_duration", 0) / 1e9, 3),
               "load_s": round(r.get("load_duration", 0) / 1e9, 3), "total_s": round(r.get("total_duration", 0) / 1e9, 3),
               "wall_s": round(r["wall_s"], 3), "done_reason": r.get("done_reason"),
               "correct": n.sub("", q.answer) in n.sub("", ans), "answer": ans[:300]}
        print(json.dumps({k2: v for k2, v in rec.items() if k2 != "answer"}, ensure_ascii=False), flush=True)
        return rec

    warm = call(TIERS[0])
    load_start = os.getloadavg()
    rec = []
    for r in range(ROUNDS):
        order = TIERS[r % len(TIERS):] + TIERS[:r % len(TIERS)]
        for k in order:
            rec.append(call(k))
    load_end = os.getloadavg()
    summary = {}
    for k in TIERS:
        xs = [x for x in rec if x["k"] == k]
        med = lambda f: round(statistics.median(x[f] for x in xs), 3)  # noqa: E731
        summary[str(k)] = {"n": len(xs), "prompt_tokens": med("prompt_tokens"), "prefill_s": med("prefill_s"),
                           "prefill_tok_per_s": round(statistics.median(x["prompt_tokens"] / x["prefill_s"] for x in xs), 1),
                           "out_tokens": med("out_tokens"), "decode_s": med("decode_s"),
                           "decode_tok_per_s": round(statistics.median(x["out_tokens"] / x["decode_s"] for x in xs), 2),
                           "total_s": med("total_s"), "total_min": min(x["total_s"] for x in xs),
                           "total_max": max(x["total_s"] for x in xs), "correct": sum(x["correct"] for x in xs)}
    out = {"model": args.model, "url": url, "question": q.qid, "tiers": TIERS, "rounds": ROUNDS,
           "options": {"temperature": 0, "num_ctx": 32768, "num_predict": 512},
           "load1": {"start": load_start, "end": load_end, "median_during": statistics.median(x["load1"] for x in rec)},
           "warmup": warm, "summary": summary, "records": rec}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

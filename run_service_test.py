#!/usr/bin/env python3
"""第 14 章服务实跑：起服务、建初始索引、增删改、版本切换与回滚、缓存计时。

前置：先用 build_initial_index.py 或本脚本的 --seed 把语料的一个子集写入 v1。
本脚本自带 seed：取 corpus 前 40 篇写入 v1（经服务代码的 IndexVersion，
与服务运行时同一路径），然后以子进程起 uvicorn 做 HTTP 级验证。

用法：python run_service_test.py --corpus corpus --out runs/service-test.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8414"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--out", default="runs/service-test.json")
    ap.add_argument("--store", default="./rag_store_test")
    args = ap.parse_args()

    store = Path(args.store)
    env = dict(os.environ, RAG_STORE=str(store.resolve()))
    sys.path.insert(0, str(Path(__file__).parent))

    # ---- seed v1：40 篇文档 ----
    import importlib
    os.environ["RAG_STORE"] = str(store.resolve())
    svc = importlib.import_module("rag_service")
    cache = svc.EmbeddingCache(store / "embedding_cache.json")
    v1 = svc.IndexVersion(store / "versions" / "v1")
    docs = {}
    for p in sorted(Path(args.corpus).rglob("*.md"))[:40]:
        docs[p.stem] = p.read_text(encoding="utf-8")
    t0 = time.time()
    for doc_id, text in docs.items():
        v1.upsert_doc(doc_id, text, cache)
    seed_seconds = round(time.time() - t0, 2)
    svc.set_current("v1")
    record = {"seed": {"n_docs": len(v1.docs), "n_chunks": len(v1.chunks), "seconds": seed_seconds,
                       "cache_entries_after_seed": len(cache.data)}}

    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "rag_service:app",
                             "--port", "8414", "--log-level", "warning"],
                            cwd=str(Path(__file__).parent), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(120):
            try:
                if requests.get(f"{BASE}/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                time.sleep(1)
        record["health_initial"] = requests.get(f"{BASE}/health", timeout=5).json()

        q = "HY-K110 的润滑油更换周期是多少？"
        record["search_before"] = requests.post(f"{BASE}/search", json={"q": q, "k": 3}, timeout=60).json()

        # ---- 新增 ----
        new_doc = ("# HY-K110 润滑油更换补充通告\n\n文档编号：TST-001　版本：V1.0\n\n"
                   "## 新要求\n\nHY-K110 的润滑油更换周期临时调整为每 4500 小时一次，"
                   "本通告有效期内以本通告为准。\n")
        r = requests.post(f"{BASE}/docs/TST-001", json={"text": new_doc}, timeout=60)
        record["add"] = {"status": r.status_code, "resp": r.json(),
                         "health": requests.get(f"{BASE}/health", timeout=5).json()}

        # ---- 修改（同 doc 改周期数值） ----
        mod_doc = new_doc.replace("4500", "4800")
        r = requests.put(f"{BASE}/docs/TST-001", json={"text": mod_doc}, timeout=60)
        record["modify"] = {"status": r.status_code, "resp": r.json(),
                            "health": requests.get(f"{BASE}/health", timeout=5).json()}
        s = requests.post(f"{BASE}/search", json={"q": "HY-K110 润滑油更换周期临时调整为多少小时？", "k": 3}, timeout=60).json()
        record["search_after_modify"] = s

        # ---- 删除 ----
        r = requests.delete(f"{BASE}/docs/TST-001", timeout=30)
        record["delete"] = {"status": r.status_code, "resp": r.json(),
                            "health": requests.get(f"{BASE}/health", timeout=5).json()}
        s = requests.post(f"{BASE}/search", json={"q": "HY-K110 润滑油更换周期临时调整为多少小时？", "k": 5}, timeout=60).json()
        record["search_after_delete_top"] = [x["doc_id"] for x in s["results"]]

        # ---- 嵌入缓存计时：同一文本首次嵌入 vs 命中缓存 ----
        probe = "缓存计时探针文本：HY-Z999 型设备的主轴承更换周期为每 12000 小时一次，作业前须停机挂牌。"
        import numpy as np  # noqa: F401
        c2 = svc.EmbeddingCache(store / "embedding_cache.json")
        t0 = time.time(); c2.embed([probe]); t_first = time.time() - t0
        t0 = time.time(); c2.embed([probe]); t_cached = time.time() - t0
        record["cache_timing"] = {"first_embed_seconds": round(t_first, 4),
                                  "cached_seconds": round(t_cached, 4),
                                  "hits": c2.hits, "misses": c2.misses}

        # ---- 版本重建、切换、回滚 ----
        r = requests.post(f"{BASE}/admin/rebuild", timeout=600)
        record["rebuild"] = {"status": r.status_code, "resp": r.json()}
        new_version = r.json()["built"]
        r = requests.post(f"{BASE}/admin/switch", json={"version": new_version}, timeout=30)
        record["switch"] = {"status": r.status_code, "resp": r.json(),
                            "health": requests.get(f"{BASE}/health", timeout=5).json()}
        record["search_on_new_version"] = requests.post(f"{BASE}/search", json={"q": q, "k": 3}, timeout=60).json()
        r = requests.post(f"{BASE}/admin/rollback", timeout=30)
        record["rollback"] = {"status": r.status_code, "resp": r.json(),
                              "health": requests.get(f"{BASE}/health", timeout=5).json()}
    finally:
        proc.terminate()
        try:
            out_log = proc.communicate(timeout=15)[0]
        except subprocess.TimeoutExpired:
            proc.kill(); out_log = proc.communicate()[0]
        record["server_log_tail"] = (out_log or "")[-800:]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "server_log_tail"}, ensure_ascii=False, indent=2)[:4000])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

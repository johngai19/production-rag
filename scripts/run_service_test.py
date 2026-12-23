"""检索服务的端到端演练（进程内 TestClient，不需要另起 uvicorn）。

1. 用语料前 40 篇建 v1，记录冷建成耗时、文档数、块数；
2. 增删改：新增一篇临时通告 TST-001，改数值，再删除，每步读健康检查与检索结果；
3. 修改只影响一节：把 HY-K110 的润滑油手册中的周期改掉，看重新嵌入的块数；
4. 乱序事件：源头版本号较小的旧事件晚到，被丢弃；
5. 重建、切换、回滚，以及热重建的缓存命中增量；
6. 对账：源头删一篇、改一篇，跑两轮；
7. 缓存探针：同一文本首次嵌入与命中的耗时；
8. 故障演练：指针指向不存在的版本；现行版本的向量文件被截断；缓存文件损坏。

用法：RAG_MODEL=BAAI/bge-small-zh-v1.5 python scripts/run_service_test.py --out runs/service_test.json
存储目录固定为 runs/service_store（每次运行前清空）。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
STORE = ROOT / "runs/service_store"


def fresh_app():
    """重新导入服务模块：模拟一次进程重启（模块级的缓存、计数与留痕都重新创建）。"""
    import prag.service.app as m
    return importlib.reload(m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/service_test.json")
    args = ap.parse_args()
    shutil.rmtree(STORE, ignore_errors=True)
    os.environ["RAG_STORE"] = str(STORE)
    os.environ.setdefault("RAG_MODEL", "BAAI/bge-small-zh-v1.5")
    from fastapi.testclient import TestClient
    from prag.corpus import load_corpus
    from prag.service import reconcile

    m = fresh_app()
    c = TestClient(m.app)
    docs = load_corpus(ROOT / "data/corpus")[:40]
    res: dict = {"model": os.environ["RAG_MODEL"]}

    t0 = time.perf_counter()
    for d in docs:
        c.post(f"/docs/{d.doc_id}", json={"text": d.text})
    h = c.get("/health").json()
    res["build"] = {"seconds": round(time.perf_counter() - t0, 2), "n_docs": h["n_docs"], "n_chunks": h["n_chunks"],
                    "misses": h["cache"]["misses"]}
    q = "HY-K110 的润滑油更换周期是多少？"
    res["baseline_top"] = [r["doc_id"] for r in c.post("/search", json={"q": q, "k": 3}).json()["results"]]

    # 2. 增删改
    tst = ("# 关于 HY-K110 润滑油更换周期的临时通告\n\n文档编号：TST-001　版本：V1.0　生效日期：2026-12-01\n\n"
           "## 临时要求\n\nHY-K110 的润滑油更换周期临时调整为每 4500 小时一次，有效期至新版手册发布。\n")
    steps = {}
    steps["post"] = c.post("/docs/TST-001", json={"text": tst}).json()
    steps["post_again"] = c.post("/docs/TST-001", json={"text": tst}).status_code
    steps["health_after_post"] = {k: c.get("/health").json()[k] for k in ("n_docs", "n_chunks")}
    m0 = m.cache.misses
    steps["put"] = c.put("/docs/TST-001", json={"text": tst.replace("4500", "4800")}).json()
    steps["put_misses"] = m.cache.misses - m0
    r = c.post("/search", json={"q": "HY-K110 润滑油更换周期临时调整为多少小时？", "k": 5}).json()["results"]
    steps["search_after_put"] = {"top": r[0]["doc_id"], "has_4800": "4800" in r[0]["text"], "has_4500": any("4500" in x["text"] for x in r)}
    m0 = m.cache.misses
    steps["put_same"] = c.put("/docs/TST-001", json={"text": tst.replace("4500", "4800")}).json()
    steps["put_same_misses"] = m.cache.misses - m0
    steps["delete"] = c.delete("/docs/TST-001").json()
    steps["delete_again"] = c.delete("/docs/TST-001").status_code
    r = c.post("/search", json={"q": "HY-K110 润滑油更换周期临时调整为多少小时？", "k": 5}).json()["results"]
    steps["tst_in_top5_after_delete"] = any(x["doc_id"] == "TST-001" for x in r)
    res["crud"] = steps

    # 3. 修改只影响一节
    man = next(d for d in docs if d.model == "HY-K110" and "润滑油更换" in d.title)
    old_val = next(str(f) for f in ("2000", "3000", "4000", "5000", "6000") if f"每 {f} 小时" in man.text)
    m0 = m.cache.misses
    out = c.put(f"/docs/{man.doc_id}", json={"text": man.text.replace(f"每 {old_val} 小时", "每 2500 小时")}).json()
    res["section_edit"] = {"doc_id": man.doc_id, "n_chunks": out["n_chunks"], "misses": m.cache.misses - m0}
    c.put(f"/docs/{man.doc_id}", json={"text": man.text})            # 改回

    # 4. 乱序事件
    seq = {}
    seq["v2"] = c.put("/docs/MAN-SEQ", json={"text": "# 测试\n\n## 一\n\n第二版内容。\n", "source_version": 2}).json()
    seq["v1_late"] = c.put("/docs/MAN-SEQ", json={"text": "# 测试\n\n## 一\n\n第一版内容。\n", "source_version": 1}).json()
    seq["text_now"] = "第二版" in c.post("/search", json={"q": "测试", "k": 1}).json()["results"][0]["text"]
    c.delete("/docs/MAN-SEQ")
    res["out_of_order"] = seq

    # 5. 重建、切换、回滚
    ver = {}
    ver["rebuild"] = c.post("/admin/rebuild").json()
    ver["switch"] = c.post("/admin/switch", json={"version": "v2"}).json()
    ver["top_after_switch"] = [r["doc_id"] for r in c.post("/search", json={"q": q, "k": 3}).json()["results"]]
    ver["rollback"] = c.post("/admin/rollback").json()
    ver["health_after_rollback"] = c.get("/health").json()["version"]
    res["versions"] = ver

    # 6. 对账
    src = {d.doc_id: d.text for d in docs}
    removed = docs[5].doc_id
    src.pop(removed)
    changed = docs[0].doc_id
    src[changed] = src[changed].replace("每 2000 小时", "每 2200 小时")
    first = reconcile(src, c)
    second = reconcile(src, c)
    consistent = c.get("/docs").json()["docs"] == {k: m.content_hash(v)[:12] for k, v in src.items()}
    res["reconcile"] = {"removed": removed, "changed": changed, "round1": first, "round2": second, "consistent": consistent}
    reconcile({d.doc_id: d.text for d in docs}, c)                     # 恢复

    # 7. 缓存探针
    probe = "HY-K110 的地脚螺栓紧固扭矩是多少？（探针）"
    t = time.perf_counter(); m.cache.embed([probe]); t_miss = time.perf_counter() - t
    t = time.perf_counter(); m.cache.embed([probe]); t_hit = time.perf_counter() - t
    res["cache_probe"] = {"miss_s": round(t_miss, 4), "hit_s": round(t_hit, 6)}

    # 8. 故障演练
    drill = {}
    cur = (STORE / "current.txt").read_text()
    (STORE / "current.txt").write_text("v9")
    m = fresh_app(); c = TestClient(m.app)
    drill["bad_pointer"] = {"health": c.get("/health").json()["status"], "search": c.post("/search", json={"q": q}).status_code}
    (STORE / "current.txt").write_text(cur)
    vec = STORE / "versions" / cur / "vectors.npy"
    backup = vec.read_bytes()
    a = np.load(vec)
    np.save(vec, a[: len(a) // 2])
    m = fresh_app(); c = TestClient(m.app)
    hj = c.get("/health").json()
    drill["truncated_vectors"] = {"health": hj["status"], "reason": hj.get("reason"),
                                  "search": c.post("/search", json={"q": q}).status_code,
                                  "rollback": c.post("/admin/rollback").json()}
    drill["after_rollback_search"] = c.post("/search", json={"q": q, "k": 3}).status_code
    vec.write_bytes(backup)
    c.post("/admin/switch", json={"version": cur})
    # 写到一半退出：只有 docs.json 换成了新内容，块数不变
    dj = STORE / "versions" / cur / "docs.json"
    backup_docs = dj.read_bytes()
    d = json.loads(backup_docs)
    first = next(iter(d))
    d[first]["hash"] = "0" * 64
    dj.write_text(json.dumps(d, ensure_ascii=False))
    m = fresh_app(); c = TestClient(m.app)
    hj = c.get("/health").json()
    drill["half_written_docs_json"] = {"health": hj["status"], "reason": hj.get("reason")}
    dj.write_bytes(backup_docs)
    cache_file = STORE / "embedding_cache.json"
    cache_file.write_text("{broken")
    m = fresh_app(); c = TestClient(m.app)
    hj = c.get("/health").json()
    drill["broken_cache"] = {"health": hj["status"], "cache_load_error": hj["cache"]["load_error"],
                             "search": c.post("/search", json={"q": q, "k": 3}).status_code}
    rb = c.post("/admin/rebuild").json()
    drill["rebuild_on_empty_cache"] = {k: rb[k] for k in ("n_chunks", "hits_delta", "misses_delta")}
    rb2 = c.post("/admin/rebuild").json()
    drill["rebuild_again"] = {k: rb2[k] for k in ("n_chunks", "hits_delta", "misses_delta")}
    res["drills"] = drill
    res["log_sample"] = m.LOG[:2]
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

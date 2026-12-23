"""权限变更的传播时延：Qdrant 载荷更新之后，多久以低权限身份查不到这篇文档。

集合：第 5 章扩展语料 10,080 篇（bge-small-zh-v1.5 向量，runs/expanded/vectors.npy，不加载模型），
载荷 tenant（取区域字段）、visibility、role，tenant 与 visibility、role 建 keyword 载荷索引。
低权限身份：华东租户的经销商账号（role=dealer）。查询条件与 prag.security.acl.visible 同一条「或」规则：
visibility=public，或（tenant 相同且 visibility=tenant），或（tenant 相同且 visibility=role 且 role 相同）。

每次试验：随机取一篇华东租户、visibility=tenant 的文档，以它自己的向量为查询向量（可见时排第一），
确认可见后把它收紧为 visibility=role、role=internal，记录从发出更新到低权限查询不再返回它的时间；
随后用 wait=true 恢复原值。两种写法交替进行：
  wait=true  —— set_payload 等写入应用完成才返回；记录返回耗时，以及返回后第一次查询是否已生效；
  wait=false —— set_payload 写入预写日志即返回；返回后连续查询，记录首次查不到的时刻与查询次数。
另测同一过滤条件下单次查询的往返耗时，作为轮询粒度的参照。

用法：python scripts/eval_acl_propagation.py --trials 200 --out runs/acl_propagation.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:16333"
NAME = "kb_aclprop"
USER = {"tenant": "华东", "role": "dealer"}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def summary(xs):
    return {"n": len(xs), "p50_ms": round(statistics.median(xs), 3), "p95_ms": round(pct(xs, 0.95), 3),
            "max_ms": round(max(xs), 3), "min_ms": round(min(xs), 3)}


def main() -> None:
    from qdrant_client import QdrantClient, models as qm

    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--out", default="runs/acl_propagation.json")
    args = ap.parse_args()
    meta = [json.loads(l) for l in (ROOT / "runs/expanded/meta.jsonl").open(encoding="utf-8")]
    X = np.load(ROOT / "runs/expanded/vectors.npy").astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    rng = random.Random(20261223)
    # 可见范围：通告公开，其余按租户内；规程中一成按角色（internal）
    payloads = []
    for m in meta:
        vis = "public" if m["kind"] == "notice" else ("role" if m["kind"] == "procedure" and rng.random() < 0.1
                                                      else "tenant")
        payloads.append({"doc_id": m["doc_id"], "tenant": m["region"], "visibility": vis,
                         "role": "internal" if vis == "role" else None})

    cl = QdrantClient(url=URL, timeout=60)
    if cl.collection_exists(NAME):
        cl.delete_collection(NAME)
    cl.create_collection(NAME, vectors_config=qm.VectorParams(size=X.shape[1], distance=qm.Distance.COSINE))
    for f in ("tenant", "visibility", "role"):
        cl.create_payload_index(NAME, f, field_schema=qm.PayloadSchemaType.KEYWORD)
    for i in range(0, len(meta), 1000):
        cl.upsert(NAME, points=[qm.PointStruct(id=j, vector=X[j].tolist(), payload=payloads[j])
                                for j in range(i, min(i + 1000, len(meta)))], wait=True)
    while cl.get_collection(NAME).status != qm.CollectionStatus.GREEN:
        time.sleep(0.5)

    flt = qm.Filter(should=[
        qm.FieldCondition(key="visibility", match=qm.MatchValue(value="public")),
        qm.Filter(must=[qm.FieldCondition(key="tenant", match=qm.MatchValue(value=USER["tenant"])),
                        qm.FieldCondition(key="visibility", match=qm.MatchValue(value="tenant"))]),
        qm.Filter(must=[qm.FieldCondition(key="tenant", match=qm.MatchValue(value=USER["tenant"])),
                        qm.FieldCondition(key="visibility", match=qm.MatchValue(value="role")),
                        qm.FieldCondition(key="role", match=qm.MatchValue(value=USER["role"]))]),
    ])

    def visible(j: int) -> bool:
        res = cl.query_points(NAME, query=X[j].tolist(), limit=5, query_filter=flt, with_payload=False)
        return any(p.id == j for p in res.points)

    pool = [j for j, p in enumerate(payloads) if p["tenant"] == USER["tenant"] and p["visibility"] == "tenant"]
    # 预热与查询往返
    rtt = []
    for j in rng.sample(pool, 220):
        t = time.perf_counter()
        visible(j)
        rtt.append((time.perf_counter() - t) * 1000)
    rtt = rtt[20:]

    rec = {"wait_true": {"ack": [], "first_query_ok": 0, "n": 0},
           "wait_false": {"ack": [], "effective": [], "polls": [], "first_query_ok": 0, "n": 0, "timeouts": 0}}
    tighten = {"visibility": "role", "role": "internal"}
    for t_i in range(args.trials * 2):
        mode = "wait_true" if t_i % 2 == 0 else "wait_false"
        j = rng.choice(pool)
        assert visible(j), "试验前文档应当可见"
        r = rec[mode]
        r["n"] += 1
        t0 = time.perf_counter()
        cl.set_payload(NAME, payload=tighten, points=[j], wait=(mode == "wait_true"))
        t1 = time.perf_counter()
        r["ack"].append((t1 - t0) * 1000)
        polls = 1
        ok_first = not visible(j)
        r["first_query_ok"] += ok_first
        if mode == "wait_false":
            ok = ok_first
            while not ok and time.perf_counter() - t0 < 5:
                polls += 1
                ok = not visible(j)
            t2 = time.perf_counter()
            if ok:
                r["effective"].append((t2 - t0) * 1000)
                r["polls"].append(polls)
            else:
                r["timeouts"] += 1
        cl.set_payload(NAME, payload={"visibility": "tenant", "role": None}, points=[j], wait=True)

    out = {"collection_points": len(meta), "trials_per_mode": args.trials, "user": USER,
           "query_rtt": summary(rtt),
           "wait_true": {"n": rec["wait_true"]["n"], "ack": summary(rec["wait_true"]["ack"]),
                         "first_query_after_ack_reflects": rec["wait_true"]["first_query_ok"]},
           "wait_false": {"n": rec["wait_false"]["n"], "ack": summary(rec["wait_false"]["ack"]),
                          "first_query_after_ack_reflects": rec["wait_false"]["first_query_ok"],
                          "effective_from_send": summary(rec["wait_false"]["effective"]),
                          "polls_max": max(rec["wait_false"]["polls"]), "timeouts_5s": rec["wait_false"]["timeouts"]},
           "loadavg_end": os.getloadavg()}
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    cl.delete_collection(NAME)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

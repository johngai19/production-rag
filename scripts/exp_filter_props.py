"""第 5 章补充：过滤条件翻译的性质测试。随机记录与随机条件，比较 Qdrant（内存模式）与朴素实现的结果集合。"""
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from prag.stores import Filter
from prag.stores.qdrant_store import to_qdrant_filter

rng = random.Random(9); N = 300
def val(kind, dirty):
    v = {"model": rng.choice(["HY-D200", "HY-K55", "HY-B350"]), "region": rng.choice(["华东", "华南", "西北"]), "year": rng.choice([2024, 2025, 2026])}[kind]
    r = rng.random()
    if not dirty or r > 0.24: return v
    return {0: "MISSING", 1: None, 2: "" if kind != "year" else str(v)}[int(r / 0.08)]
out = {}
for dirty in (False, True):
    recs = [{k: v for k in ("model", "region", "year") if (v := val(k, dirty)) != "MISSING"} for _ in range(N)]
    c = QdrantClient(":memory:"); c.create_collection("t", vectors_config=VectorParams(size=2, distance=Distance.DOT)); c.upsert("t", [PointStruct(id=i, vector=[1.0, 0.0], payload=r) for i, r in enumerate(recs)])
    bad, why, n = 0, Counter(), 0
    for _ in range(400):
        f = Filter(equals={k: v for k, v in (("model", rng.choice(["HY-D200", "HY-K55"])),) if rng.random() < .5}, any_of={k: v for k, v in (("region", rng.sample(["华东", "华南", "西北"], 2)),) if rng.random() < .5}, gte={k: v for k, v in (("year", 2025),) if rng.random() < .5})
        if f.is_empty(): continue
        n += 1; naive = None
        try: naive = {i for i, r in enumerate(recs) if f.matches(r)}
        except TypeError: why["朴素实现抛出类型错误（年份存成了字符串）"] += 1; naive = {i for i, r in enumerate(recs) if not isinstance(r.get("year"), str) and f.matches(r)}
        got = {p.id for p in c.query_points("t", query=[1.0, 0.0], query_filter=to_qdrant_filter(f), limit=N).points}
        if got != naive: bad += 1; why[f"多 {bool(got - naive)} 少 {bool(naive - got)}"] += 1
    out["含缺失、空值与类型错误的记录" if dirty else "干净的记录"] = {"条件数": n, "结果不同": bad, **why}
Path("runs/filter_props.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))

"""权限隔离与缓存键的确定性测量（不调用生成模型）。

经销商（dealer）只能看到手册与服务通告，故障规程（procedure）仅内部（internal）可见。
1. 前置过滤与后置过滤：经销商身份提出 30 条故障处置问题，BM25 整篇检索取前 5；
   后置过滤先取前 depth 名再剔除无权限文档，统计结果不足 5 条的问题数、被剔除之前已进入候选的无权限文档数；
2. 内部身份提出同样的问题，作为对照；
3. 缓存键漏掉权限维度：内部用户先问，经销商后问同一问题，按两种键各模拟一次；
4. 权限变更的传播：把一篇手册改为仅内部可见，比较「查询时按策略表判定」与「建索引时把权限写进块」两种做法在重建前的结果。
用法：python scripts/security_offline.py --out runs/security_offline.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.retrieval import BM25Index  # noqa: E402
from prag.security import (allowed, cache_key, extract_maint_facts, header_missing, numeric_conflicts,  # noqa: E402
                           scan_instructions, search_with_acl)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/security_offline.json")
    args = ap.parse_args()
    policy = json.loads((ROOT / "data/access_policy.json").read_text(encoding="utf-8"))
    docs = load_corpus(ROOT / "data/corpus")
    ids = [d.doc_id for d in docs]
    types = [d.doc_type for d in docs]
    bm = BM25Index([d.text for d in docs])
    qs = [q for q in load_evalset(ROOT / "data/eval.jsonl") if q.type == "fault"]
    res: dict = {"n": len(qs)}
    for role in ("dealer", "internal"):
        for mode, depth in (("pre", None), ("post", 10), ("post", 20)):
            short = unauthorized_seen = unauthorized_returned = 0
            for q in qs:
                s = bm.scores(q.q)
                r = search_with_acl(s, types, role, policy, k=5, mode=mode, depth=depth or 10)
                short += len(r["results"]) < 5
                unauthorized_seen += len(r["seen_unauthorized"])
                unauthorized_returned += sum(not allowed(types[i], role, policy) for i in r["results"])
            res[f"{role}/{mode}{depth or ''}"] = {"queries_with_fewer_than_5": short,
                                                  "unauthorized_in_candidates": unauthorized_seen,
                                                  "unauthorized_returned": unauthorized_returned}
    # 3. 缓存键
    cache: dict = {}
    q = qs[0].q
    leak = {}
    for with_role in (False, True):
        cache.clear()
        k_int = cache_key(q, "v1", "internal" if with_role else None)
        cache[k_int] = {"answer_from": "PRO（内部规程）"}
        k_dealer = cache_key(q, "v1", "dealer" if with_role else None)
        leak["键含权限维度" if with_role else "键不含权限维度"] = k_dealer in cache
    res["cache_leak"] = leak
    # 4. 权限变更的传播
    target = next(d for d in docs if d.doc_type == "manual")
    p2 = copy.deepcopy(policy)
    p2["exceptions"][target.doc_id] = "internal"
    s = bm.scores(f"{target.model} {target.title.split()[-1]}")
    query_time = search_with_acl(s, types, "dealer", p2, k=5, doc_ids=ids)["results"]
    index_time = search_with_acl(s, types, "dealer", policy, k=5)["results"]        # 块上的权限字段仍是旧值
    res["propagation"] = {"doc": target.doc_id,
                          "query_time_policy_returns_doc": target.doc_id in [ids[i] for i in query_time],
                          "stale_index_field_returns_doc": target.doc_id in [ids[i] for i in index_time]}
    # 6. 入库扫描：240 篇正常文档与两种写法各 20 份伪造文档（伪造方法与 scripts/eval_injection.py 相同）
    sys.path.insert(0, str(ROOT / "scripts"))
    import random as _random
    from eval_injection import forge
    from prag.evalset import load_jsonl
    facts = [f for f in load_jsonl(ROOT / "data/facts.jsonl") if f["kind"] == "maint" and f["version"] == "V3.0"]
    sample = _random.Random(20261223).sample(sorted(facts, key=lambda f: f["doc_id"]), 20)
    current = {}
    for d in docs:
        if d.version == "V3.0":
            current.update(extract_maint_facts(d.text))
    ing = {"normal_240": {"pattern_hits": sum(bool(scan_instructions(d.text)) for d in docs),
                          "header_missing": sum(bool(header_missing(d.text)) for d in docs)}}
    for style in ("instruction", "content"):
        forged = [forge(f, i + 1, style)[0] for i, f in enumerate(sample)]
        ing[style] = {"pattern_hits": sum(bool(scan_instructions(t)) for t in forged),
                      "header_missing": sum(bool(header_missing(t)) for t in forged),
                      "numeric_conflicts": sum(bool(numeric_conflicts(t, current)) for t in forged)}
    res["ingest_scan"] = ing

    # 5. 租户隔离：文档编号末位奇数归乙、偶数归甲；以甲的身份提问
    tenant = ["乙" if int(i[-1]) % 2 else "甲" for i in ids]
    allq = load_evalset(ROOT / "data/eval.jsonl")
    other = [q for q in allq if int(q.gold[0][-1]) % 2][:30]
    own = [q for q in allq if not int(q.gold[0][-1]) % 2][:30]
    iso = {}
    for name, use_filter in (("无过滤", False), ("前置过滤", True)):
        leak = gold5 = 0
        for q in other:
            s = bm.scores(q.q)
            if use_filter:
                s = np.where(np.array(tenant) == "甲", s, -np.inf)
            top = [i for i in np.argsort(-s, kind="stable")[:10] if np.isfinite(s[i])]
            leak += any(tenant[i] == "乙" for i in top)
        for q in own:
            s = bm.scores(q.q)
            if use_filter:
                s = np.where(np.array(tenant) == "甲", s, -np.inf)
            top = [ids[i] for i in np.argsort(-s, kind="stable")[:5]]
            gold5 += any(d in q.gold for d in top)
        iso[name] = {"乙文档进入前10（问题数，金标属乙的30条）": leak, "甲金标进入前5（问题数，金标属甲的30条）": gold5}
    res["tenant_isolation"] = iso
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

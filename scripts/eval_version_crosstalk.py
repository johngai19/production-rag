"""版本串扰回归：组装环节的版本一致性规则关闭与开启两侧，在同一批问题上对照。

同题异版：文档类型与标题相同、版本不同的文档（贯穿语料中手册 V2.1/V3.0 共 54 组、规程 V1.4/V1.5 共 24 组；
扩展语料中同一型号同一事项的 V2.1/V3.0/V3.1 三版）。每条问题的「应取版本」：问题中写了版本号就取它
（extract_by_rule），没写就取金标主题中生效日期最新的一版。

两套语料各跑一遍：
  A. 贯穿语料 240 篇，bge-m3 稠密（整篇成块，向量走 runs/emb_cache.sqlite），检索带型号过滤；
  B. 第 5 章扩展语料 10,080 篇，bge-small-zh-v1.5（runs/expanded/vectors.npy），问题按 eval_scale_tenant.py
     的同一种子改写为带系列后缀的型号，检索带型号过滤。
两套都不在检索时加版本过滤，版本一致性只交给组装环节，以便单独度量组装规则。

逐题统计：
  暴露面 —— 前 10 名候选中出现金标主题的两个及以上版本；
  规则关闭 —— 按名次取前 3 篇作证据；规则开启 —— 候选前 10 名按主题分组，组内有应取版本的只留应取版本，
  没有写版本时留生效日期最新的一版，再按名次取前 3 篇（被排除的文档编号与版本记入结果）；
  串扰 —— 证据中出现同题异版两篇及以上，或出现金标主题但版本与应取版本不符；
  错版首位 —— 证据中金标主题的第一篇不是应取版本。

用法：python scripts/eval_version_crosstalk.py --out runs/version_crosstalk.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.corpus.expand import VERSIONS  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.query.extract import extract_by_rule  # noqa: E402

MODEL_RE = re.compile(r"HY-[A-Z]\d+[A-M]?")
K_CAND, K_EVID = 10, 3


def assemble(cands: list[int], topic, version, effective, want: str | None):
    """版本一致性规则：按主题分组，组内有应取版本就只留它，没有写版本时留生效日期最新的一版。"""
    groups = defaultdict(list)
    for i in cands:
        groups[topic[i]].append(i)
    keep, excluded = set(), []
    for t, idx in groups.items():
        vers = {version[i] for i in idx}
        if len(vers) == 1:
            keep.update(idx)
            continue
        if want and want in vers:
            chosen = want
        else:
            chosen = max(vers, key=lambda v: max(effective[i] for i in idx if version[i] == v))
        for i in idx:
            (keep.add(i) if version[i] == chosen else excluded.append(i))
    return [i for i in cands if i in keep][:K_EVID], excluded


def judge(evid, gold_topic, need, topic, version):
    vers_by_topic = defaultdict(set)
    for i in evid:
        vers_by_topic[topic[i]].add(version[i])
    mixed = any(len(v) > 1 for v in vers_by_topic.values())
    wrong = any(topic[i] == gold_topic and version[i] != need for i in evid)
    first = next((i for i in evid if topic[i] == gold_topic), None)
    return {"crosstalk": mixed or wrong, "mixed": mixed, "wrong_version_in_evidence": wrong,
            "first_wrong": first is not None and version[first] != need, "gold_topic_missing": first is None}


def run(items, S, mask_fn, topic, version, effective, ids):
    agg = {"n": len(items), "exposure": 0}
    side = {s: {"crosstalk": 0, "mixed": 0, "wrong_version_in_evidence": 0, "first_wrong": 0,
                "gold_topic_missing": 0, "gold_doc_first": 0} for s in ("rule_off", "rule_on")}
    by_type = defaultdict(lambda: {"n": 0, "exposure": 0, "rule_off": 0, "rule_on": 0,
                                   "rule_off_first_wrong": 0, "rule_on_first_wrong": 0})
    examples, n_excluded = [], 0
    for j, it in enumerate(items):
        s = np.where(mask_fn(it), S[j], -np.inf)
        cands = [int(i) for i in np.argsort(-s, kind="stable")[:K_CAND] if np.isfinite(s[i])]
        gt = topic[it["gold"]]
        exposed = len({version[i] for i in cands if topic[i] == gt}) >= 2
        agg["exposure"] += exposed
        off = cands[:K_EVID]
        on, excl = assemble(cands, topic, version, effective, it["want"])
        n_excluded += len(excl)
        bt = by_type[it["type"]]
        bt["n"] += 1
        bt["exposure"] += exposed
        for name, evid in (("rule_off", off), ("rule_on", on)):
            r = judge(evid, gt, it["need"], topic, version)
            for k, v in r.items():
                side[name][k] += v
            side[name]["gold_doc_first"] += bool(evid) and evid[0] == it["gold"]
            bt[name] += r["crosstalk"]
            bt[name + "_first_wrong"] += r["first_wrong"]
        if exposed and len(examples) < 3 and it["type"] == "version":
            examples.append({"q": it["q"], "need": it["need"],
                             "rule_off": [(ids[i], version[i]) for i in off],
                             "rule_on": [(ids[i], version[i]) for i in on],
                             "excluded": [(ids[i], version[i]) for i in excl]})
    agg.update(side)
    agg["by_type"] = dict(by_type)
    agg["excluded_total"] = n_excluded
    agg["examples"] = examples
    return agg


def base_corpus(qs):
    from prag.embedding import BgeM3Embedder
    emb = BgeM3Embedder()
    docs = load_corpus(ROOT / "data/corpus")
    X = emb.dense([chunk_document(d, "whole")[0].embed_text for d in docs])
    Q = emb.dense([q.q for q in qs])
    ids = [d.doc_id for d in docs]
    pos = {d: i for i, d in enumerate(ids)}
    topic = [(d.doc_type, d.title) for d in docs]
    version = [d.version for d in docs]
    effective = [d.effective for d in docs]
    model = np.array([d.model for d in docs])
    items = []
    for q in qs:
        g = pos[q.gold[0]]
        want = extract_by_rule(q.q)["version"]
        peers = [i for i in range(len(docs)) if topic[i] == topic[g]]
        need = want or version[max(peers, key=lambda i: effective[i])]
        items.append({"q": q.q, "type": q.type, "gold": g, "want": want, "need": need,
                      "product": extract_by_rule(q.q)["product"]})
    bad = [it["q"] for it in items if version[it["gold"]] != it["need"]]
    S = Q @ X.T
    res = run(items, S, lambda it: model == it["product"], topic, version, effective, ids)
    res["gold_version_ne_need"] = bad
    res["no_filter_exposure"] = sum(
        len({version[int(i)] for i in np.argsort(-S[j], kind="stable")[:K_CAND] if topic[int(i)] == topic[it["gold"]]}) >= 2
        for j, it in enumerate(items))
    return res


def expanded_corpus(qs):
    from prag.embedding.st import EmbedConfig, STEmbedder
    meta = [json.loads(l) for l in (ROOT / "runs/expanded/meta.jsonl").open(encoding="utf-8")]
    X = np.load(ROOT / "runs/expanded/vectors.npy").astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    idx = {(m["base"], m["product"], m["version"]): i for i, m in enumerate(meta)}
    rng = random.Random(20261223)                     # 与 eval_scale_tenant.py 相同的改写
    suffixes = [""] + [chr(c) for c in range(ord("A"), ord("N"))]
    items = []
    for q in qs:
        base_model = MODEL_RE.search(q.q).group(0)
        model_s = base_model + rng.choice(suffixes[1:])
        ver = "V2.1" if q.type == "version" else "V3.1"
        g = idx.get((q.gold[0], model_s, ver))
        if g is None:
            continue
        qq = q.q.replace(base_model, model_s)
        items.append({"q": qq, "type": q.type, "gold": g, "want": extract_by_rule(qq)["version"], "need": ver,
                      "product": model_s})
    emb = STEmbedder(EmbedConfig("BAAI/bge-small-zh-v1.5"))
    Q = emb.encode_queries([it["q"] for it in items])
    ids = [m["doc_id"] for m in meta]
    topic = [(m["kind"], m["text"].split("\n", 1)[0]) for m in meta]
    version = [m["version"] for m in meta]
    effective = [VERSIONS[m["version"]] for m in meta]
    prod = np.array([m["product"] for m in meta])
    S = Q @ X.T
    return run(items, S, lambda it: prod == it["product"], topic, version, effective, ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/version_crosstalk.json")
    args = ap.parse_args()
    qs = load_evalset(ROOT / "data/eval.jsonl")
    out = {"k_candidates": K_CAND, "k_evidence": K_EVID}
    for name, fn in (("base_240_bge_m3", base_corpus), ("expanded_10080_bge_small", expanded_corpus)):
        out[name] = fn(qs)
        r = out[name]
        print(name, "n", r["n"], "暴露", r["exposure"], "关闭", {k: v for k, v in r["rule_off"].items()},
              "开启", {k: v for k, v in r["rule_on"].items()}, flush=True)
        print("  分类型", json.dumps(r["by_type"], ensure_ascii=False), flush=True)
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

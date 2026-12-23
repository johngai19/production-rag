"""规模与多租户（第 5 章的扩展语料，10,080 篇，bge-small-zh-v1.5 稠密向量）。

扩展语料的每篇基础文档派生 42 个变体：型号加系列后缀（无后缀与 A 至 M），版本 V2.1、V3.0、V3.1，
区域按轮转分为华东、华南、华北、西南。问题由日常集的 120 条改写：型号换成带后缀的系列型号（固定种子），
不带版本的问题以 V3.1（现行）变体为金标，「按 V2.1 版」的问题以 V2.1 变体为金标。

1. 规模：同样的问题在 240 篇基础语料与 10,080 篇扩展语料上的 R@1 与 MRR；
2. 元数据过滤：在扩展语料上逐项加型号过滤（规则抽取带后缀的型号）、版本过滤（「按 V2.1 版」的问题直接取 V2.1，
   等价于版本抽取无误；不带版本时取现行 V3.1）；
3. 内容口径：首位文档与金标正文相同（只差文档编号）、型号与版本相同即算对，与严格口径（文档编号相同）并排报告；
   首位错误按形态分类（同基础文档的其他系列或版本、正文相同的其他基础文档、其他）；
4. 多租户：以区域为租户。以甲租户身份提问金标属于其他租户的问题，统计无过滤时其他租户文档进入前 10 的问题数；
   前置过滤后为 0 的同时，统计本租户金标问题的前 5 命中。
用法：python scripts/eval_scale_tenant.py --out runs/scale_tenant.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_RE = re.compile(r"HY-[A-Z]\d+[A-M]?")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/scale_tenant.json")
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    meta = [json.loads(l) for l in (ROOT / "runs/expanded/meta.jsonl").open(encoding="utf-8")]
    X = np.load(ROOT / "runs/expanded/vectors.npy").astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    ids = [m["doc_id"] for m in meta]
    idx = {(m["base"], m["product"], m["version"]): i for i, m in enumerate(meta)}
    rng = random.Random(20261223)
    suffixes = [""] + [chr(c) for c in range(ord("A"), ord("N"))]
    qs = load_evalset(ROOT / "data/eval.jsonl")
    items = []
    for q in qs:
        base_model = MODEL_RE.search(q.q).group(0)
        sfx = rng.choice(suffixes[1:])
        model_s = base_model + sfx
        ver = "V2.1" if q.type == "version" else "V3.1"
        g = idx.get((q.gold[0], model_s, ver))
        if g is None:
            continue
        items.append({"q": q.q.replace(base_model, model_s), "q_base": q.q, "gold": g, "type": q.type,
                      "base_gold": q.gold[0], "model": model_s, "version": ver if q.type == "version" else None})
    Q = model.encode([it["q"] for it in items], normalize_embeddings=True, batch_size=32)
    res: dict = {"n_docs": len(meta), "n_queries": len(items)}

    # 1. 240 篇基础语料上的对照（同一模型，问题不带后缀）
    docs = load_corpus(ROOT / "data/corpus")
    B = model.encode([d.text for d in docs], normalize_embeddings=True, batch_size=32)
    Qb = model.encode([it["q_base"] for it in items], normalize_embeddings=True, batch_size=32)
    bids = [d.doc_id for d in docs]
    bver = {d.doc_id: d.version for d in docs}
    ranks = []
    for j, it in enumerate(items):
        order = [bids[i] for i in np.argsort(-(B @ Qb[j]), kind="stable")]
        ranks.append(first_gold_rank([d == it["base_gold"] for d in order]))
    res["base_240"] = summarize(ranks)

    # 2. 扩展语料：无过滤、型号过滤、型号加版本过滤
    prod = np.array([m["product"] for m in meta])
    vers = np.array([m["version"] for m in meta])
    out = {}
    def body_of(text):
        return re.sub(r"文档编号：\S+", "", text)

    for name in ("无过滤", "+型号过滤", "+型号与版本过滤"):
        ranks, by_type, content_ok, forms = [], {}, 0, {}
        for j, it in enumerate(items):
            s = X @ Q[j]
            mask = np.ones(len(meta), bool)
            if name != "无过滤":
                m = MODEL_RE.search(it["q"]).group(0)
                mask &= prod == m
            if name == "+型号与版本过滤":
                mask &= vers == (it["version"] or "V3.1")
            s = np.where(mask, s, -np.inf)
            order = np.argsort(-s, kind="stable")[:50]
            r = first_gold_rank([i == it["gold"] for i in order])
            ranks.append(r)
            by_type.setdefault(it["type"], []).append(r)
            # 内容口径：排在第一的文档与金标的正文相同（只差文档编号的派生孪生也算对），且型号、版本相同
            gold_body = body_of(meta[it["gold"]]["text"])
            top = order[0]
            same_body = (body_of(meta[top]["text"]) == gold_body and meta[top]["product"] == meta[it["gold"]]["product"]
                         and meta[top]["version"] == meta[it["gold"]]["version"])
            content_ok += same_body
            if top != it["gold"]:
                form = ("同基础文档的其他系列或版本" if meta[top]["base"] == it["base_gold"]
                        else "正文相同的其他基础文档" if same_body else "其他")
                forms[form] = forms.get(form, 0) + 1
        out[name] = {"all": summarize(ranks), "content_R@1": round(content_ok / len(items), 4), "top1_error_forms": forms,
                     **{t: summarize(v) for t, v in by_type.items()}}
        print(name, json.dumps(out[name]["all"]), flush=True)
    res["expanded"] = out
    # 首位错误的形态（无过滤时）
    forms = {"同基础文档的其他系列或版本": 0, "其他": 0}
    for j, it in enumerate(items):
        top = int(np.argmax(X @ Q[j]))
        if top != it["gold"]:
            forms["同基础文档的其他系列或版本" if meta[top]["base"] == it["base_gold"] else "其他"] += 1
    res["top1_error_forms_unfiltered"] = forms

    # 3. 多租户（区域为租户）
    region = np.array([m["region"] for m in meta])
    tenants = ["华东", "华南", "华北", "西南"]
    leak = {"无过滤": 0, "前置过滤": 0}
    own_hit = {"无过滤": 0, "前置过滤": 0}
    for j, it in enumerate(items):
        gold_t = meta[it["gold"]]["region"]
        user_t = tenants[(tenants.index(gold_t) + 1) % 4]          # 以另一个租户的身份提问
        s = X @ Q[j]
        top_nf = np.argsort(-s, kind="stable")[:10]
        leak["无过滤"] += any(region[i] != user_t for i in top_nf)
        sf = np.where(region == user_t, s, -np.inf)
        top_f = [i for i in np.argsort(-sf, kind="stable")[:10] if np.isfinite(sf[i])]
        leak["前置过滤"] += any(region[i] != user_t for i in top_f)
        # 本租户：以金标所属租户的身份提问
        own_nf = np.argsort(-s, kind="stable")[:5]
        own_f = np.argsort(-np.where(region == gold_t, s, -np.inf), kind="stable")[:5]
        own_hit["无过滤"] += it["gold"] in own_nf
        own_hit["前置过滤"] += it["gold"] in own_f
    res["tenant"] = {"n": len(items), "他租户文档进入前10（以非金标租户身份）": leak,
                     "金标进入前5（以金标租户身份）": own_hit}
    print(json.dumps(res["tenant"], ensure_ascii=False), flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

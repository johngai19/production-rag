"""查询处理对照（贯穿语料，整篇成块，120 条问题，生成模型为本地 LFM3-1.7B）。

1. 基线：稠密（bge-m3）与稀疏（bge-m3 词项权重）单路；
2. 生成类：改写、多查询扩展、HyDE，均与原问题一路做 RRF 融合（原问题结果始终保留）；
   另在规则构造的口语版本评估集上测改写与扩展；
3. 结构化：规则抽取＋模型抽取（文档类型），校验后转为过滤条件；版本已知时的过滤作为上限对照；
4. 抽取的可靠性：模型抽取字段与规则抽取的一致率、模型凭空补出版本号的次数；
5. 复合问题：20 条「两个型号分别是多少」的问题，单查询与分解后交错合并的成套到位率。

生成结果缓存在 runs/llm_cache.json，重跑时不重复调用模型。
用法：PRAG_LLM_BASE_URL=http://localhost:11434/v1 python scripts/eval_query.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.llm import LLM  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402
from prag.query import (expand, extract_by_llm, extract_by_rule, hyde, rewrite, validate, build_filter,  # noqa: E402
                        decompose, merge_interleave, keeps_identifiers)
from prag.query.generative import REWRITE_PROMPT  # noqa: E402
from prag.retrieval.fusion import rrf, ranked  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "runs/llm_cache.json"


class CachedLLM:
    def __init__(self):
        self.llm = LLM()
        self.cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        self.calls = 0

    def __call__(self, prompt: str, system: str | None = None) -> str:
        key = prompt if system is None else f"{system}\x00{prompt}"   # 不带系统提示的调用沿用旧键
        if key not in self.cache:
            self.cache[key] = self.llm(prompt, system=system)
            self.calls += 1
            if self.calls % 20 == 0:
                self.save()
                print("llm calls", self.calls, flush=True)
        return self.cache[key]

    def save(self):
        """先读盘再合并写入：多个实验进程共用同一份缓存时不互相覆盖。"""
        disk = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        disk.update(self.cache)
        self.cache = disk
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(disk, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE)


def colloquial(q: str) -> str:
    return (q.replace("周期是多少", "多久做一次").replace("紧固扭矩应为多少", "要拧多紧")
            .replace("应如何处理", "怎么办").replace("按 V2.1 版手册，", "V2.1 那版手册里，"))


def main() -> None:
    docs = load_corpus(ROOT / "data/corpus")
    meta = {d.doc_id: d for d in docs}
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    ids = [c.doc_id for c in chunks]
    qs = load_evalset(ROOT / "data/eval.jsonl")
    emb = BgeM3Embedder()
    dv, dsp = emb.encode([c.embed_text for c in chunks])
    llm = CachedLLM()
    catalog = {d.model for d in docs}

    def dense(text, allow=None):
        v = emb.dense([text])[0]
        sc = dict(zip(ids, (dv @ v).tolist()))
        if allow is not None:
            sc = {d: s for d, s in sc.items() if d in allow}
        return ranked(sc)

    def sparse(text, allow=None):
        _, sp = emb.encode([text])
        sc = {i: sum(w * d.get(t, 0.0) for t, w in sp[0].items()) for i, d in zip(ids, dsp)}
        if allow is not None:
            sc = {d: s for d, s in sc.items() if d in allow}
        return ranked(sc)

    def metrics(rankings, questions):
        rs = [first_gold_rank([d in q.gold for d in r]) for r, q in zip(rankings, questions)]
        out = {"all": summarize(rs)}
        g = defaultdict(list)
        for r, q in zip(rs, questions):
            g[q.type].append(r)
        out.update({t: summarize(v) for t, v in g.items()})
        return out

    def allow_for(cond):
        return {d.doc_id for d in docs if all(getattr(d, {"model": "model", "version": "version", "doc_type": "doc_type"}[k]) == v
                                              for k, v in cond.items())}

    result: dict = {}
    result["baseline"] = {"dense": metrics([dense(q.q) for q in qs], qs),
                          "sparse": metrics([sparse(q.q) for q in qs], qs)}
    print("baseline", json.dumps({k: v["all"] for k, v in result["baseline"].items()}), flush=True)

    # 2. 生成类：在 40 条分层子集上进行（本地 CPU 上的生成调用较慢；改写另在全部 120 条上测）
    sub = [q for t in ("fact", "fault", "version") for q in [x for x in qs if x.type == t][:{"fact": 20, "fault": 10, "version": 10}[t]]]
    gen = {}
    full_rw = []
    for q in qs:
        r = rewrite(q.q, llm)
        full_rw.append(ranked(rrf([dense(q.q), dense(r)])) if r else dense(q.q))
    result["rewrite_full120"] = {"基线": metrics([dense(q.q) for q in qs], qs), "改写": metrics(full_rw, qs)}
    print("rewrite120", json.dumps({k: v["all"] for k, v in result["rewrite_full120"].items()}), flush=True)
    qs_all, qs = qs, sub
    for set_name, texts in [("原始", [q.q for q in qs]), ("口语", [colloquial(q.q) for q in qs])]:
        base = [dense(t) for t in texts]
        rw, rw_dropped, rws = [], 0, []
        for t, b in zip(texts, base):
            r = rewrite(t, llm)
            rws.append(r)
            if r is None:
                rw_dropped += 1
                rw.append(b)
            else:
                rw.append(ranked(rrf([b, dense(r)])))
        gen[set_name] = {"基线": metrics(base, qs), "改写": metrics(rw, qs), "改写_丢弃数": rw_dropped}
        if set_name == "原始":  # 扩展只在原始问题上测（本地 CPU 上的生成调用耗时较长）
            ex, n_exp = [], []
            for t, b in zip(texts, base):
                e = expand(t, llm)
                n_exp.append(len(e))
                ex.append(ranked(rrf([b] + [dense(x) for x in e])))
            gen[set_name].update({"扩展": metrics(ex, qs), "扩展_平均条数": round(sum(n_exp) / len(n_exp), 2)})
        if set_name == "原始":
            hy = [ranked(rrf([b, dense(hyde(t, llm))])) for t, b in zip(texts, base)]
            gen[set_name]["HyDE"] = metrics(hy, qs)
            gen[set_name]["改写样例"] = [(t, r) for t, r in zip(texts, rws)][:6]
        print("gen", set_name, json.dumps({k: (v["all"] if isinstance(v, dict) and "all" in v else v)
                                           for k, v in gen[set_name].items() if k != "改写样例"}, ensure_ascii=False), flush=True)
        llm.save()
    result["generative"] = gen
    result["subset"] = {"n": len(qs), "types": dict(Counter(q.type for q in qs))}
    result["hyde_samples"] = [(q.q, hyde(q.q, llm)) for q in qs[:3]]

    # 3. 结构化
    struct = {"rule_only": [], "rule+llm": [], "oracle_version": []}
    llm_stats = Counter()
    for q in qs:
        rf = extract_by_rule(q.q)
        lf = extract_by_llm(q.q, llm)
        llm_stats["product_agree"] += lf.get("product") == rf["product"]
        llm_stats["type_agree"] += lf.get("type") == rf["type"]
        if lf.get("version") and lf.get("version") not in q.q:
            llm_stats["version_invented"] += 1
        vf = validate(lf, catalog, q.q)
        merged = {k: rf[k] or vf.get(k) for k in rf}
        for name, fields in [("rule_only", rf), ("rule+llm", merged)]:
            cond = build_filter(fields)
            allow = allow_for(cond) if cond else None
            r = sparse(q.q, allow) if (fields.get("version") or re.search(r"E[KBD]\d\d", q.q)) else dense(q.q, allow)
            if allow is not None and not r:
                r = dense(q.q)  # 过滤后为空：降级为不带业务条件检索
            struct[name].append(r)
        gold_ver = meta[q.gold[0]].version
        struct["oracle_version"].append(dense(q.q, {d.doc_id for d in docs if d.version == gold_ver or d.doc_type != meta[q.gold[0]].doc_type}))
    result["structured"] = {k: metrics(v, qs) for k, v in struct.items()}
    result["llm_extract"] = dict(llm_stats)
    print("structured", json.dumps({k: v["all"] for k, v in result["structured"].items()}), dict(llm_stats), flush=True)
    llm.save()

    # 5. 复合问题
    rng = random.Random(3)
    man = [d for d in docs if d.doc_type == "manual" and d.version == "V3.0"]
    by_item = defaultdict(list)
    for d in man:
        by_item[d.title.split()[-1]].append(d)
    comp = []
    for _ in range(10):
        item = rng.choice(sorted(by_item))
        a, b = rng.sample(by_item[item], 2)
        comp.append((f"{a.model} 与 {b.model} 的{item}周期分别是多少？", {a.doc_id, b.doc_id}))
    both = {"单查询": [], "分解": []}
    n_dec_ok = 0
    for text, gold in comp:
        single = dense(text)
        subs = decompose(text, llm)
        n_dec_ok += len(subs) == 2
        dec = merge_interleave([dense(s) for s in subs], 10) if len(subs) > 1 else single
        for name, r in (("单查询", single), ("分解", dec)):
            both[name].append({k: gold <= set(r[:k]) for k in (2, 5, 10)})
    result["compound"] = {name: {f"both@{k}": sum(x[k] for x in v) / len(v) for k in (2, 5, 10)} for name, v in both.items()}
    result["compound"]["分解成功数"] = n_dec_ok
    result["compound"]["样例"] = [(t, sorted(g)) for t, g in comp[:2]]
    print("compound", json.dumps(result["compound"], ensure_ascii=False), flush=True)
    llm.save()
    (ROOT / "runs/query.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""第 6 章 E08 的 BM25 部分：噪声与口语化查询子集上的分词复测（无需嵌入模型）。

变换与 hybrid_extensions.py 的 make_noisy 相同：同义口语替换、homophone
混入、标识符格式噪声。比较字级、jieba、jieba 加词典三路在干净集与
三个噪声子集上的 R@1 与 MRR。
用法：python noisy_bm25.py --corpus corpus --eval eval.jsonl \
        --out runs/noisy-bm25.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

DOMAIN_WORDS = ["油气分离滤芯", "空气滤芯", "润滑油", "冷却液", "皮带张紧",
                "绝缘电阻", "地脚螺栓", "端盖螺栓", "联轴器螺栓", "法兰螺栓",
                "排气温度", "启动电流", "振动值", "油压", "通讯中断",
                "压力带", "储气罐", "终端电阻", "屏蔽层", "肥皂水检漏"]


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def rank_from_scores(scores, doc_ids):
    return [doc_ids[i] for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")]


def r1_mrr(ranked, gold):
    gs = set(gold)
    return (1.0 if ranked and ranked[0] in gs else 0.0,
            next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gs), 0.0))


SYNONYMS = [("应如何处理", "怎么办"), ("如何处理", "怎么处理"),
            ("更换周期", "多久换一次"), ("的周期是多少", "多久一次"),
            ("是多少", "是多少啊"), ("检查", "看一下"), ("故障", "毛病")]
HOMOPHONES = {"期": "其", "检": "捡", "测": "侧", "压": "押", "漏": "陋", "值": "直"}


def make_noisy(q, kind):
    if kind == "synonym":
        out = q
        for a, b in SYNONYMS:
            out = out.replace(a, b)
        return out
    if kind == "typo":
        out, n = [], 0
        for ch in q:
            if ch in HOMOPHONES and n < 2:
                out.append(HOMOPHONES[ch]); n += 1
            else:
                out.append(ch)
        return "".join(out)
    if kind == "id_noise":
        out = re.sub(r"(HY-[A-Z])(\d)", r"\1 \2", q)
        out = out.replace("-", "")
        out = re.sub(r"V(\d)\.(\d) 版", r"v\1\2版", out)
        out = re.sub(r"V(\d)\.(\d)", r"\1.\2版", out)
        return out
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/noisy-bm25.json")
    args = ap.parse_args()

    import jieba
    from rank_bm25 import BM25Okapi

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]

    tok_dict = jieba.Tokenizer()
    for w in DOMAIN_WORDS:
        tok_dict.add_word(w)

    def tok_char(s):
        return re.findall(r"[a-zA-Z0-9]+|[一-鿿]", s.lower())

    def tok_jieba(s):
        return [t for t in jieba.lcut(s.lower()) if t.strip()]

    def tok_dict_fn(s):
        return [t for t in tok_dict.lcut(s.lower()) if t.strip()]

    tokenizers = {"char": tok_char, "jieba": tok_jieba, "jieba_dict": tok_dict_fn}
    bm25s = {name: BM25Okapi([tok(t) for t in texts], k1=1.5, b=0.75)
             for name, tok in tokenizers.items()}

    def evaluate(queries):
        out = {}
        for name, tok in tokenizers.items():
            per = {"all": [], "fact": [], "fault": [], "version": []}
            for typ, q, gold in queries:
                r = rank_from_scores(bm25s[name].get_scores(tok(q)), doc_ids)
                pair = r1_mrr(r, gold)
                per["all"].append(pair)
                per[typ].append(pair)
            out[name] = {s: {"R@1": round(float(np.mean([p[0] for p in v])), 4),
                             "MRR": round(float(np.mean([p[1] for p in v])), 4),
                             "n": len(v)} for s, v in per.items()}
        return out

    results = {"clean": evaluate([(e["type"], e["q"], e["gold"]) for e in evals])}
    for kind in ("synonym", "typo", "id_noise"):
        qs = [(e["type"], make_noisy(e["q"], kind), e["gold"]) for e in evals]
        results[kind] = evaluate(qs)
        results[kind]["changed_queries"] = sum(
            1 for e in evals if make_noisy(e["q"], kind) != e["q"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

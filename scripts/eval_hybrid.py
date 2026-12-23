"""稀疏检索与混合检索对照（贯穿语料，整篇成块，120 条问题）。

1. 三条单路：bge-m3 稠密、BM25（jieba，强标识符整体保留）、bge-m3 稀疏词项权重；
2. BM25 参数网格（k1 × b）与分词方式对照；
3. 并列：前十名中出现同分文档的问题占比，以及随机打乱并列顺序时 R@1 的摆动范围；
4. 融合：RRF 的 k 扫描、最小最大归一化加权融合的权重扫描；
5. 噪声子集：同义口语、同音字、标识符格式噪声；
6. 现行版本问题：54 个双版本组，BM25 与稠密的首位命中，以及版本加成与只保留最新版两种处理。

用法：python scripts/eval_hybrid.py --out runs/hybrid.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402
from prag.retrieval.fusion import rrf, weighted, ranked  # noqa: E402
from prag.retrieval.tokenize import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOMAIN_TERMS = ["润滑油更换", "油气分离滤芯", "空气滤芯清洁", "冷却液更换", "皮带张紧检查", "绝缘电阻复测",
                "地脚螺栓", "端盖螺栓", "联轴器螺栓", "法兰螺栓", "紧固扭矩", "排气温度", "启动电流", "振动值",
                "油压", "压力带", "储气罐", "终端电阻", "绝缘电阻", "空载试运行"]


def char_tok(t):
    return [x.lower() for x in re.findall(r"[A-Za-z0-9.\-]+|[一-鿿]", t)]


def plain_jieba(t):
    return [x.lower() for x in jieba.lcut(t) if x.strip() and not re.fullmatch(r"\W+", x)]


def ranks_for(score_maps, qs):
    out = []
    for q, sc in zip(qs, score_maps):
        order = ranked(sc)
        out.append(first_gold_rank([d in q.gold for d in order]))
    return out


def by_type(ranks, qs):
    res = {"all": summarize(ranks)}
    g = defaultdict(list)
    for r, q in zip(ranks, qs):
        g[q.type].append(r)
    for t, v in g.items():
        res[t] = summarize(v)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/hybrid.json")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    ids = [c.doc_id for c in chunks]
    texts = [c.embed_text for c in chunks]
    qs = load_evalset(ROOT / "data/eval.jsonl")
    emb = BgeM3Embedder()
    dv, dsp = emb.encode(texts)
    qv, qsp = emb.encode([q.q for q in qs])
    result: dict = {}

    def dense_scores(qvec):
        return dict(zip(ids, (dv @ qvec).tolist()))

    def sparse_scores(qw):
        return {i: sum(w * d.get(t, 0.0) for t, w in qw.items()) for i, d in zip(ids, dsp)}

    def bm25_scores(index, tok, query):
        return dict(zip(ids, index.get_scores(tok(query)).tolist()))

    bm = BM25Okapi([tokenize(t) for t in texts], k1=1.5, b=0.75)
    S = {
        "dense": [dense_scores(qv[i]) for i in range(len(qs))],
        "bm25": [bm25_scores(bm, tokenize, q.q) for q in qs],
        "sparse": [sparse_scores(qsp[i]) for i in range(len(qs))],
    }
    result["single"] = {k: by_type(ranks_for(v, qs), qs) for k, v in S.items()}
    for k, v in result["single"].items():
        print("single", k, json.dumps(v, ensure_ascii=False), flush=True)
    # 首位错误按类型
    result["top1_errors"] = {k: dict(Counter(q.type for q, r in zip(qs, ranks_for(v, qs)) if r != 1)) for k, v in S.items()}

    # 2. BM25 参数网格与分词
    grid = {}
    for k1 in (0.9, 1.2, 1.5, 1.8, 2.0):
        for b in (0.3, 0.5, 0.75, 0.9, 1.0):
            idx = BM25Okapi([tokenize(t) for t in texts], k1=k1, b=b)
            r = ranks_for([bm25_scores(idx, tokenize, q.q) for q in qs], qs)
            grid[f"k1={k1},b={b}"] = summarize(r)["R@1"]
    result["bm25_grid_distinct_R1"] = sorted(set(grid.values()))
    result["bm25_grid"] = grid
    lens = [len(tokenize(t)) for t in texts]
    tf = Counter()
    for t in texts:
        tf.update(Counter(tokenize(t)).values())
    result["doc_len_tokens"] = {"min": min(lens), "median": statistics.median(lens), "max": max(lens)}
    result["tf_hist"] = {k: tf[k] for k in sorted(tf)[:6]}
    # 复合词完整率：默认 jieba 与加了领域词典的独立分词器分别统计（不修改全局词典，
    # jieba.del_word 会把词频置零，连自带词典中的词也会被强制拆开）
    dict_tok = jieba.Tokenizer()
    for w in DOMAIN_TERMS:
        dict_tok.add_word(w)
    occ = {w: sum(t.count(w) for t in texts) for w in DOMAIN_TERMS}
    whole_default = {w: sum(jieba.lcut(t).count(w) for t in texts) for w in DOMAIN_TERMS}
    whole_dict = {w: sum(dict_tok.lcut(t).count(w) for t in texts) for w in DOMAIN_TERMS}
    result["compound_integrity"] = {"occurrences": sum(occ.values()), "kept_whole_default": sum(whole_default.values()),
                                    "kept_whole_dict": sum(whole_dict.values()),
                                    "per_term": {w: [occ[w], whole_default[w], whole_dict[w]] for w in DOMAIN_TERMS}}

    def dict_strong_tok(t):
        from prag.retrieval.tokenize import _STRONG, _PUNCT
        toks, pos = [], 0
        for m in _STRONG.finditer(t):
            toks += [x for x in dict_tok.lcut_for_search(t[pos:m.start()]) if not _PUNCT.match(x)]
            toks.append(m.group(0))
            pos = m.end()
        toks += [x for x in dict_tok.lcut_for_search(t[pos:]) if not _PUNCT.match(x)]
        return [x.lower() for x in toks]

    tok_results = {}
    for name, tok in [("字级", char_tok), ("jieba 默认", plain_jieba), ("jieba+强标识符保留", tokenize),
                      ("jieba+强标识符+领域词典", dict_strong_tok)]:
        idx = BM25Okapi([tok(t) for t in texts])
        tok_results[name] = by_type(ranks_for([bm25_scores(idx, tok, q.q) for q in qs], qs), qs)
    result["tokenizers"] = tok_results
    print("tokenizers", json.dumps({k: v["all"] for k, v in tok_results.items()}, ensure_ascii=False), flush=True)
    print("integrity", result["compound_integrity"]["occurrences"], result["compound_integrity"]["kept_whole_default"],
          result["compound_integrity"]["kept_whole_dict"], flush=True)
    # bge-m3 稀疏输出的非零词元数
    nz = sorted(len(d) for d in dsp)
    result["sparse_nonzero"] = {"min": nz[0], "median": statistics.median(nz), "max": nz[-1]}
    # rank-bm25（Okapi）的 IDF
    import math
    toksets = [set(tokenize(t)) for t in texts]
    N = len(texts)
    result["okapi_idf"] = {w: round(math.log((N - n + 0.5) / (n + 0.5)), 3) for w in
                           ("ek04", "过滤器", "hy-b350", "螺栓", "v2.1", "空压机", "周期")
                           for n in [sum(w in s for s in toksets)]}
    print("nonzero", result["sparse_nonzero"], "okapi idf", result["okapi_idf"], flush=True)

    # 3. 并列
    def tie_rate(maps):
        n = 0
        for sc in maps:
            top = sorted(sc.values(), reverse=True)[:10]
            n += len(top) != len(set(round(x, 6) for x in top))
        return n / len(maps)
    result["tie_rate"] = {k: round(tie_rate(v), 4) for k, v in S.items()}
    swings = {}
    for k, v in S.items():
        vals = []
        for seed in range(20):
            rng = random.Random(seed)
            perm = {d: rng.random() for d in ids}
            rs = []
            for q, sc in zip(qs, v):
                order = sorted(sc, key=lambda d: (-round(sc[d], 6), perm[d]))
                rs.append(first_gold_rank([d in q.gold for d in order]))
            vals.append(summarize(rs)["R@1"])
        swings[k] = [min(vals), max(vals)]
    result["tie_swing_R1"] = swings
    print("ties", result["tie_rate"], swings, flush=True)

    # 4. 融合
    R = {k: [ranked(sc) for sc in v] for k, v in S.items()}
    result["rrf"] = {}
    for kk in (1, 5, 10, 20, 60, 100):
        for pair in (("dense", "bm25"), ("dense", "sparse"), ("sparse", "bm25")):
            maps = [rrf([R[pair[0]][i], R[pair[1]][i]], kk) for i in range(len(qs))]
            result["rrf"][f"{pair[0]}+{pair[1]} k={kk}"] = summarize(ranks_for(maps, qs))
    result["weighted"] = {}
    for pair in (("dense", "bm25"), ("dense", "sparse")):
        for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0):
            maps = [weighted(S[pair[0]][i], S[pair[1]][i], w) for i in range(len(qs))]
            result["weighted"][f"{pair[0]}+{pair[1]} w={w}"] = summarize(ranks_for(maps, qs))
    print("fusion", json.dumps({k: v["MRR"] for k, v in result["weighted"].items()}, ensure_ascii=False), flush=True)
    # Q063 的名次对位
    i63 = next(i for i, q in enumerate(qs) if q.qid == "Q063")
    result["Q063"] = {k: R[k][i63][:3] for k in R}

    # 5. 噪声子集
    def noisy(q, kind):
        s = q.q
        if kind == "同义口语":
            s = s.replace("应如何处理", "怎么办").replace("周期是多少", "多久做一次").replace("应为多少", "要拧多大")
        elif kind == "同音字":
            s = s.replace("周期", "周其").replace("扭矩", "纽矩").replace("处理", "处里")
        elif kind == "标识符格式":
            s = re.sub(r"HY-([A-Z]\d+)", r"HY\1", s).replace("V2.1 版", "2.1版")
        return s
    noise = {}
    for kind in ("干净", "同义口语", "同音字", "标识符格式"):
        qtexts = [noisy(q, kind) for q in qs]
        qv2, qsp2 = emb.encode(qtexts)
        noise[kind] = {
            "dense": summarize(ranks_for([dense_scores(qv2[i]) for i in range(len(qs))], qs))["R@1"],
            "bm25": summarize(ranks_for([bm25_scores(bm, tokenize, t) for t in qtexts], qs))["R@1"],
            "sparse": summarize(ranks_for([sparse_scores(qsp2[i]) for i in range(len(qs))], qs))["R@1"],
        }
    result["noise"] = noise
    print("noise", noise, flush=True)

    # 6. 现行版本问题
    man = [d for d in docs if d.doc_type == "manual" and d.version == "V3.0"]
    cur_q = [(f"{d.model} 的{d.title.split()[-1]}现行版本周期是多少？", d.doc_id, d.supersedes) for d in man]
    meta = {d.doc_id: d for d in docs}
    ver_rank = {"V2.1": 0, "V3.0": 1}
    cur = {}
    for name in ("bm25", "dense"):
        qtexts = [q for q, _, _ in cur_q]
        if name == "bm25":
            maps = [bm25_scores(bm, tokenize, t) for t in qtexts]
        else:
            vv = emb.dense(qtexts)
            maps = [dense_scores(vv[i]) for i in range(len(qtexts))]
        for mode in ("原始", "版本加成 10%", "只保留最新版"):
            hits = []
            for sc, (_, gold, _) in zip(maps, cur_q):
                if mode == "版本加成 10%":
                    top = max(sc.values())
                    sc = {d: s + 0.1 * abs(top) * ver_rank.get(meta[d].version, 0) if meta[d].doc_type == "manual" else s
                          for d, s in sc.items()}
                elif mode == "只保留最新版":
                    sc = {d: s for d, s in sc.items() if meta[d].superseded_by is None}
                hits.append(ranked(sc)[0] == gold)
            cur[f"{name}/{mode}"] = round(sum(hits) / len(hits), 4)
    pair_scores = bm25_scores(bm, tokenize, cur_q[0][0])
    result["current_version"] = {"n": len(cur_q), **cur,
                                 "example": {cur_q[0][1]: round(pair_scores[cur_q[0][1]], 4),
                                             cur_q[0][2]: round(pair_scores[cur_q[0][2]], 4), "q": cur_q[0][0]}}
    print("current", json.dumps(result["current_version"], ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

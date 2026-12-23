"""召回漂移走查：两个索引版本在同一批问题上配对比较，再按主题构成拆分。

构造：旧索引是 240 篇贯穿语料；新索引在旧索引上加入一批新文档——HY-K 产品线新增 A 至 M 共 13 个系列型号，
每篇 K 线基础文档派生一篇系列文档（取第 5 章扩展语料中对应的变体，版本与基础文档相同，规程取 V3.0），
共 80 × 13 = 1,040 篇。评估集与金标不变（120 条，金标仍是无后缀型号的文档）。
嵌入用 bge-small-zh-v1.5（与扩展语料的向量同一配置，走 runs/emb_cache.sqlite），整篇成块，文档级排序。

走查三步：
  1. 确认：按问题类别算新旧索引的 MRR，配对 bootstrap 给差值的 95% 区间；另在受影响最重的一组里
     按 10、20、30 条随机抽样，演示样本量对区间的影响；
  2. 拆分：按金标主题是否有新增文档（K 线与 B、D 线）分组，看下降集中在哪一组；首位错误按形态分类；
  3. 处置验证：新索引加型号精确过滤（extract_by_rule 抽取的型号与文档型号相等）后重算。

用法：python scripts/eval_drift_walk.py --out runs/drift_walk.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.corpus.expand import VERSIONS  # noqa: E402
from prag.embedding.st import EmbedConfig, STEmbedder  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize  # noqa: E402
from prag.metrics.stats import paired_bootstrap  # noqa: E402
from prag.query.extract import extract_by_rule  # noqa: E402

NEW_LINE = "HY-K"


def rr(r):
    return 1.0 / r if r else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/drift_walk.json")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    qs = load_evalset(ROOT / "data/eval.jsonl")
    emb = STEmbedder(EmbedConfig("BAAI/bge-small-zh-v1.5"))
    B = emb.encode_documents([d.text for d in docs])
    Q = emb.encode_queries([q.q for q in qs])
    base_ids = [d.doc_id for d in docs]
    base_model = {d.doc_id: d.model for d in docs}
    base_ver = {d.doc_id: d.version for d in docs}

    meta = [json.loads(l) for l in (ROOT / "runs/expanded/meta.jsonl").open(encoding="utf-8")]
    X = np.load(ROOT / "runs/expanded/vectors.npy").astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    new_rows = []
    for i, m in enumerate(meta):
        bm = base_model[m["base"]]
        if not bm.startswith(NEW_LINE) or m["product"] == bm:
            continue
        want = base_ver[m["base"]] if base_ver[m["base"]] in VERSIONS else "V3.0"
        if m["version"] == want:
            new_rows.append(i)
    N = np.vstack([B, X[new_rows]])
    ids_new = base_ids + [meta[i]["doc_id"] for i in new_rows]
    model_new = np.array([base_model[b] for b in base_ids] + [meta[i]["product"] for i in new_rows])
    origin = base_ids + [meta[i]["base"] for i in new_rows]       # 新文档派生自哪篇基础文档

    def ranks(M, ids, mask_fn=None):
        out, tops = [], []
        S = Q @ M.T
        for j, q in enumerate(qs):
            s = S[j] if mask_fn is None else np.where(mask_fn(q), S[j], -np.inf)
            order = np.argsort(-s, kind="stable")
            out.append(first_gold_rank([ids[i] in q.gold for i in order]))
            tops.append(int(order[0]))
        return out, tops

    r_old, _ = ranks(B, base_ids)
    r_new, top_new = ranks(N, ids_new)
    r_fix, _ = ranks(N, ids_new, lambda q: model_new == extract_by_rule(q.q)["product"])
    res: dict = {"n_old_docs": len(base_ids), "n_new_docs_added": len(new_rows), "n_questions": len(qs)}

    def compare(sel, label):
        a = [rr(r_new[j]) for j in sel]
        b = [rr(r_old[j]) for j in sel]
        res.setdefault("compare", {})[label] = {
            "n": len(sel), "old": summarize([r_old[j] for j in sel]), "new": summarize([r_new[j] for j in sel]),
            "fixed": summarize([r_fix[j] for j in sel]), "new_minus_old": paired_bootstrap(a, b)}
        c = res["compare"][label]
        print(label, c["n"], c["old"]["MRR"], "->", c["new"]["MRR"], c["new_minus_old"], "处置后", c["fixed"]["MRR"],
              flush=True)

    allj = list(range(len(qs)))
    compare(allj, "全部")
    for t in ("fact", "version", "fault"):
        compare([j for j in allj if qs[j].type == t], f"类别 {t}")
    is_new_topic = [base_model[qs[j].gold[0]].startswith(NEW_LINE) for j in allj]
    compare([j for j in allj if is_new_topic[j]], "新增文档主题（K 线）")
    compare([j for j in allj if not is_new_topic[j]], "未变主题（B、D 线）")
    for t in ("fact", "version", "fault"):
        compare([j for j in allj if is_new_topic[j] and qs[j].type == t], f"K 线 {t}")

    # 抽样量对区间的影响：在 K 线问题中随机抽 10、20、30 条（各 5 次）
    kj = [j for j in allj if is_new_topic[j]]
    rng = random.Random(20261223)
    samp = {}
    for n in (10, 20, 30):
        rows = []
        for _ in range(5):
            sel = rng.sample(kj, n)
            pb = paired_bootstrap([rr(r_new[j]) for j in sel], [rr(r_old[j]) for j in sel])
            rows.append([pb["mean_diff"], pb["ci95_lo"], pb["ci95_hi"]])
        samp[n] = rows
    res["subsample_k_line"] = samp
    print("抽样", json.dumps(samp), flush=True)

    # 首位错误的形态（新索引，无过滤）
    forms = Counter()
    for j in allj:
        t = top_new[j]
        if ids_new[t] in qs[j].gold:
            continue
        if t >= len(base_ids):
            forms["新增系列文档，派生自金标" if origin[t] == qs[j].gold[0] else "新增系列文档，派生自其他文档"] += 1
        else:
            forms["原有文档"] += 1
    res["top1_error_forms_new"] = dict(forms)
    res["top1_error_forms_old"] = sum(1 for r in r_old if r != 1)
    print("首位错误", dict(forms), "旧索引首位错误", res["top1_error_forms_old"], flush=True)
    (ROOT / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

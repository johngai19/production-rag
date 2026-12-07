#!/usr/bin/env python3
"""第 6 章分词加厚实验：jieba 自定义词典的影响分三部分测。

A. 词完整率：领域复合词在 240 篇语料全文中被默认 jieba 切开的比例，
   与加入用户词典后的比例对照；型号类字符串（型号+中文后缀的写法）
   单独统计。
B. 原评估集复测：120 条问题上 BM25（默认 jieba 对 jieba+词典）的
   R@1 与 MRR，确认在原语料形态下词典是否改变名次。
C. 对照构造集：当干扰文档含有目标复合词的全部组成词但不含该复合词
   本身时（组成词散布在不同句子），默认分词下查询词被拆开后干扰文档
   可获得与金标接近的匹配；词典保住整词后两者的区分出现。构造集由
   模板生成，60 组（20 个领域复合词 × 3 个型号），每组一篇金标文档
   与一篇干扰文档混入 240 篇原语料一起检索，统计首位命中与并列率。

用法：python jieba_dict_test.py --corpus corpus --eval eval.jsonl \
        --out runs/jieba-dict-test.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

DOMAIN_WORDS = ["油气分离滤芯", "空气滤芯", "润滑油", "冷却液", "皮带张紧",
                "绝缘电阻", "地脚螺栓", "端盖螺栓", "联轴器螺栓", "法兰螺栓",
                "排气温度", "启动电流", "振动值", "油压", "通讯中断",
                "压力带", "储气罐", "终端电阻", "屏蔽层", "肥皂水检漏",
                "进气阀", "排气阀", "安全阀", "压力开关", "温度传感器",
                "油位计", "干燥机", "储气罐排水", "联轴器", "轴承座"]

MODELS = ["HY-K55", "HY-B200", "HY-D200"]


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


def metrics(ranked, gold):
    gs = set(gold)
    out = {}
    for kk in (1, 5):
        out[f"R@{kk}"] = len(gs & set(ranked[:kk])) / len(gs)
    out["MRR"] = next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in gs), 0.0)
    return out


def rank_from_scores(scores, doc_ids):
    return [doc_ids[i] for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--out", default="runs/jieba-dict-test.json")
    args = ap.parse_args()

    import jieba
    from rank_bm25 import BM25Okapi

    docs = load_docs(Path(args.corpus))
    doc_ids = list(docs.keys())
    texts = [docs[d] for d in doc_ids]
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    full_text = "\n".join(texts)

    tok_dict = jieba.Tokenizer()
    for w in DOMAIN_WORDS:
        tok_dict.add_word(w)

    def tok_default(s):
        return [t for t in jieba.lcut(s.lower()) if t.strip()]

    def tok_custom(s):
        return [t for t in tok_dict.lcut(s.lower()) if t.strip()]

    results = {}

    # ---- A. 词完整率 ----
    integrity = {}
    for name, tok in (("default", tok_default), ("custom_dict", tok_custom)):
        per_word = {}
        for w in DOMAIN_WORDS:
            occ = full_text.count(w)
            if occ == 0:
                continue
            kept = 0
            # 在每个出现位置的上下文片段里检查该词是否作为完整 token 出现
            for m in re.finditer(re.escape(w), full_text):
                seg = full_text[max(0, m.start() - 30): m.end() + 30]
                if w in tok(seg):
                    kept += 1
            per_word[w] = {"occurrences": occ, "kept_whole": kept}
        tot_occ = sum(v["occurrences"] for v in per_word.values())
        tot_kept = sum(v["kept_whole"] for v in per_word.values())
        integrity[name] = {"per_word": per_word,
                           "occurrences": tot_occ, "kept_whole": tot_kept,
                           "kept_ratio": round(tot_kept / max(1, tot_occ), 4)}
    results["term_integrity"] = integrity

    # 型号类字符串：型号后紧跟中文（如「HY-K55型」「HY-K55报」）时的切分
    model_probes = ["HY-K55型空压机", "HY-K55报故障码", "按HY-B200的维护周期",
                    "HY-D200空压机润滑油", "HY-K110端盖螺栓"]
    results["model_code_probes"] = {
        p: {"default": tok_default(p), "custom_dict": tok_custom(p)} for p in model_probes}

    # ---- B. 原评估集复测 ----
    part_b = {}
    for name, tok in (("default", tok_default), ("custom_dict", tok_custom)):
        bm = BM25Okapi([tok(t) for t in texts], k1=1.5, b=0.75)
        per_q = []
        for e in evals:
            r = rank_from_scores(bm.get_scores(tok(e["q"])), doc_ids)
            per_q.append({"type": e["type"], "m": metrics(r, e["gold"])})
        agg = {}
        for scope in ("all", "fact", "fault", "version"):
            rows = [q["m"] for q in per_q if scope == "all" or q["type"] == scope]
            agg[scope] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                          for k in ("R@1", "R@5", "MRR")}
        part_b[name] = agg
    results["original_eval_bm25"] = part_b

    # ---- C. 对照构造集 ----
    # 金标文档：复合词作为整体出现在周期陈述里。
    # 干扰文档：复合词的组成词（按默认 jieba 切分结果）分别出现在
    # 不相关句子里，文档不含该复合词本身。
    rng = np.random.default_rng(20261207)
    filler_a = ["巡检时记录运行参数并归档。", "作业前完成停机挂牌并确认隔离。",
                "更换下来的旧件按危废流程处置。", "发现异常时转入故障处理规程排查。"]
    filler_b = ["本节适用于常规巡检作业。", "记录单号与本手册编号一并归档。",
                "环境粉尘浓度高于限值时缩短周期。", "作业人员须持有认证上岗证。"]
    constructed = []
    for wi, w in enumerate(DOMAIN_WORDS[:20]):
        parts = [t for t in jieba.lcut(w) if t.strip()]
        if len(parts) < 2:
            parts = [w[:2], w[2:]] if len(w) > 2 else [w]
        for mi, model in enumerate(MODELS):
            gid = f"CT-{wi:02d}{mi}-G"
            did = f"CT-{wi:02d}{mi}-D"
            cycle = 1000 + 500 * ((wi * 3 + mi) % 6)
            gold_text = (f"# {model} 空压机维护手册 {w}\n\n"
                         f"文档编号：{gid}　版本：V3.0　生效日期：2026-01-15\n\n"
                         f"## 周期与标准\n\n{w}的更换周期为每 {cycle} 小时 一次。"
                         f"{filler_a[(wi + mi) % 4]}{filler_b[(wi + mi) % 4]}")
            scattered = "。".join(
                f"{p}相关的检查按常规要求执行" for p in parts)
            distractor_text = (f"# {model} 空压机维护手册 巡检总则\n\n"
                               f"文档编号：{did}　版本：V3.0　生效日期：2026-01-15\n\n"
                               f"## 作业要点\n\n{scattered}。"
                               f"{filler_a[(wi + mi + 1) % 4]}{filler_b[(wi + mi + 2) % 4]}")
            q = f"{model} 的{w}更换周期是多少？"
            constructed.append({"qid": f"CT-{wi:02d}{mi}", "word": w, "model": model,
                                "gold": gid, "distractor": did, "q": q,
                                "gold_text": gold_text, "distractor_text": distractor_text})
    all_ids = doc_ids + [c["gold"] for c in constructed] + [c["distractor"] for c in constructed]
    all_texts = texts + [c["gold_text"] for c in constructed] + [c["distractor_text"] for c in constructed]
    part_c = {}
    for name, tok in (("default", tok_default), ("custom_dict", tok_custom)):
        bm = BM25Okapi([tok(t) for t in all_texts], k1=1.5, b=0.75)
        top1_gold = top1_distractor = top1_other = ties = 0
        for c in constructed:
            sc = bm.get_scores(tok(c["q"]))
            r = rank_from_scores(sc, all_ids)
            smap = dict(zip(all_ids, sc))
            if abs(smap[c["gold"]] - smap[c["distractor"]]) < 1e-9:
                ties += 1
            if r[0] == c["gold"]:
                top1_gold += 1
            elif r[0] == c["distractor"]:
                top1_distractor += 1
            else:
                top1_other += 1
        n = len(constructed)
        part_c[name] = {"n": n, "top1_gold": top1_gold, "top1_distractor": top1_distractor,
                        "top1_other": top1_other, "gold_distractor_ties": ties,
                        "top1_accuracy": round(top1_gold / n, 4)}
    results["constructed_confusable"] = part_c

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: (v if k != "term_integrity" else
                          {n: {"occurrences": d["occurrences"], "kept_ratio": d["kept_ratio"]}
                           for n, d in v.items()})
                      for k, v in results.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""嵌入模型对照：bge-m3、bge-large-zh-v1.5、bge-small-zh-v1.5。

三部分：
  1. 主对照：整篇成块（第 3 章的切分基线），R@1、R@5、MRR，并按问题类型拆分；
  2. 前缀消融：bge-large-zh-v1.5 查询侧加或不加模型卡给出的检索指令；
  3. 位置实验：答案段落放在约 6,000 字长文本的开头或末尾，比较金标的平均名次。

用法：python scripts/eval_models.py --out runs/models.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.chunking import chunk_document  # noqa: E402
from prag.corpus import load_corpus  # noqa: E402
from prag.embedding import BgeM3Embedder  # noqa: E402
from prag.embedding.st import STEmbedder, EmbedConfig, SideConfig, BGE_ZH_QUERY_PREFIX  # noqa: E402
from prag.evalset import load_evalset  # noqa: E402
from prag.metrics import first_gold_rank, summarize, doc_ranking  # noqa: E402
from prag.retrieval import DenseIndex  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_WS = re.compile(r"\s+")


class M3Adapter:
    name = "bge-m3"

    def __init__(self):
        self.e = BgeM3Embedder()

    def encode_queries(self, t):
        return self.e.dense(t)

    def encode_documents(self, t):
        return self.e.dense(t)


def st(name, prefix=""):
    cfg = EmbedConfig(f"BAAI/{name}", query=SideConfig(prefix=prefix, max_length=512),
                      document=SideConfig(max_length=512))
    m = STEmbedder(cfg)
    m.name = name + ("+prefix" if prefix else "")
    return m


def evaluate(model, chunks, questions):
    dv = model.encode_documents([c.embed_text for c in chunks])
    qv = model.encode_queries([q.q for q in questions])
    index = DenseIndex(dv)
    per_type = defaultdict(lambda: {"doc": [], "chunk": []})
    for i, q in enumerate(questions):
        hits = index.search(qv[i], 100)
        docs = doc_ranking(chunks[h.idx].doc_id for h in hits)
        dr = first_gold_rank([d in q.gold for d in docs])
        cr = first_gold_rank([chunks[h.idx].doc_id in q.gold and _WS.sub("", q.answer) in _WS.sub("", chunks[h.idx].text)
                              for h in hits])
        for key in ("all", q.type):
            per_type[key]["doc"].append(dr)
            per_type[key]["chunk"].append(cr)
    return {k: {"doc": summarize(v["doc"]), "chunk": summarize(v["chunk"])} for k, v in per_type.items()}


def position_experiment(model, docs, questions, n=20, total_chars=6000, seed=7):
    """每条问题构造两篇长文本：金标文档在开头（head）或在末尾（tail），中间用同型号其他文档填充到约 6,000 字。
    检索集合只有这 20 篇长文本（每种摆放各一套），记录金标长文本的平均名次。"""
    rng = random.Random(seed)
    by_id = {d.doc_id: d for d in docs}
    pool = [q for q in questions if q.type in ("fact", "version")]
    picked = rng.sample(pool, n)
    out = {}
    for placement in ("head", "tail"):
        texts = []
        for q in picked:
            gold = by_id[q.gold[0]]
            fillers = [d.text for d in docs if d.model == gold.model and d.doc_id != gold.doc_id]
            rng2 = random.Random(q.qid)
            rng2.shuffle(fillers)
            filler = ""
            for f in fillers:
                if len(filler) + len(gold.text) >= total_chars:
                    break
                filler += f + "\n\n"
            texts.append(gold.text + "\n\n" + filler if placement == "head" else filler + gold.text)
        dv = model.encode_documents(texts)
        qv = model.encode_queries([q.q for q in picked])
        ranks = []
        for i in range(n):
            order = np.argsort(-(dv @ qv[i]))
            ranks.append(int(np.where(order == i)[0][0]) + 1)
        out[placement] = {"mean_rank": round(statistics.mean(ranks), 2), "top1": sum(r == 1 for r in ranks)}
    out["mean_chars"] = total_chars
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/models.json")
    ap.add_argument("--eval", default="data/eval.jsonl", help="评估集文件，可换成 data/holdout.jsonl")
    args = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus")
    questions = load_evalset(ROOT / args.eval)
    chunks = [c for d in docs for c in chunk_document(d, "whole")]
    models = [M3Adapter(), st("bge-large-zh-v1.5"), st("bge-small-zh-v1.5"),
              st("bge-large-zh-v1.5", BGE_ZH_QUERY_PREFIX)]
    result = {"main": {}, "position": {}}
    for m in models:
        result["main"][m.name] = evaluate(m, chunks, questions)
        print(m.name, json.dumps(result["main"][m.name]["all"], ensure_ascii=False), flush=True)
    for m in (models[0], models[2]):
        result["position"][m.name] = position_experiment(m, docs, questions)
        print("position", m.name, result["position"][m.name], flush=True)
    # 归一化缺失的效果：bge-small 关闭归一化后用内积排序
    raw = STEmbedder(EmbedConfig("BAAI/bge-small-zh-v1.5", normalize=False))
    raw.name = "bge-small-zh-v1.5(unnormalized)"
    result["main"][raw.name] = evaluate(raw, chunks, questions)
    print(raw.name, json.dumps(result["main"][raw.name]["all"], ensure_ascii=False), flush=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""第 4、11 章补充：关键信息只差一处的文本对与同义文本对的相似度；并列名次的三种计算方式。"""
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.retrieval import BM25Index

base = ["{m} 的{i}周期为每 {n} 小时一次", "按 {v} 版手册执行{m}的{i}", "{m} 运行满 {n} 小时后应当停机检查{i}", "{m} 的{i}记录须注明 {v} 版依据"]
items = ["润滑油更换", "空气滤芯清洁", "皮带张紧检查", "冷却液更换", "绝缘电阻复测"]
S = [b.format(m="HY-D200", i=i, n="6000", v="V2.1") for i in items for b in base]
pairs = {"型号不同（HY-D200 与 HY-D90）": [(s, s.replace("D200", "D90")) for s in S if "D200" in s][:10], "版本不同（V2.1 与 V3.0）": [(s, s.replace("V2.1", "V3.0")) for s in S if "V2.1" in s][:10],
         "数值不同（6000 与 4000）": [(s, s.replace("6000", "4000")) for s in S if "6000" in s][:10],
         "肯定与否定": [(s, s.replace("应当", "不得").replace("须", "无须").replace("执行", "不再执行")) for s in S if re.search("应当|须|执行", s)][:10],
         "同义不同形": [("{} 的润滑油更换周期为每 6000 小时一次".format(m), "{} 每运行 6000 小时换一次油".format(m)) for m in ("HY-D200", "HY-K55", "HY-B350")] + [("空气滤芯清洁后应当复测压差", "清洗完空滤要重新量一下压差"), ("拆检前确认主电源断开", "动手拆之前先断总电"), ("皮带张紧检查每 1000 小时一次", "皮带松紧隔 1000 小时看一回"), ("绝缘电阻低于下限时禁止启动", "绝缘值太低就不能开机"), ("更换下来的旧件按危废流程处置", "换下的旧零件要当危险废物处理"), ("油压低于下限时设备自动停机", "油压太低机器会自己停"), ("冷却液每 24 个月更换一次", "防冻液两年一换")]}
out = {"probe": {}}
for n in ("BAAI/bge-small-zh-v1.5", "BAAI/bge-base-zh-v1.5", "BAAI/bge-large-zh-v1.5"):
    m = SentenceTransformer(n, device="cpu"); R = {}
    for k, ps in pairs.items():
        a = m.encode([x for x, _ in ps], normalize_embeddings=True); b = m.encode([y for _, y in ps], normalize_embeddings=True); s = (a * b).sum(1); R[k] = [round(float(x), 3) for x in (s.min(), np.median(s), s.max())]
    out["probe"][n.split("/")[1]] = R
docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; ix = BM25Index([d.text for d in docs]); qs = load_evalset("data/eval.jsonl"); T = {k: {} for k in ("乐观", "期望", "悲观", "实际返回")}
for q in qs:
    sc = {ids[h.idx]: h.score for h in ix.search(q.q, len(docs))}; g = sc[q.gold[0]]; hi = sum(v > g + 1e-9 for v in sc.values()); eq = sum(abs(v - g) <= 1e-9 for v in sc.values())
    o = [ids[h.idx] for h in ix.search(q.q, len(docs))].index(q.gold[0]) + 1
    for k, r1 in (("乐观", float(hi == 0)), ("悲观", float(hi == 0 and eq == 1)), ("期望", (1 / eq if hi == 0 else 0.0)), ("实际返回", float(o == 1))):
        T[k].setdefault("全部", []).append(r1); T[k].setdefault(q.type, []).append(r1)
out["ties"] = {k: {t: round(sum(v) / len(v), 3) for t, v in x.items()} for k, x in T.items()}
Path("runs/probe_ties.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False, indent=1))

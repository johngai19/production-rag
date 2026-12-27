"""第 6 章核对项：融合类错误的来源、两种切分的索引规模、口语问句的裁剪效果、并列区间、族内与事项间分差。"""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.retrieval.inverted import InvertedIndex
from prag.retrieval.fusion import ranked
from prag.retrieval.tokenize import tokenize
docs = load_corpus("data/corpus"); qs = load_evalset("data/eval.jsonl"); by = {d.doc_id: d for d in docs}; ids = [d.doc_id for d in docs]
idx = InvertedIndex().build([{"body": d.text} for d in docs]); out = {}
bi = InvertedIndex(tokenizer=lambda s: [r[i:i+2].lower() for r in re.findall(r"[A-Za-z0-9.\-]+|[一-鿿]+", s) for i in range(max(1, len(r)-1))]).build([{"body": d.text} for d in docs])
out["postings"] = {"词级": sum(map(len, idx.postings.values())), "二元组": sum(map(len, bi.postings.values())), "词级词项数": len(idx.postings), "二元组词项数": len(bi.postings)}
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
dv = m.encode([d.text for d in docs], normalize_embeddings=True); qv = m.encode(["为这个句子生成表示以用于检索相关文章：" + q.q for q in qs], normalize_embeddings=True)
kind = Counter(); boosted = Counter(); lo = hi = 0; mlo = mhi = 0.0
def fam(d): return re.sub(r"\s*V\d\.\d", "", by[d].title)
for q, v in zip(qs, qv):
    a = ranked({ids[i]: float(s) for i, s in enumerate(dv @ v)})[:50]; b = ranked({ids[i]: s for i, s in idx.search(q.q, 240)})[:50]
    s = Counter()
    for l in (a, b):
        for p, d in enumerate(l, 1): s[d] += 1 / (60 + p)
    f = ranked(s); g = q.gold[0]
    if f[0] != g:
        best = min(a.index(g) if g in a else 99, b.index(g) if g in b else 99)
        tie = abs(s[f[0]] - s[g]) < 1e-12
        kind[("fusion" if best == 0 else "ranking", "同分" if tie else "不同分", "同族异版" if fam(f[0]) == fam(g) else "异族")] += 1
    # 版本加成：问句含版本号时给该版本加分，否则给最新版加分
    ver = re.search(r"V\d\.\d", q.q); top = max(s.values()); s2 = Counter(s)
    for d in s2:
        latest = max((x.version for x in docs if fam(x.doc_id) == fam(d)), key=lambda t: t)
        if by[d].version == (ver.group(0) if ver else latest): s2[d] += 0.1 * top
    boosted[ranked(s2)[0] == g] += 1
    sc = idx.scores(q.q); gs = sc[ids.index(g)]; above = sum(x > gs + 1e-6 * gs for x in sc.values()); tie = sum(abs(x - gs) <= 1e-6 * gs for x in sc.values()) - 1
    hi += above == 0; lo += above + tie == 0; mhi += 1 / (above + 1); mlo += 1 / (above + tie + 1)
out["fusion_errors"] = {"/".join(k): v for k, v in kind.items()}; out["boosted_correct"] = boosted[True]
out["tie_interval"] = {"R1": [round(lo / 120, 3), round(hi / 120, 3)], "MRR": [round(mlo / 120, 3), round(mhi / 120, 3)]}
rows = [json.loads(l) for l in open("runs/expanded/meta.jsonl")]
big = InvertedIndex().build([{"body": r["text"]} for r in rows])
coll = ["这台机器的油多久换一次比较合适", "设备突然停机了应该怎么处理", "作业完成以后需要填写什么记录", "更换下来的旧件怎么处置", "维护之前要做好哪些准备", "拧紧的时候有什么顺序要求", "空压机内部还有压力能不能打开", "新设备第一次保养是什么时候", "运行一段时间螺栓松了怎么办", "粉尘很大的车间周期要不要缩短"]
def prune(xs):
    s = t = 0
    for x in xs:
        _, st = big.search_maxscore(x, 10); s += st.postings_scored; t += st.postings_total
    return {"scored_per_q": round(s / len(xs)), "total_per_q": round(t / len(xs)), "ratio": round(s / t, 3)}
out["prune"] = {"口语问句": prune(coll), **{t: prune([q.q for q in qs if q.type == t]) for t in ("fact", "fault", "version")}}
# 分差：同族两版之间、同型号不同事项之间（稠密与 BM25，相对首位分数的比值）
dr = {"同族": [], "异事项": []}
for q, v in zip(qs, qv):
    if q.type != "fact" or not q.gold[0].startswith("MAN"): continue
    sc = dv @ v; g = q.gold[0]
    for i, d in enumerate(ids):
        if d == g: continue
        if fam(d) == fam(g): dr["同族"].append(float(sc[i] / sc[ids.index(g)]))
        elif by[d].model == by[g].model and d.startswith("MAN"): dr["异事项"].append(float(sc[i] / sc[ids.index(g)]))
out["ratio"] = {k: [round(float(np.percentile(v, p)), 4) for p in (0, 5, 50, 95, 100)] for k, v in dr.items()}
Path("runs/sparse_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

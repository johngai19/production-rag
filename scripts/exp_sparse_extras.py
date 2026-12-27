"""第 6 章补充实验：BM25 变体、上界裁剪、复合词干扰集、名次融合扫描、标识符规范化、逐层归因。

稠密一路用 bge-small-zh-v1.5（CPU 可跑）。用法：python scripts/exp_sparse_extras.py --out runs/sparse_extras.json
"""
from __future__ import annotations
import argparse, json, random, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import jieba
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.corpus import load_corpus
from prag.corpus.long_docs import build_long_manuals
from prag.evalset import load_evalset
from prag.metrics import first_gold_rank, summarize
from prag.query.normalize_ids import IdentifierNormalizer
from prag.retrieval.attribution import HybridTrace, attribute
from prag.retrieval.fusion import ranked
from prag.retrieval.inverted import InvertedIndex
from prag.retrieval.tokenize import tokenize
ROOT = Path(__file__).resolve().parents[1]
PREFIX = "为这个句子生成表示以用于检索相关文章："

def rr(ranks): return {k: round(v, 3) for k, v in summarize(ranks, ks=(1, 5)).items()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/sparse_extras.json"); a = ap.parse_args()
    docs = load_corpus(ROOT / "data/corpus"); qs = load_evalset(ROOT / "data/eval.jsonl"); res = {}
    ids = [d.doc_id for d in docs]
    # ---- A. BM25 变体：短文档与长文档混排 ----
    longs = build_long_manuals(docs)
    span2long = {p: L.doc.doc_id for L in longs for p in L.section_spans}
    keep = [d for d in docs if d.doc_type != "manual"]
    mixed = [(d.doc_id, d.title, d.text) for d in keep] + [(L.doc.doc_id, L.doc.title, L.doc.text) for L in longs]
    mids = [m[0] for m in mixed]
    # 汇总篇：每个部位一篇，逐型号写一段说明，型号与部位都多次出现，长度远大于单篇通告
    from collections import defaultdict
    parts = defaultdict(list)
    for d in docs:
        if d.doc_type == "notice": parts[re.search(r"HY-\w+ (\S+)紧固扭矩", d.title)[1]].append(d)
    torque_q = [(f"{d.model} 的{p}紧固扭矩应为多少？", d.doc_id) for p, ds in parts.items() for d in ds]
    for p, ds in parts.items():
        body = f"# {p}紧固作业年度回顾\n\n" + "\n\n".join(
            f"{d.model}：本年度对 {d.model} 的{p}进行了抽查，{p}紧固扭矩按通告执行，{p}未见松动，{p}紧固扭矩复核记录随 {d.model} 设备档案保存。" for d in ds)
        mixed.append((f"SUM-{p}", f"{p}紧固作业年度回顾", body))
    mids = [m[0] for m in mixed]
    lens = [len(tokenize(m[2])) for m in mixed]
    res["mixed_len"] = {"n": len(mixed), "short_median": int(np.median(lens[:len(keep)])), "long_median": int(np.median(lens[len(keep):len(keep)+len(longs)])), "summary_median": int(np.median(lens[-4:]))}
    def gold_of(q): return {span2long.get(g, g) for g in q.gold}
    # 另加一组只给事项、不给型号的紧固问题，考察长文档中的顺带提及
    var = {}
    for name, kw, fields in [
        ("BM25 b=0.75", dict(b=0.75), "body"), ("BM25 b=0.3", dict(b=0.3), "body"), ("BM25 b=0", dict(b=0.0), "body"),
        ("BM25+ δ=1", dict(b=0.75, delta=1.0), "body"),
        ("BM25F 标题权重 1", dict(b=0.75, boosts={"title": 1.0, "body": 1.0}), "both"),
        ("BM25F 标题权重 3", dict(b=0.75, boosts={"title": 3.0, "body": 1.0}), "both"),
        ("BM25F 标题权重 8", dict(b=0.75, boosts={"title": 8.0, "body": 1.0}), "both")]:
        idx = InvertedIndex(**kw).build([{"title": m[1], "body": m[2]} if fields == "both" else {"body": m[2]} for m in mixed])
        out = {}
        for t in ("fact", "fault", "version"):
            sub = [q for q in qs if q.type == t]
            rk = [first_gold_rank([mids[i] in gold_of(q) for i, _ in idx.search(q.q, k=len(mixed))]) for q in sub]
            out[t] = rr(rk)
        rk = [first_gold_rank([mids[i] in gold_of(q) for i, _ in idx.search(q.q, k=len(mixed))]) for q in qs]
        out["all"] = rr(rk)
        # 通告直查：36 个（型号，部位）组合，竞争者是逐型号罗列的汇总篇
        rk = [first_gold_rank([mids[i] == g for i, _ in idx.search(q, k=len(mixed))]) for q, g in torque_q]
        out["torque"] = rr(rk); var[name] = out
    res["variants"] = var
    # ---- B. 上界裁剪 ----
    idx = InvertedIndex().build([{"body": d.text} for d in docs])
    scored = total = 0; same = 0
    exp_rows = [json.loads(l) for l in open(ROOT / "runs/expanded/meta.jsonl")]
    big = InvertedIndex().build([{"body": r["text"]} for r in exp_rows])
    prune = {}
    for name, ix, k in (("240 篇 k=10", idx, 10), ("10,080 篇 k=10", big, 10), ("10,080 篇 k=100", big, 100)):
        s = t = same = 0
        for q in qs:
            full = ix.search(q.q, k); fast, st = ix.search_maxscore(q.q, k)
            s += st.postings_scored; t += st.postings_total
            same += [round(x[1], 6) for x in full] == [round(x[1], 6) for x in fast]
        prune[name] = {"scored": s, "total": t, "ratio": round(s / t, 3), "same_scores": same}
    res["maxscore"] = prune
    # ---- C. 复合词干扰集 ----
    terms = {"地脚螺栓": "地脚|螺栓", "端盖螺栓": "端盖|螺栓", "法兰螺栓": "法兰|螺栓", "油气分离滤芯": "油气|分离|滤芯",
             "空气滤芯": "空气|滤芯", "紧固扭矩": "紧固|扭矩", "启动电流": "启动|电流", "排气温度": "排气|温度",
             "绝缘电阻": "绝缘|电阻", "终端电阻": "终端|电阻", "空载试运行": "空载|试|运行", "冷却液": "冷却|液",
             "压力带": "压力|带", "振动值": "振动|值", "储气罐": "储气|罐"}
    tmpl = {"地脚": "设备就位前核对地脚位置。", "螺栓": "备件箱内的螺栓按规格分装，螺栓取用后登记。", "端盖": "端盖表面不得有划伤。", "法兰": "法兰面须清洁干燥。",
            "油气": "油气混合区域禁止动火。", "分离": "两台设备的起吊作业分离进行。", "滤芯": "旧滤芯按危废处置，滤芯外壳单独存放。", "空气": "作业区空气流通良好。",
            "紧固": "支架紧固后做标记。", "扭矩": "扭矩扳手每年送检，扭矩扳手不得借出。", "启动": "启动前通知中控室。", "电流": "钳形表测得的电流记入表格，电流单位统一。",
            "排气": "排气口前方不得站人。", "温度": "库房温度每日记录，温度异常时开窗。", "绝缘": "绝缘手套每半年检验。", "电阻": "接地电阻测点见平面图，电阻读数保留两位。",
            "终端": "终端机密码每季度更换。", "空载": "叉车空载时限速。", "试": "新员工先试岗一周。", "运行": "运行记录每班交接，运行日志存档。",
            "冷却": "冷却水塔周边设围栏。", "液": "清洗液集中回收，废液桶加盖。", "压力": "压力表铅封完好，压力单位统一。", "带": "工具带归还原位，带班人员签字。",
            "振动": "手持振动工具限时使用。", "值": "值班表张贴在门口，数值填写工整。", "储气": "储气间上锁。", "罐": "罐体外壁每月除锈。"}
    rng = random.Random(7); extra = []; qset = []
    for i, (t, parts) in enumerate(terms.items()):
        extra.append((f"SYN-G{i:02d}", f"现场作业补充说明第 {i+1} 号。本条涉及{t}，检查结果登记在表 {i+1}，由当班负责人签字后归档。"))
        for j in range(5):
            sents = [tmpl[p] for p in parts.split("|")] * 2; rng.shuffle(sents)
            extra.append((f"SYN-D{i:02d}{j}", f"现场作业补充说明第 {100+i*5+j} 号。" + "".join(sents)))
        qset.append((f"{t}的作业说明", f"SYN-G{i:02d}"))
    leak = [e[0] for e in extra if e[0].startswith("SYN-D") and list(terms)[int(e[0][5:7])] in e[1]]
    assert not leak, leak
    tk_dict = jieba.Tokenizer()
    for t in terms: tk_dict.add_word(t, freq=10 ** 6)
    strong = re.compile(r"HY-[A-Z]\d+|(?:MAN|PRO|NOT)-\d{3}|E[KBD]\d{2}|V\d+\.\d+")
    def make(cut):
        def f(text):
            o, p = [], 0
            for m in strong.finditer(text):
                o += cut(text[p:m.start()]) + [m.group(0)]; p = m.end()
            return [x.lower() for x in o + cut(text[p:]) if x.strip() and not re.fullmatch(r"[\W_]+", x)]
        return f
    base = jieba.Tokenizer()
    for t in terms:                                    # 模拟词表未收录：把复合词强制拆开
        base.suggest_freq(tuple(terms[t].split("|")), True)
        if base.lcut(t) == [t]: base.del_word(t)
    toks = {"字级切分": make(lambda s: re.findall(r"[A-Za-z0-9.]+|[一-鿿]", s)),
            "字符二元组": make(lambda s: [r[i:i+2] for r in re.findall(r"[A-Za-z0-9.]+|[一-鿿]+", s) for i in range(max(1, len(r)-1))]),
            "未收录复合词": make(base.lcut), "加用户词典": make(tk_dict.lcut),
            "加用户词典并保留子词": make(lambda s: [y for w in tk_dict.lcut(s) for y in ([w] + base.lcut(w) if w in terms else [w])])}
    allt = [d.text for d in docs] + [e[1] for e in extra]; allid = ids + [e[0] for e in extra]
    comp = {}
    for n, tk in toks.items():
        ix = InvertedIndex(tokenizer=tk).build([{"body": x} for x in allt])
        r1 = [first_gold_rank([allid[i] == g for i, _ in ix.search(q, k=len(allt))]) for q, g in qset]
        r0 = [first_gold_rank([allid[i] in q.gold for i, _ in ix.search(q.q, k=len(allt))]) for q in qs]
        comp[n] = {"interference": rr(r1), "original": rr(r0), "hits": sum(x == 1 for x in r1), "misses": [qset[i][0][:-9] for i, x in enumerate(r1) if x != 1]}
    res["compound"] = {"n_q": len(qset), "n_docs": len(extra), "by_tokenizer": comp}
    # ---- D. 三路排名与融合 ----
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    dv = m.encode([d.text for d in docs], normalize_embeddings=True); qv = m.encode([PREFIX + q.q for q in qs], normalize_embeddings=True)
    bi = InvertedIndex(tokenizer=toks["字符二元组"]).build([{"body": d.text} for d in docs])
    def full(order_scores): return ranked({ids[i]: float(s) for i, s in order_scores})
    R = {"稠密": [full(enumerate(dv @ v)) for v in qv],
         "BM25": [full([(i, s) for i, s in idx.search(q.q, k=240)]) for q in qs],
         "字符二元组": [full([(i, s) for i, s in bi.search(q.q, k=240)]) for q in qs]}
    def rk(lst): return [first_gold_rank([d in q.gold for d in l]) for l, q in zip(lst, qs)]
    single = {n: rk(l) for n, l in R.items()}
    res["single"] = {n: rr(x) for n, x in single.items()}
    ok = {n: {q.qid for q, x in zip(qs, r) if x == 1} for n, r in single.items()}
    names = list(R)
    res["overlap"] = {f"{x}&{y}": {"both": len(ok[x] & ok[y]), "only_x": len(ok[x] - ok[y]), "only_y": len(ok[y] - ok[x]), "neither": 120 - len(ok[x] | ok[y]),
                                     "oracle": round(len(ok[x] | ok[y]) / 120, 3)} for i, x in enumerate(names) for y in names[i+1:]}
    res["oracle3"] = round(len(set().union(*ok.values())) / 120, 3)
    def wrrf(lists, ws, k):
        s = Counter()
        for l, w in zip(lists, ws):
            for p, d in enumerate(l[:50], 1): s[d] += w / (k + p)
        return ranked(s)
    F = {}
    for combo in (("稠密", "BM25"), ("稠密", "字符二元组"), ("稠密", "BM25", "字符二元组")):
        for k in (1, 10, 60):
            fused = [wrrf([R[n][i] for n in combo], [1] * len(combo), k) for i in range(120)]
            F[f"{'+'.join(combo)} k={k}"] = rr(rk(fused))
    for w in (0.5, 0.8, 1.0, 1.25, 2.0, 4.0):
        fused = [wrrf([R["稠密"][i], R["BM25"][i]], [1, w], 60) for i in range(120)]
        F[f"稠密+BM25 k=60 BM25权重={w}"] = rr(rk(fused))
    res["fusion"] = F
    # ---- E. 标识符规范化 ----
    spec = json.loads((ROOT / "data/corpus_spec.json").read_text())
    models = {d.model for d in docs}; codes = {c for d in docs for c in re.findall(r"E[KBD]\d{2}", d.text)}; vers = {d.version for d in docs}
    nz = IdentifierNormalizer(models, codes, vers)
    def noise(q, seed):
        r = random.Random(f"{seed}{q}")
        def mm(m): return r.choice([f"HY{m[1]}{m[2]}", f"hy {m[1].lower()}{m[2]}", f"ＨＹ－{m[1]}{m[2]}", f"hy-{m[1].lower()}{m[2]}", f"HY {m[1]} {m[2]}"])
        q = re.sub(r"HY-([A-Z])(\d+)", mm, q)
        q = re.sub(r"E([KBD])(\d{2})", lambda m: r.choice([f"e{m[1].lower()}{m[2]}", f"E{m[1]}-{m[2]}", f"E {m[1]}{m[2]}"]), q)
        return re.sub(r"V(\d\.\d) 版", lambda m: r.choice([f"{m[1]}版", f"v{m[1]} 版", f"V {m[1]}版"]), q)
    nq = [noise(q.q, 1) for q in qs]; fixed = [nz(x) for x in nq]
    e = {}
    for n, xs in (("干净", [q.q for q in qs]), ("加噪声", nq), ("规范化后", [f.text for f in fixed])):
        r = [first_gold_rank([ids[i] in q.gold for i, _ in idx.search(x, k=240)]) for x, q in zip(xs, qs)]
        e[n] = rr(r)
    e["restored"] = sum(all(t in f.text for t in re.findall(r"HY-[A-Z]\d+|E[KBD]\d{2}|V\d\.\d", q.q)) for f, q in zip(fixed, qs))
    e["samples"] = nq[:3] + nq[60:62] + nq[90:92]
    neg = ["HY-B35 的端盖怎么拆", "HYB3500 有备件吗", "E K 9 是什么意思", "压力 2.1 MPa 正常吗", "WHY-K55 是笔误吗", "EK99 怎么处理", "从 2.1 升到 3.0 有哪些变化", "HY-B530 的扭矩是多少"]
    e["negatives"] = [{"in": x, "out": nz(x).text, "changed": nz(x).changed, "unmatched": nz(x).unmatched} for x in neg]
    res["normalize"] = e
    # ---- F. 归因 ----
    tr = Counter(); by = {}
    for i, q in enumerate(qs):
        fused = wrrf([R["稠密"][i], R["BM25"][i]], [1, 1], 60)
        v = attribute(HybridTrace(q.qid, {"dense": R["稠密"][i][:20], "bm25": R["BM25"][i][:20]}, fused, fused[:3]), set(q.gold))
        tr[v] += 1; by.setdefault(v, []).append(q.qid)
    res["attribution"] = {"counts": tr, "examples": {k: v[:5] for k, v in by.items()}}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))

if __name__ == "__main__": main()

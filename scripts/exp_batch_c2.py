"""第 10 至 18 章的第三批补充实验。用法：python scripts/exp_batch_c2.py [章号…]。标注「模拟」的各项由给定参数的随机过程得到。"""
import json
import random
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.assembly.pipeline import approx_tokens
from prag.chunking.base import chunk_document
from prag.corpus import load_corpus
from prag.evalset import load_evalset
from prag.retrieval import BM25Index

docs = load_corpus("data/corpus"); ids = [d.doc_id for d in docs]; by = {d.doc_id: d for d in docs}; qs = load_evalset("data/eval.jsonl")
f = Path("runs/batch_c2.json"); done = {}; want = set(sys.argv[1:]); go = lambda c: not want or c in want
ix = BM25Index([d.text for d in docs]); se = lambda q, k: [ids[h.idx] for h in ix.search(q, k)]
met = lambda r: {"R@1": round(sum(x == 1 for x in r) / len(r), 3), "R@5": round(sum(bool(x) and x <= 5 for x in r) / len(r), 3)}

if go("10"):                                                     # 提示各段次序与前缀复用
    from prag.assembly.prefix import reuse_ratio
    sysm = "你是设备运维知识库的问答助手。只依据资料区回答。" + "每条数值后标注证据编号，资料不足时明确说明缺少什么，不使用相近型号的数据代替。" * 12
    rng = random.Random(4); models = sorted({d.model for d in docs}); sess = []
    for s in range(40):                                          # 40 个会话，每个会话围绕一个型号问 4 轮
        m = models[s % len(models)]; cand = [q for q in qs if m in q.q]; sess.append(rng.sample(cand, min(4, len(cand))))
    def ev(q, order):
        e = se(q.q, 5); return sorted(e) if order == "编号" else e
    def build(layout, order="分数"):
        out = []
        for s in sess:
            hist = ""
            for q in s:
                E = "\n\n".join(by[d].text for d in ev(q, order)); out.append({"系统、证据、历史、问题": sysm + E + hist + q.q, "系统、历史、证据、问题": sysm + hist + E + q.q, "问题、系统、证据、历史": q.q + sysm + E + hist}[layout]); hist += f"\n问：{q.q}\n答：{q.answer}[E1]。"
        return out
    R = {}
    for lay in ("问题、系统、证据、历史", "系统、证据、历史、问题", "系统、历史、证据、问题"):
        for o in ("分数", "编号"): R[f"{lay}｜证据按{o}排列"] = round(reuse_ratio(build(lay, o), 1, 100), 3)
    R["系统提示占输入的比例"] = round(len(sysm) * sum(map(len, sess)) / sum(len(p) for p in build("系统、证据、历史、问题")), 3); R["请求数"] = sum(map(len, sess)); done["ch10"] = R

if go("11"):                                                     # 从多个配置中选最高分的偏差（模拟）
    rng = np.random.default_rng(2); R = {}
    for K in (1, 5, 25, 100):
        obs, hold, reg = [], [], []
        for _ in range(4000):
            true = 0.70 + rng.normal(0, 0.01, K); diff = rng.random(120); hd = rng.random(120); same = rng.random((K, 120)) < 0.15; own = rng.random((K, 120)); u = np.where(same, own, diff)      # 85% 的问题上各配置共用同一难度
            sc = (u < true[:, None]).mean(1); b = int(np.argmax(sc)); same2 = rng.random(120) < 0.15; h = (np.where(same2, rng.random(120), hd) < true[b]).mean(); obs.append(sc[b] - true[b]); hold.append(h - true[b]); reg.append(true.max() - true[b])
        R[f"{K} 个配置"] = {"日常集分数高出真实值": round(float(np.mean(obs)), 3), "保留集分数高出真实值": round(float(np.mean(hold)), 3), "选中者与最优者的真实差距": round(float(np.mean(reg)), 3)}
    done["ch11"] = R

if go("12"):
    from prag.judge.panel import simulate_panel
    done["ch12"] = {f"{n} 个裁判，共同原因占 {int(s * 100)}%": {k: round(v, 3) for k, v in simulate_panel(0.92, 0.70, n, s).items()} for n, s in ((1, 0), (3, 0), (3, 0.3), (3, 0.6), (5, 0), (5, 0.3), (5, 0.6))}

if go("13"):                                                     # 自动合并
    from prag.retrieval.automerge import auto_merge
    C = [c for d in docs for c in chunk_document(d, "section", title_prefix=True)]; T = {c.chunk_id: c for c in C}; nch = Counter(c.doc_id for c in C); cx = BM25Index([c.embed_text for c in C]); R = {}
    cond = lambda d: next((x for x in re.split(r"(?<=。)|\n", by[d].text) if "粉尘" in x or "72 小时" in x or "作废" in x), None)
    for name, k, ratio in (("不合并，取 3 节", 3, None), ("不合并，取 6 节", 6, None), ("取 6 节，过三分之一即合并", 6, 0.34), ("取 6 节，过半即合并", 6, 0.5), ("取 6 节，过四分之三才合并", 6, 0.75)):
        a = b = tk = mg = wrong = 0
        for q in qs:
            h = [(C[x.idx].doc_id, C[x.idx].chunk_id) for x in cx.search(q.q, k)]; o = auto_merge(h, nch, ratio) if ratio else [("child", c) for _, c in h]
            txt = "\n".join(by[i].text if t == "parent" else T[i].text for t, i in o); own = "\n".join(by[i].text if t == "parent" else T[i].text for t, i in o if (i if t == "parent" else T[i].doc_id) in q.gold); s = lambda x: re.sub(r"\s", "", x)
            a += s(q.answer) in s(own); c = cond(q.gold[0]); b += s(q.answer) in s(own) and (c is None or s(c) in s(own)); tk += approx_tokens(txt); mg += sum(t == "parent" for t, _ in o); wrong += sum(t == "parent" and i not in q.gold for t, i in o)
        R[name] = {"金标答案在场": round(a / len(qs), 3), "答案与条件句都在场": round(b / len(qs), 3), "平均词元": round(tk / len(qs)), "平均合并篇数": round(mg / len(qs), 2), "合并的非金标文档": round(wrong / len(qs), 2)}
    done["ch13"] = R

if go("14"):                                                     # 热切换期间的撕裂读
    N = 2000
    class Two:                                                   # 两个属性先后赋值
        def __init__(s): s.vec, s.meta = 0, 0
        def swap(s, v): s.vec = v; time.sleep(0); s.meta = v
        def read(s): a = s.vec; time.sleep(0); return a, s.meta
    class One:                                                   # 组成一个不可变对象，一次赋值
        def __init__(s): s.cur = (0, 0)
        def swap(s, v): s.cur = (v, v)
        def read(s): c = s.cur; a = c[0]; time.sleep(0); return a, c[1]
    class Twice(One):                                            # 对象是整体替换的，但一次请求里读了两次引用
        def read(s): a = s.cur[0]; time.sleep(0); return a, s.cur[1]
    R = {}
    for nm, cls in (("两个字段先后赋值", Two), ("整体替换，请求开始时取一次引用", One), ("整体替换，请求中取两次引用", Twice)):
        x, bad, tot, stop = cls(), 0, 0, threading.Event(); lock = threading.Lock()
        def reader():
            global bad, tot
            b = t = 0
            while not stop.is_set(): a, m = x.read(); t += 1; b += a != m
            with lock: cnt["bad"] += b; cnt["tot"] += t
        cnt = {"bad": 0, "tot": 0}; th = [threading.Thread(target=reader) for _ in range(8)]; [t.start() for t in th]
        for v in range(1, N + 1): x.swap(v); time.sleep(0.0002)
        stop.set(); [t.join() for t in th]; R[nm] = {"读取次数": cnt["tot"], "新旧混用": cnt["bad"], "比例": round(cnt["bad"] / max(1, cnt["tot"]), 5)}
    done["ch14"] = {"切换次数": N, "读线程": 8, **R}

if go("15"):
    from prag.ops.autoscale import simulate_autoscale
    R = {}
    for nm, kw in (("启动 10 秒", dict(start_delay=10)), ("启动 60 秒", dict(start_delay=60)), ("启动 180 秒", dict(start_delay=180)), ("启动 180 秒，常备 8 台", dict(start_delay=180, servers=8)), ("启动 180 秒，常备 12 台", dict(start_delay=180, servers=12)), ("启动 60 秒，每 60 秒判断一次", dict(start_delay=60, check=60.0))):
        rs = [simulate_autoscale(2.5, 7.5, seed=s, **kw) for s in range(10)]; R[nm] = {k: round(float(np.mean([r[k] for r in rs])), 2) for k in rs[0]}
    done["ch15"] = R

if go("17"):                                                     # 输入写法变化对整条检索链的影响
    from prag.query.extract import extract_by_rule
    from prag.query.normalize_ids import IdentifierNormalizer
    nz = IdentifierNormalizer(models={d.model for d in docs}, codes={c for d in docs for c in re.findall(r"E[KBD]\d{2}", d.title)}, versions={d.version for d in docs})
    nz2 = IdentifierNormalizer(nz.catalog["model"], nz.catalog["code"], nz.catalog["version"], bare=True)
    full = lambda s: "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in s)
    var = {"原样": lambda q: q, "型号小写加空格": lambda q: re.sub(r"HY-([A-Z])(\d+)", lambda m: f"hy {m[1].lower()}{m[2]}", q), "型号去连字符": lambda q: q.replace("HY-", "HY"), "全角字符": full, "故障码加连字符": lambda q: re.sub(r"(E[KBD])(\d\d)", r"\1-\2", q), "型号漏写 HY": lambda q: q.replace("HY-", ""), "型号数字写错一位": lambda q: re.sub(r"HY-([A-Z])(\d+)", lambda m: f"HY-{m[1]}{int(m[2]) + 1}", q)}
    def chain(q):
        e = extract_by_rule(q); L = [i for i, d in enumerate(docs) if (not e.get("product") or d.model == e["product"]) and (d.version == e["version"] if e.get("version") else d.superseded_by is None)]
        if not L: return None
        return next((ids[h.idx] for h in ix.search(q, len(docs)) if h.idx in set(L)), ids[L[0]])
    R = {}
    for nm, g in var.items():
        r = {}
        for lab, pre in (("不规范化", lambda x: x), ("先规范化", lambda x: nz(x).text), ("先规范化并补全前缀", lambda x: nz2(x).text)):
            t = [chain(pre(g(q.q))) for q in qs]; r[lab] = {"R@1": round(sum(x in q.gold for x, q in zip(t, qs)) / len(qs), 3), "没有候选": sum(x is None for x in t)}
        R[nm] = r
    un = sum(bool(nz(var["型号数字写错一位"](q.q)).unmatched) for q in qs); R["数字写错时被标为未匹配"] = un; done["ch17"] = R

if go("18"):
    from prag.ops.priority import simulate_ingest
    R = {}
    for nm, pol in (("先到先处理", "fifo"), ("严格优先级", "strict"), ("优先级，为批量保留一成", "reserve")):
        rs = [simulate_ingest(6000, {"紧急通告": 0.5, "常规修订": 560.0}, 600.0, pol, 0.1, 24.0, s) for s in range(10)]; R[nm] = {k: {m: round(float(np.mean([r[k][m] for r in rs])), 1) for m in ("p50", "p95", "最长")} for k in ("紧急通告", "常规修订", "批量导入")}
    done["ch18"] = R
out = {**(json.loads(f.read_text()) if f.exists() else {}), **done}; f.write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(done, ensure_ascii=False, indent=1))

"""第 3 章补充实验：等预算比较、改动影响面、表格表头重复。用法：python scripts/exp_chunking_extras.py"""
import json, random, re, statistics, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prag.chunking.impact import cut_probability, reembed_ratio
from prag.chunking.splitters import split_fixed, split_recursive, split_sections
from prag.chunking.tables import split_table
from prag.corpus import load_corpus
from prag.corpus.long_docs import build_long_manuals
from prag.retrieval import BM25Index
docs = load_corpus("data/corpus"); L = build_long_manuals(docs); out = {}
SP = {"固定 100": lambda t: split_fixed(t, 100), "固定 200": lambda t: split_fixed(t, 200), "固定 200 加 40": lambda t: split_fixed(t, 200, 40), "固定 400": lambda t: split_fixed(t, 400),
      "固定 400 加 80": lambda t: split_fixed(t, 400, 80), "固定 800": lambda t: split_fixed(t, 800), "递归 400": lambda t: split_recursive(t, 400), "按节": lambda t: [s for s, _ in split_sections(t)]}
# ---- 等预算 ----
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu"); P = "为这个句子生成表示以用于检索相关文章："
by = {d.doc_id: d for d in docs}
qs = []
for ld in L:
    for did, (a, b) in ld.section_spans.items():
        d = by[did]; item = d.title.split("节 ")[1]; sec = ld.doc.text[a:b]
        s1 = re.search(r"[^。\n]*周期为每[^。]*。", sec).group(0); s2 = re.search(r"[^。\n]*粉尘[^。]*。", sec).group(0)
        qs.append((ld.doc.doc_id, f"粉尘浓度 0.8 mg/m³ 时，{d.model} 的{item}周期是多少？", s1, s2, item))
qv = m.encode([P + q[1] for q in qs], normalize_embeddings=True)
grid = {}
for name, sp in SP.items():
    rows = [(ld.doc.doc_id, a, b, ld.doc.text[a:b]) for ld in L for a, b in sp(ld.doc.text)]
    V = m.encode([f"{next(x for x in L if x.doc.doc_id == r[0]).doc.title}｜{r[3]}" for r in rows], normalize_embeddings=True)
    avg = statistics.mean(len(r[3]) for r in rows); res = {"块数": len(rows), "平均块长": round(avg)}
    for budget in (400, 800, 1600):
        full = both = used = 0
        for (doc, q, s1, s2, item), v in zip(qs, qv):
            idx = [i for i, r in enumerate(rows) if r[0] == doc]           # 已按型号与版本过滤
            order = sorted(idx, key=lambda i: -float(V[i] @ v)); tot = 0; sel = []
            for i in order:
                n = len(rows[i][3])
                if tot + n > budget and sel: break
                sel.append(i); tot += n
                if tot >= budget: break
            spans = sorted((rows[i][1], rows[i][2]) for i in sel); merged = []
            for a, b in spans:
                if merged and a <= merged[-1][1]: merged[-1][1] = max(b, merged[-1][1])
                else: merged.append([a, b])
            t = next(x for x in L if x.doc.doc_id == doc).doc.text; ctx = [t[a:b] for a, b in merged]
            f1, f2 = any(s1 in c for c in ctx), any(s2 in c for c in ctx); full += f1; both += f1 and f2; used += tot
        res[f"预算 {budget}"] = {"周期句": round(full / len(qs), 3), "周期句与条件句": round(both / len(qs), 3), "平均用量": round(used / len(qs))}
    grid[name] = res
out["budget"] = {"n": len(qs), "grid": grid}
# ---- 改动影响面 ----
rng = random.Random(5); ed = {"文首插入一句": lambda t: t.replace("\n\n## ", "\n\n本手册自发布之日起执行。\n\n## ", 1),
      "中间一节改一个数值": lambda t: re.sub(r"(第3节.*?每 )(\d+)( 小时)", lambda g: g[1] + str(int(g[2]) + 500) + g[3], t, count=1, flags=re.S), "末尾追加一段": lambda t: t + "\n附：本手册由技术服务部负责解释。\n"}
imp = {}
for name in ("固定 200", "固定 400", "递归 400", "按节"):
    imp[name] = {}
    for e, f in ed.items():
        a = b = 0
        for ld in L:
            x, y = reembed_ratio(ld.doc.text, f(ld.doc.text), SP[name]); a += x; b += y
        imp[name][e] = [a, b, round(a / b, 3)]
out["impact"] = imp
# ---- 跨界概率 ----
s1s = [len(q[2]) for q in qs]; both = []
for q in qs:
    t = next(x for x in L if x.doc.doc_id == q[0]).doc.text
    a = t.index(q[2]); b = t.index(q[3], a) + len(q[3]); both.append(b - a)
out["span"] = {"周期句": [min(s1s), int(np.median(s1s)), max(s1s)], "周期句到条件句": [min(both), int(np.median(both)), max(both)]}
out["cut"] = {f"{s}/{o}": {"周期句": round(cut_probability(int(np.median(s1s)), s, o), 3), "到条件句": round(cut_probability(int(np.median(both)), s, o), 3)} for s, o in ((200, 0), (200, 40), (400, 0), (400, 80), (800, 0))}
# ---- 表格 ----
tabs = []
r2 = random.Random(9); parts = [f"{a}{b}" for a in ("前", "后", "左", "右", "上", "下") for b in ("端盖螺栓", "轴承座螺栓", "支架螺栓", "护罩螺钉")]
for mdl in sorted({d.model for d in docs}):
    rows = "\n".join(f"| {p} | {r2.randrange(20, 300, 5)} N·m | M{r2.choice([8, 10, 12, 16, 20, 24])} | {r2.choice([3, 6, 12])} 个月 |" for p in parts)
    tabs.append((mdl, f"{mdl} 紧固件参数总表", "| 部位 | 紧固扭矩 | 螺栓规格 | 复紧周期 |\n|---|---|---|---|\n" + rows))
tb = {}
for name, rep, mr in (("整表一块", True, 99), ("每 6 行一块，不重复表头", False, 6), ("每 6 行一块，重复表头与标题", True, 6), ("每 3 行一块，重复表头与标题", True, 3)):
    ch = [(mdl, x) for mdl, t, md in tabs for x in split_table(md, t, mr, rep)]
    ix = BM25Index([x for _, x in ch]); V = m.encode([x for _, x in ch], normalize_embeddings=True); n = hb = hd = ok = 0
    for mdl, t, md in tabs:
        for p in parts[::3]:
            for col in ("紧固扭矩", "复紧周期"):
                q = f"{mdl} 的{p}{col}是多少？"; g = {i for i, (mm, x) in enumerate(ch) if mm == mdl and f"| {p} |" in x}; n += 1
                b = ix.search(q, 1)[0].idx; d = int(np.argmax(V @ m.encode(P + q, normalize_embeddings=True))) if n % 4 == 0 else None
                hb += b in g; ok += b in g and col in ch[b][1]
                if d is not None: hd += d in g
    tb[name] = {"块数": len(ch), "BM25 首位含该行": round(hb / n, 3), "首位含该行且含列名": round(ok / n, 3), "稠密首位含该行": round(hd / (n // 4), 3), "n": n, "平均字符": round(statistics.mean(len(x) for _, x in ch))}
out["table"] = tb
Path("runs/chunking_extras.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

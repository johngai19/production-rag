"""第 2 章补充实验：按栏间空白分栏后排序，与文本层默认顺序、坐标排序比较阅读顺序得分。"""
import json, re, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_compare import reading_order
from prag.corpus import load_corpus
from prag.parsing.columns import extract_by_column
from prag.parsing.pdf_text import extract_text_layer, normalize_text
from prag.parsing.render import render_pdf, render_two_column
docs = load_corpus("data/corpus"); proc = [d for d in docs if d.doc_type == "procedure"][:24]; man = [d for d in docs if d.doc_type == "manual"][::9][:12]; out = {}
for order in ("column", "row"):
    r = {"默认顺序": [], "坐标排序": [], "分栏后排序": []}
    for d in proc:
        p = str(render_two_column(d.text, f"runs/parse_work/two_col_{order}/{d.doc_id}.pdf", order))
        for k, t in (("默认顺序", extract_text_layer(p)), ("坐标排序", extract_text_layer(p, sort=True)), ("分栏后排序", normalize_text(extract_by_column(p)))): r[k].append(reading_order(d.text, t))
    out[order] = {k: round(statistics.mean(v), 3) for k, v in r.items()}
s = []
for d in man:
    p = str(render_pdf(d.text, f"runs/parse_work/native/{d.doc_id}.pdf")); s.append(reading_order(d.text, normalize_text(extract_by_column(p))))
out["单栏文档经分栏函数"] = round(statistics.mean(s), 3); out["n"] = [len(proc), len(man)]
Path("runs/columns.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out, ensure_ascii=False))

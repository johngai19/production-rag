"""解析路线对照：文本层、文本层（坐标排序）、版面分析（Docling）、OCR（RapidOCR）。

在四种版式上分别度量：
  原生单栏 PDF —— 探针通过率与平均命中率
  表格 PDF —— 表格行保真率
  双栏 PDF（两种内容写入顺序）—— 阅读顺序得分（原文句子在产物中完整连续出现的比例）
  扫描件（三档成像质量）—— 字符错误率与探针通过率

用法：python scripts/parse_compare.py --out runs/parse_compare.json [--docling]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prag.corpus import load_corpus  # noqa: E402
from prag.parsing import check_extraction, row_fidelity, char_error_rate  # noqa: E402
from prag.parsing.pdf_text import extract_text_layer, normalize_text, EmptyTextLayerError  # noqa: E402
from prag.parsing.render import render_pdf, render_two_column, render_scanned, parse_markdown  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sample_docs(docs, per_type: int):
    out = []
    for t in ("manual", "procedure", "notice"):
        sub = [d for d in docs if d.doc_type == t]
        step = max(1, len(sub) // per_type)
        out += sub[::step][:per_type]
    return out


def body_sentences(md: str) -> list[str]:
    body = "".join(b.text for b in parse_markdown(md) if b.kind == "body")
    return [s for s in re.split(r"(?<=。)", body) if len(s) > 6]


def reading_order(md: str, text: str) -> float:
    got = re.sub(r"\s+", "", text)
    sents = body_sentences(md)
    return sum(1 for s in sents if re.sub(r"\s+", "", s) in got) / len(sents)


def table_rows(md: str) -> list[tuple[str, str, str]]:
    """把 Markdown 表格转成（行标识, 列名, 单元格值）三元组：第一列为行标识。"""
    for b in parse_markdown(md):
        if b.kind == "table" and b.rows:
            header, *rows = b.rows
            return [(r[0], header[j], r[j]) for r in rows for j in range(1, len(header))]
    raise ValueError("文档中没有表格")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default="runs/parse_work")
    ap.add_argument("--out", default="runs/parse_compare.json")
    ap.add_argument("--per-type", type=int, default=6)
    ap.add_argument("--docling", action="store_true", help="同时运行版面分析路线（较慢）")
    args = ap.parse_args()
    work = Path(args.work)

    routes = {
        "text": lambda p: extract_text_layer(p),
        "text_sorted": lambda p: extract_text_layer(p, sort=True),
    }
    if args.docling:
        from prag.parsing.layout import convert_to_markdown
        routes["docling"] = lambda p: normalize_text(convert_to_markdown(p))
    from prag.parsing.ocr import OcrPipeline
    ocr = OcrPipeline(dpi=300)
    routes["ocr"] = lambda p: "\n".join(pg.text for pg in ocr.run(p))

    def run(route, path):
        try:
            return routes[route](str(path))
        except EmptyTextLayerError:
            return ""

    docs = load_corpus(ROOT / "data/corpus")
    native = sample_docs(docs, args.per_type)
    tables = sorted((ROOT / "data/special").glob("TAB-*.md"))
    result: dict = {"native": {}, "table": {}, "two_column": {}, "scanned": {}, "seconds": {}}

    # 1. 原生单栏
    for r in routes:
        t0 = time.perf_counter()
        rows = []
        for d in native:
            pdf = render_pdf(d.text, work / "native" / f"{d.doc_id}.pdf")
            rows.append(check_extraction(d.doc_id, d.text, run(r, pdf)))
        result["seconds"][f"native/{r}"] = round(time.perf_counter() - t0, 1)
        result["native"][r] = {
            "n": len(rows), "pass_rate": sum(x["ok"] for x in rows) / len(rows),
            "value_recall": statistics.mean(x["probe_recall"].get("value", 1.0) for x in rows),
            "model_recall": statistics.mean(x["probe_recall"].get("model", 1.0) for x in rows),
        }
    # 2. 表格
    for r in routes:
        scores = []
        for p in tables:
            md = p.read_text(encoding="utf-8")
            pdf = render_pdf(md, work / "table" / f"{p.stem}.pdf")
            scores.append(row_fidelity(table_rows(md), run(r, pdf)))
        result["table"][r] = {"n": len(scores), "row_fidelity": statistics.mean(scores),
                              "perfect_tables": sum(s == 1.0 for s in scores)}
    # 3. 双栏
    two_col_docs = [d for d in docs if d.doc_type == "procedure"][:args.per_type]
    for order in ("column", "row"):
        for r in routes:
            scores = []
            for d in two_col_docs:
                pdf = render_two_column(d.text, work / f"two_col_{order}" / f"{d.doc_id}.pdf", order)
                scores.append(reading_order(d.text, run(r, pdf)))
            result["two_column"][f"{order}/{r}"] = statistics.mean(scores)
    # 4. 扫描件
    for q in ("good", "fair", "poor"):
        for r in routes:
            cers, oks = [], []
            for d in native[: args.per_type]:
                src = render_pdf(d.text, work / "native" / f"{d.doc_id}.pdf")
                scan = render_scanned(src, work / f"scan_{q}" / f"{d.doc_id}.pdf", q)
                text = run(r, scan)
                ref = "".join(b.text for b in parse_markdown(d.text))
                cers.append(char_error_rate(ref, text) if text else 1.0)
                oks.append(check_extraction(d.doc_id, d.text, text)["ok"])
            result["scanned"][f"{q}/{r}"] = {"cer": round(statistics.mean(cers), 4),
                                             "pass_rate": sum(oks) / len(oks)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

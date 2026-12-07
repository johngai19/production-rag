#!/usr/bin/env python3
"""把 240 篇基础语料扩增到一万篇量级，供第 5 章规模化实验使用。

扩增方法（正文第 5 章交代同一口径）：
- 同文档多版本：每篇基础文档派生多个版本（V2.1 / V3.0 / V3.1 / V4.0），
  版本号、生效日期与文档编号随之替换，正文其余内容不变。
- 多型号变体：型号代码按系列扩展（在基础型号后加系列后缀），例如
  HY-K55 派生 HY-K55A、HY-K55B 等，正文中的型号字符串同步替换。
- 区域字段：按固定轮转给每篇文档附加区域元数据（华东/华南/华北/西南），
  用于构造不同选择性的过滤条件；区域只进元数据，不改正文。

输出为单个 JSONL：每行含 id、text 与 meta（product、version、kind、
region、year、base_id）。固定随机种子，结果可复现。

用法：python expand_corpus.py --corpus corpus --out corpus-10k.jsonl
"""
import argparse
import json
import re
from pathlib import Path

VERSIONS = [("V2.1", "2025-03-01"), ("V3.0", "2026-01-15"),
            ("V3.1", "2026-04-01"), ("V4.0", "2026-09-01")]
SUFFIXES = ["", "A", "B", "C", "D", "E", "F", "G", "H", "J", "K"]
REGIONS = ["华东", "华南", "华北", "西南"]
MODEL_RE = re.compile(r"HY-[KBD]\d+")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--out", default="corpus-10k.jsonl")
    ap.add_argument("--target", type=int, default=10080)
    args = ap.parse_args()

    docs = []
    for p in sorted(Path(args.corpus).rglob("*.md")):
        text = p.read_text(encoding="utf-8")
        m = re.search(r"版本：(V[\d.]+)　生效日期：(\d{4})-\d{2}-\d{2}", text)
        kind = {"manual": "手册", "procedure": "规程", "notice": "通告"}[p.parent.name]
        model = MODEL_RE.search(text).group(0)
        docs.append({"base_id": p.stem, "text": text, "kind": kind,
                     "model": model, "version": m.group(1), "year": int(m.group(2))})

    rows, n = [], 0
    done = False
    for suffix in SUFFIXES:
        if done:
            break
        for ver, eff in VERSIONS:
            if done:
                break
            for d in docs:
                model = d["model"] + suffix if suffix else d["model"]
                text = d["text"].replace(d["model"], model)
                text = text.replace(f"版本：{d['version']}", f"版本：{ver}")
                text = re.sub(r"生效日期：\d{4}-\d{2}-\d{2}", f"生效日期：{eff}", text)
                new_id = f"{d['base_id']}-{suffix or '0'}{ver.replace('.', '')}"
                text = text.replace(d["base_id"], new_id)
                rows.append({
                    "id": new_id, "text": text,
                    "meta": {"product": model, "version": ver, "kind": d["kind"],
                             "region": REGIONS[n % len(REGIONS)],
                             "year": int(eff[:4]), "base_id": d["base_id"]},
                })
                n += 1
                if n >= args.target:
                    done = True
                    break

    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} docs -> {args.out}")


if __name__ == "__main__":
    main()

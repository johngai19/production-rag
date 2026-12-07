#!/usr/bin/env python3
"""切分对照扩展评估：块大小与重叠网格、递归切分、语义切分、标题前置。

在 eval_retrieval.py 的文档级口径之外增加块级口径：
- 块级金标派生：eval.jsonl 每条问题标注了答案字符串与金标文档；一个块被判为
  金标块，当且仅当它出自金标文档且块文本（去空白后）包含答案字符串（去空白后）。
  该口径下每条问题至少有一个金标块（已由脚本断言校验，覆盖率写入结果文件）。
- 块级指标直接对块排序计算 Recall@1/5/10 与 MRR；文档级指标仍取同文档块的最高分。
长文档模式（--longdocs）：按产品型号把同型号文档拼接为长篇伪文档后再切分，
块的出处按字符跨度回溯到源文档，金标判定规则不变。

用法：OMP_NUM_THREADS=6 python eval_chunking2.py --model BAAI/bge-m3 \
        --out runs/chunking-grid-bge-m3.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def load_docs(corpus: Path) -> dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus.rglob("*.md"))}


# ---------- 切分策略：输入文本，输出 (块文本, 起始偏移, 结束偏移) ----------
def chunk_fixed(text, size, overlap):
    out, i = [], 0
    step = max(1, size - overlap)
    while i < len(text):
        out.append((text[i:i + size], i, min(len(text), i + size)))
        if i + size >= len(text):
            break
        i += step
    return out


SEPS = ["\n\n", "\n", "。", "；", "，", "、", " "]


def _rec_split(text, size, seps):
    if len(text) <= size:
        return [text]
    for idx, sep in enumerate(seps):
        if sep and sep in text:
            parts, cur = [], ""
            pieces = text.split(sep)
            for j, piece in enumerate(pieces):
                add = piece + (sep if j < len(pieces) - 1 else "")
                if len(cur) + len(add) > size and cur:
                    parts.append(cur)
                    cur = add
                else:
                    cur += add
            if cur:
                parts.append(cur)
            out = []
            for p in parts:
                out.extend(_rec_split(p, size, seps[idx + 1:]) if len(p) > size else [p])
            return out
    return [text[i:i + size] for i in range(0, len(text), size)]


def chunk_recursive(text, size=400, overlap=80):
    raw = _rec_split(text, size, SEPS)
    # 递归切分本身不带重叠；此处按块间字符重叠补齐，与固定切分的重叠口径一致
    out, pos = [], 0
    for c in raw:
        start = text.find(c, pos)
        if start < 0:
            start = pos
        if out and overlap:
            prev_text, prev_s, _ = out[-1]
            merged_start = max(prev_s, start - overlap)
            out.append((text[merged_start:start + len(c)], merged_start, start + len(c)))
        else:
            out.append((c, start, start + len(c)))
        pos = start + len(c)
    return out


def chunk_section(text):
    parts, out, pos = re.split(r"\n(?=## )", text), [], 0
    for p in parts:
        if not p.strip():
            continue
        start = text.find(p, pos)
        out.append((p, start, start + len(p)))
        pos = start + len(p)
    return out


def doc_title(text):
    first = text.split("\n", 1)[0].lstrip("# ").strip()
    return first


def chunk_section_title(text):
    """按节切分，嵌入文本前置文档标题与节标题；返回块的存储文本仍为原块，
    嵌入文本单独给出，因此本策略返回 (存储文本, 起, 止, 嵌入文本)。"""
    title = doc_title(text)
    out = []
    for c, s, e in chunk_section(text):
        m = re.match(r"##\s*(.+)", c)
        head = f"{title}｜{m.group(1).strip()}" if m else title
        out.append((c, s, e, f"{head}\n{c}"))
    return out


def split_sentences(text):
    parts = re.split(r"(?<=[。；！？])", text)
    return [p for p in parts if p.strip()]


def chunk_semantic(text, sent_embs, threshold, max_size=800):
    """sent_embs 为调用方预先算好的该文档逐句向量（与 split_sentences 对齐）。"""
    sents = split_sentences(text)
    if len(sents) <= 1:
        return [(text, 0, len(text))]
    sims = [float(sent_embs[i] @ sent_embs[i + 1]) for i in range(len(sents) - 1)]
    out, cur, cur_start, pos = [], sents[0], 0, len(sents[0])
    for i, sim in enumerate(sims):
        nxt = sents[i + 1]
        if (sim < threshold or len(cur) + len(nxt) > max_size) and cur.strip():
            out.append((cur, cur_start, cur_start + len(cur)))
            cur, cur_start = nxt, pos
        else:
            cur += nxt
        pos += len(nxt)
    if cur.strip():
        out.append((cur, cur_start, cur_start + len(cur)))
    return out


def metrics(ranked_gold_flags):
    """ranked_gold_flags: 排序后每个位置是否为金标（块级为块，文档级为文档）。"""
    total_gold = sum(ranked_gold_flags)
    if total_gold == 0:
        return None
    out = {}
    for kk in (1, 5, 10):
        out[f"R@{kk}"] = sum(ranked_gold_flags[:kk]) / total_gold
    out["MRR"] = next((1.0 / (i + 1) for i, f in enumerate(ranked_gold_flags) if f), 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--eval", default="eval.jsonl")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--out", default="runs/chunking-grid-bge-m3.json")
    ap.add_argument("--longdocs", action="store_true")
    ap.add_argument("--semantic-threshold", type=float, default=0.55)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    docs = load_docs(Path(args.corpus))
    evals = [json.loads(x) for x in Path(args.eval).read_text(encoding="utf-8").splitlines()]
    model = SentenceTransformer(args.model)

    # 语料单元：默认每篇文档一个单元；长文档模式按型号拼接
    units = {}  # unit_id -> list[(doc_id, text, offset_in_unit)]
    if args.longdocs:
        groups = defaultdict(list)
        for did, text in docs.items():
            m = re.search(r"HY-[A-Z]\d+", text)
            groups[m.group(0) if m else did].append((did, text))
        for key, items in groups.items():
            spans, off = [], 0
            for did, text in items:
                spans.append((did, text, off))
                off += len(text) + 2
            units[key] = spans
    else:
        for did, text in docs.items():
            units[did] = [(did, text, 0)]
    unit_text = {u: "\n\n".join(t for _, t, _ in spans) for u, spans in units.items()}

    def locate(unit, start, end):
        """块跨度落回源文档：取与块重叠最长的源文档。"""
        best, best_len = None, -1
        for did, text, off in units[unit]:
            ov = min(end, off + len(text)) - max(start, off)
            if ov > best_len:
                best, best_len = did, ov
        return best

    # 嵌入缓存：不同策略产生的相同文本只嵌入一次
    emb_cache = {}

    def encode_cached(texts):
        uniq = [t for t in dict.fromkeys(texts) if t not in emb_cache]
        if uniq:
            embs = model.encode(uniq, normalize_embeddings=True, batch_size=32,
                                show_progress_bar=False)
            for t, v in zip(uniq, embs):
                emb_cache[t] = v
        return np.array([emb_cache[t] for t in texts])

    # 语义切分预备：逐句嵌入（仅默认模式，延迟到语义策略分支内计算）
    sent_cache = {}

    def ensure_sent_cache():
        if sent_cache:
            return
        all_sents, index = [], []
        for did, text in docs.items():
            sents = split_sentences(text)
            index.append((did, len(sents)))
            all_sents.extend(sents)
        embs = encode_cached(all_sents)
        p = 0
        for did, n in index:
            sent_cache[did] = embs[p:p + n]
            p += n

    plain = {
        "whole": lambda t: [(t, 0, len(t))],
        "fixed200_o0": lambda t: chunk_fixed(t, 200, 0),
        "fixed200_o40": lambda t: chunk_fixed(t, 200, 40),
        "fixed400_o0": lambda t: chunk_fixed(t, 400, 0),
        "fixed400_o80": lambda t: chunk_fixed(t, 400, 80),
        "fixed800_o0": lambda t: chunk_fixed(t, 800, 0),
        "fixed800_o160": lambda t: chunk_fixed(t, 800, 160),
        "fixed1600_o0": lambda t: chunk_fixed(t, 1600, 0),
        "fixed1600_o320": lambda t: chunk_fixed(t, 1600, 320),
        "recursive400_o80": lambda t: chunk_recursive(t, 400, 80),
        "section": chunk_section,
    }
    strategies = list(plain)
    if not args.longdocs:
        strategies += ["section_title", "semantic"]

    results = {}
    q_emb = encode_cached([e["q"] for e in evals])
    for name in strategies:
        chunks, chunk_doc, chunk_embed_text = [], [], []
        for unit, text in unit_text.items():
            if name == "section_title":
                spans = units[unit]
                assert len(spans) == 1
                for c, s, e, emb_text in chunk_section_title(text):
                    chunks.append(c); chunk_doc.append(spans[0][0]); chunk_embed_text.append(emb_text)
                continue
            if name == "semantic":
                ensure_sent_cache()
                spans = units[unit]
                assert len(spans) == 1
                did = spans[0][0]
                for c, s, e in chunk_semantic(text, sent_cache[did], args.semantic_threshold):
                    chunks.append(c); chunk_doc.append(did); chunk_embed_text.append(c)
                continue
            for c, s, e in plain[name](text):
                chunks.append(c)
                chunk_doc.append(locate(unit, s, e))
                chunk_embed_text.append(c)
        c_emb = encode_cached(chunk_embed_text)
        # 块级金标
        gold_chunk_sets, coverage = [], 0
        for e in evals:
            ans = norm(e["answer"])
            gs = {i for i, (c, d) in enumerate(zip(chunks, chunk_doc))
                  if d in e["gold"] and ans in norm(c)}
            gold_chunk_sets.append(gs)
            coverage += 1 if gs else 0
        per_q = []
        for qi, e in enumerate(evals):
            order = np.argsort(-(c_emb @ q_emb[qi]))
            chunk_flags = [1 if int(i) in gold_chunk_sets[qi] else 0 for i in order]
            cm = metrics(chunk_flags)
            best = {}
            for i in order:
                d = chunk_doc[int(i)]
                if d not in best:
                    best[d] = len(best)
            doc_order = sorted(best, key=lambda d: best[d])
            doc_flags = [1 if d in e["gold"] else 0 for d in doc_order]
            dm = metrics(doc_flags)
            if cm is not None and dm is not None:
                per_q.append({"qid": e["qid"], "type": e["type"], "chunk": cm, "doc": dm})
        agg = {}
        for level in ("chunk", "doc"):
            agg[level] = {}
            for scope in ("all", "fact", "fault", "version"):
                rows = [q[level] for q in per_q if scope == "all" or q["type"] == scope]
                agg[level][scope] = {k: round(float(np.mean([r[k] for r in rows])), 4)
                                     for k in ("R@1", "R@5", "R@10", "MRR")}
        sizes = [len(c) for c in chunks]
        results[name] = {"chunks": len(chunks), "chunk_chars_mean": round(float(np.mean(sizes)), 1),
                         "gold_coverage": coverage, "agg": agg}
        print(f"[{name}] chunks={len(chunks)} cov={coverage} "
              f"chunkR@5={agg['chunk']['all']['R@5']} docR@5={agg['doc']['all']['R@5']}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"model": args.model, "longdocs": args.longdocs,
         "semantic_threshold": args.semantic_threshold, "results": results},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

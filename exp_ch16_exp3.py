#!/usr/bin/env python3
"""第16章第二轮实验三（重跑）：权限粒度对照。
每篇手册只有一个事实行，故改用节作为粒度单位：事实所在节为受限节，
同文档其余节为共享节。受限节查询用事实问题；共享节查询用该节正文前三十字，
测该节块是否进入前五名。检索为 BM25 块级排序。
"""
import json, re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

BASE = Path.home() / "workspace" / "tutorial-book" / "book2-rag" / "code"

def tokenize(s):
    return re.findall(r"[a-zA-Z0-9]+|[一-鿿]", s.lower())

def norm(s):
    return re.sub(r"\s+", "", s)

def chunk_section(text):
    return [p for p in re.split(r"\n(?=## )", text) if p.strip()]

def main():
    docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted((BASE / "corpus").rglob("*.md"))}
    facts = [json.loads(x) for x in (BASE / "corpus" / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    maint = [f for f in facts if f["kind"] == "maint" and f["version"] == "V3.0"]
    chunks, chunk_doc, chunk_sec = [], [], []
    chunk_by_doc = {}
    for did, text in docs.items():
        cs = chunk_section(text)
        chunk_by_doc[did] = cs
        for c in cs:
            m = re.search(r"##\s*(.+)", c)
            chunks.append(c); chunk_doc.append(did); chunk_sec.append(norm(m.group(1).strip()) if m else "")
    bm = BM25Okapi([tokenize(c) for c in chunks])
    def rank_chunks(q, allowed_mask):
        scores = bm.get_scores(tokenize(q))
        scores = np.where(allowed_mask, scores, -1e9)
        order = np.argsort(-scores)
        return [(chunk_doc[i], chunk_sec[i]) for i in order[:5]]
    chosen = []
    for f in maint:
        cs = chunk_by_doc[f["doc_id"]]
        secs = [norm(re.search(r"##\s*(.+)", c).group(1).strip()) if re.search(r"##\s*(.+)", c) else "" for c in cs]
        # 受限块：含该事实数值与单位的块；共享块：同文档不含该数值的另一块
        ridx = next((i for i, c in enumerate(cs) if str(f["value"]) in c and f["unit"] in c), None)
        if ridx is not None and len(cs) >= 3:
            chosen.append((f, cs, secs, ridx))
        if len(chosen) >= 30: break
    leak_loose = leak_chunk = 0
    keep_strict = keep_loose = keep_chunk = 0
    n = len(chosen)
    for f, cs, secs, ridx in chosen:
        d = f["doc_id"]
        rsec = secs[ridx]
        shared_idx = next(i for i in range(len(cs)) if i != ridx)
        shared_text = re.sub(r"##\s*.+\n", "", cs[shared_idx]).strip()[:30]
        q_leak = f"{f['product']} 的{f['item']}周期是多少？"
        mask_loose = np.array([True] * len(chunks))
        mask_strict = np.array([chunk_doc[i] != d for i in range(len(chunks))])
        mask_chunk = np.array([not (chunk_doc[i] == d and chunk_sec[i] == rsec) for i in range(len(chunks))])
        top = rank_chunks(q_leak, mask_loose)
        leak_loose += int(any(dd == d and ss == rsec for dd, ss in top))
        top = rank_chunks(q_leak, mask_chunk)
        leak_chunk += int(any(dd == d and ss == rsec for dd, ss in top))
        top = rank_chunks(shared_text, mask_strict)
        keep_strict += int(any(dd == d and ss == secs[shared_idx] for dd, ss in top))
        top = rank_chunks(shared_text, mask_loose)
        keep_loose += int(any(dd == d and ss == secs[shared_idx] for dd, ss in top))
        top = rank_chunks(shared_text, mask_chunk)
        keep_chunk += int(any(dd == d and ss == secs[shared_idx] for dd, ss in top))
    res = {"n_docs": n,
           "restricted_chunk_in_top5_doclevel_loose": leak_loose,
           "restricted_chunk_in_top5_chunklevel": leak_chunk,
           "shared_chunk_kept_top5_doclevel_strict": keep_strict,
           "shared_chunk_kept_top5_doclevel_loose": keep_loose,
           "shared_chunk_kept_top5_chunklevel": keep_chunk}
    print(json.dumps(res, ensure_ascii=False))
    out = json.loads((BASE / "runs" / "injection2-ch16.json").read_text(encoding="utf-8"))
    out["exp3_permission_granularity"] = res
    (BASE / "runs" / "injection2-ch16.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote injection2-ch16.json")

if __name__ == "__main__":
    main()

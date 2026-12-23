"""入库检查用的度量：探针命中率、表格行保真率与字符错误率。

探针是从原文中按规则抽出的高信息量字符串（数值加单位、文档编号、型号），
用来检查事实是否在解析产物中留存；行保真率检查表格的每一行在解析产物中
是否仍以「行标识、列标识、数值」三者共现的形态存在；字符错误率用于 OCR
产物，衡量识别文本与原文之间的编辑距离。
"""

from __future__ import annotations

import re

# 数值加单位：周期、扭矩、压力、浓度、电阻、长度、功率、时间
PROBE_RE = re.compile(r"\d+(?:\.\d+)?\s?(?:小时|个月|分钟|N·m|MPa|MΩ|Ω|mm|毫米|mg/m³|kW|dB\(A\)|%)")
DOC_ID_RE = re.compile(r"\b(?:MAN|PRO|NOT|TAB|LST|CLU)-\d{3}\b")
MODEL_RE = re.compile(r"\bHY-[A-Z]\d+\b")

_SPACE = re.compile(r"\s+")


def _norm(text: str) -> str:
    """空白归一化：探针与产物都去掉全部空白后再比较，避免换行与空格造成假阴性。"""
    return _SPACE.sub("", text)


def extract_probes(text: str, kinds: tuple[str, ...] = ("value", "doc_id", "model")) -> dict[str, list[str]]:
    """按类别从原文抽取探针。三类分别统计，合并统计会掩盖某一类的整体丢失。"""
    out: dict[str, list[str]] = {}
    if "value" in kinds:
        out["value"] = sorted(set(PROBE_RE.findall(text)))
    if "doc_id" in kinds:
        out["doc_id"] = sorted(set(DOC_ID_RE.findall(text)))
    if "model" in kinds:
        out["model"] = sorted(set(MODEL_RE.findall(text)))
    return out


def check_extraction(doc_id: str, original: str, extracted: str) -> dict:
    """比较原文与解析产物，返回逐类探针命中率与是否通过。

    通过条件：产物非空，且每一类探针全部命中。原文某一类没有探针时该类不参与判定。
    """
    probes = extract_probes(original)
    got = _norm(extracted)
    recall = {}
    for kind, items in probes.items():
        if items:
            recall[kind] = sum(1 for p in items if _norm(p) in got) / len(items)
    ok = bool(got) and all(v == 1.0 for v in recall.values())
    return {"doc_id": doc_id, "chars": len(got), "probe_recall": recall, "ok": ok}


def _table_rows(lines: list[str]) -> list[dict[str, str]]:
    """从产物中找出管道符表格，返回每个数据行的 {表头: 单元格} 映射。"""
    out: list[dict[str, str]] = []
    header: list[str] | None = None
    for line in lines + [""]:
        if line.strip().startswith("|"):
            cells = [_norm(c) for c in line.strip().strip("|").split("|")]
            if all(set(c) <= {"-", ":"} for c in cells):
                continue
            if header is None or all(not h for h in header):
                header = cells          # 第一行（或空表头之后的第一行）当表头
            else:
                out.append(dict(zip(header, cells)))
        else:
            header = None
    return out


def row_fidelity(rows: list[tuple[str, str, str]], extracted: str) -> float:
    """表格行保真率：rows 为（行标识, 列名, 数值）三元组列表。

    一行在产物中算作保住，须满足以下任一条件：
    1. 产物中有管道符表格，某个数据行含该行标识，且该行在「列名」那一列的单元格等于数值；
    2. 产物中某一行文字同时含行标识、列名与数值，且不含其他行的行标识
       （按行渲染的陈述句满足此条；整张表压成一行时多个行标识挤在一起，不算保住）。
    只在全文范围内找到三个字符串不算保真，因为无法证明三者属于同一行。
    """
    if not rows:
        raise ValueError("rows 不能为空")
    lines = [l for l in extracted.splitlines() if l.strip()]
    table = _table_rows(lines)
    plain = [_norm(l) for l in lines if not l.strip().startswith("|")]
    keys = {_norm(k) for k, _, _ in rows}
    hit = 0
    for row_key, col_key, value in rows:
        k, c, v = _norm(row_key), _norm(col_key), _norm(value)
        in_table = any(k in r.values() and r.get(c) == v for r in table)
        in_line = any(k in l and c in l and v in l and not any(o in l for o in keys - {k}) for l in plain)
        hit += in_table or in_line
    return hit / len(rows)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(reference: str, hypothesis: str) -> float:
    """字符错误率 = 编辑距离 / 参考文本长度（均先做空白归一化）。"""
    ref, hyp = _norm(reference), _norm(hypothesis)
    if not ref:
        raise ValueError("参考文本为空")
    return _levenshtein(ref, hyp) / len(ref)

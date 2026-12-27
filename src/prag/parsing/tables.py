"""跨页表格的接续与合并单元格的展开。"""

from __future__ import annotations

from dataclasses import dataclass

Grid = list[list[str]]


@dataclass
class Fragment:
    page: int
    rows: Grid
    text_between: bool = False         # 与上一片段之间是否有正文段落


def _same(a: list[str], b: list[str]) -> bool:
    return [x.strip() for x in a] == [x.strip() for x in b]


def merge_fragments(frags: list[Fragment]) -> tuple[list[Grid], list[str]]:
    """列数相同、页码连续、之间没有正文，且表头相同或后一片段没有表头时才接续。返回表格与逐处判定的理由。"""
    tables: list[Grid] = []
    why: list[str] = []
    prev: Fragment | None = None
    for f in frags:
        reason = None
        if prev is None:
            reason = "首个片段"
        elif len(f.rows[0]) != len(tables[-1][0]):
            reason = "列数不同"
        elif f.page != prev.page + 1 or f.text_between:
            reason = "不相邻"
        elif not _same(f.rows[0], tables[-1][0]) and _looks_like_header(f.rows[0], f.rows[1:] or tables[-1][1:]):
            reason = "表头不同"
        if reason:
            tables.append([list(r) for r in f.rows])
            why.append(f"第 {f.page} 页：新表（{reason}）")
        else:
            body = f.rows[1:] if _same(f.rows[0], tables[-1][0]) else f.rows
            tables[-1] += [list(r) for r in body]
            why.append(f"第 {f.page} 页：接续 {len(body)} 行")
        prev = f
    return tables, why


def _looks_like_header(row: list[str], body: Grid) -> bool:
    """首行没有数字，而同列的数据行多半有数字，视为表头。"""
    def digits(r): return sum(any(c.isdigit() for c in x) for x in r)
    return bool(body) and digits(row) == 0 and sum(digits(r) > 0 for r in body) >= len(body) / 2


def fill_down(grid: Grid, cols: list[int]) -> Grid:
    """纵向合并单元格：空值继承上一行。第一行数据为空时不猜测，抛错。"""
    out = [list(r) for r in grid]
    for i in range(1, len(out)):
        for c in cols:
            if not out[i][c].strip():
                if i == 1:
                    raise ValueError(f"第 {c} 列的首个数据行为空，合并区域可能始于上一页")
                out[i][c] = out[i - 1][c]
    return out


def flatten_header(rows: Grid) -> list[str]:
    """两行表头展开为一行：横向合并的父列名向右继承，再与子列名相连。"""
    parent, child = [list(r) for r in rows]
    for i in range(1, len(parent)):
        if not parent[i].strip():
            parent[i] = parent[i - 1]
    return [p if not c.strip() or p == c else f"{p}/{c}" for p, c in zip(parent, child)]

"""大表按行组切分，每块重复表头与标题。"""

from __future__ import annotations

import re


def split_table(md: str, title: str, max_rows: int = 8, repeat_header: bool = True) -> list[str]:
    """md 是一张 Markdown 表格。返回的每一块都以标题开头；repeat_header=False 只用于对照。"""
    lines = [l for l in md.strip().splitlines() if l.startswith("|")]
    if len(lines) < 3 or not re.fullmatch(r"\|[\s:|\-]+\|", lines[1]):
        raise ValueError("不是带表头的 Markdown 表格")
    head, rows = lines[:2], lines[2:]
    out = []
    for i in range(0, len(rows), max_rows):
        part = rows[i:i + max_rows]
        body = [*head, *part] if repeat_header or i == 0 else part
        out.append(f"{title}\n\n" + "\n".join(body) if repeat_header or i == 0 else "\n".join(body))
    return out

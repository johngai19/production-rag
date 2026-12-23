"""Office 与 HTML 内容的入库处理。

表格类内容（Excel、Word 表格）按行渲染成带列名的陈述句，让行标识、
列标识与数值落在同一句话里；HTML 先去掉站点外框再抽正文。
"""

from __future__ import annotations

from typing import Sequence


class IncompleteRowError(ValueError):
    """表格行缺值。缺值整行报错，不生成残句。"""


def fill_merged_down(rows: list[dict], columns: Sequence[str]) -> list[dict]:
    """纵向合并单元格只有左上角有值，渲染前把空值向下填充（只填指定列）。"""
    out, last = [], {c: None for c in columns}
    for r in rows:
        r = dict(r)
        for c in columns:
            if r.get(c) in (None, ""):
                r[c] = last[c]
            else:
                last[c] = r[c]
        out.append(r)
    return out


def render_rows(rows: list[dict], template: str, required: Sequence[str]) -> list[str]:
    """按模板把表格行渲染成陈述句，并核对句数与行数。

    缺值判断用「is None 或空串」，数值 0 是合法值，不能用真值判断。
    """
    sentences = []
    for i, r in enumerate(rows):
        missing = [k for k in required if r.get(k) is None or r.get(k) == ""]
        if missing:
            raise IncompleteRowError(f"第 {i + 1} 行缺少 {missing}：{r}")
        sentences.append(template.format(**r))
    if len(sentences) != len(rows):  # 防御性对账：句数与源表行数必须一致
        raise RuntimeError("渲染句数与源表行数不一致")
    return sentences


def read_xlsx_rows(path: str, sheet: str | None = None) -> list[dict]:
    """读取 Excel 表，第一行为列名；合并区域只保留左上角的值（与 Excel 自身存储一致）。"""
    from openpyxl import load_workbook

    wb = load_workbook(path, data_only=True)
    ws = wb[sheet] if sheet else wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() for h in rows[0]]
    return [dict(zip(header, r)) for r in rows[1:] if any(v is not None for v in r)]


def html_to_markdown(path: str) -> str:
    """MarkItDown 转换：标题保留为 # 层级，但不剥离导航、侧栏与页脚。"""
    from markitdown import MarkItDown

    return MarkItDown().convert(path).markdown


def html_elements(path: str) -> list[tuple[str, str]]:
    """Unstructured 元素级切分：返回（类别, 文本）列表，标题在类别里而不在文本里。"""
    from unstructured.partition.html import partition_html

    return [(el.category, el.text) for el in partition_html(filename=path)]

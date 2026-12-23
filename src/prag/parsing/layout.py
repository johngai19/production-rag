"""版面分析路线（Docling）。

先用版面分析模型识别页面上的标题、段落、表格与图题，再组装成结构化
文档对象，可导出 Markdown 或逐单元格的表格结构。依赖较重、速度较慢，
换来的是标题层级与表格结构的保留；扫描件会自动走内置 OCR。
"""

from __future__ import annotations

from functools import lru_cache

from .pdf_text import normalize_text


@lru_cache(maxsize=1)
def _converter():
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


def convert_to_markdown(path: str, normalize: bool = True) -> str:
    """转换单个文件（PDF、DOCX、HTML 等）并导出 Markdown。

    原生 PDF 上 Docling 读取的是文本层，字体映射带来的兼容表意字符、特殊连字符
    会原样出现在输出中，默认做一次字符规范化（见 pdf_text.normalize_text）。
    """
    md = _converter().convert(path).document.export_to_markdown()
    return normalize_text(md) if normalize else md


def extract_tables(path: str) -> list[list[list[str]]]:
    """返回文档中每张表的单元格网格（行列表，每行为单元格文本列表）。

    逐单元格的结构比 Markdown 管道符文本更适合后续把表格行渲染成陈述句，
    不需要再从管道符文本反向解析。
    """
    result = _converter().convert(path)
    tables = []
    for table in result.document.tables:
        grid = table.data.grid
        tables.append([[normalize_text(cell.text) for cell in row] for row in grid])
    return tables

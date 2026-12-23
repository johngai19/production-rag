"""文本层提取路线（PyMuPDF）。

PDF 是版式格式，记录的是字符与它们在页面上的位置，不记录段落与标题。
文本层路线直接读取这些字符：速度快、依赖小，适合由 Word 或排版软件
生成的原生 PDF；扫描件没有文本层，这条路线拿不到任何内容。
"""

from __future__ import annotations

from dataclasses import dataclass

import re
import unicodedata

import pymupdf

# 部分字体的 ToUnicode 映射会把连字符映射成不换行连字符（U+2011）、把空格映射成
# 不换行空格（U+00A0）。外观一样，字符串比较却不相等，型号「HY-K75」因此检索不到。
_DASHES = re.compile("[\u2010\u2011\u2012\u2013\u2212\uFE63\uFF0D]")


def normalize_text(text: str) -> str:
    """提取产物的字符规范化：NFC 规范化，各类连字符统一为 '-'，不换行空格统一为空格。"""
    text = unicodedata.normalize("NFC", text)
    text = _DASHES.sub("-", text)
    return text.replace("\u00a0", " ").replace("\u202f", " ")


class EmptyTextLayerError(ValueError):
    """文档没有可提取的文本层（扫描件、纯图像页）。入库环节据此分流到 OCR。"""


def extract_text_layer(pdf_path: str, sort: bool = False, normalize: bool = True) -> str:
    """逐页读取文本层。全文为空时抛出 EmptyTextLayerError，而不是返回空串。

    sort=True 时按版面坐标重排（自上而下、自左而右）：横排表格的同一行
    单元格会落进同一文本行，但双栏正文会被逐行交错拼接，须按版式分别选用。
    """
    with pymupdf.open(pdf_path) as doc:
        if doc.needs_pass:
            raise PermissionError(f"文档已加密，需要口令：{pdf_path}")
        pages = [page.get_text(sort=sort) for page in doc]
    text = "\n".join(pages)
    if not text.strip():
        raise EmptyTextLayerError(f"文本层为空：{pdf_path}")
    return normalize_text(text) if normalize else text


@dataclass
class Span:
    text: str
    size: float
    bold: bool
    page: int
    bbox: tuple[float, float, float, float]


def iter_spans(pdf_path: str) -> list[Span]:
    """带字号、粗细与坐标读取文本片段（get_text("dict")）。"""
    spans: list[Span] = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for s in line["spans"]:
                        if s["text"].strip():
                            spans.append(Span(normalize_text(s["text"]), round(s["size"], 1),
                                              bool(s["flags"] & 16) or "Bold" in s["font"],
                                              page.number, tuple(s["bbox"])))
    return spans


def font_size_histogram(pdf_path: str) -> dict[float, int]:
    """按字号统计字符数，用来为某个来源校准标题阈值。"""
    hist: dict[float, int] = {}
    for s in iter_spans(pdf_path):
        hist[s.size] = hist.get(s.size, 0) + len(s.text)
    return dict(sorted(hist.items(), reverse=True))


def extract_with_headings(pdf_path: str, h1_min: float, h2_min: float) -> str:
    """按字号阈值恢复标题层级，输出 Markdown。

    h1_min、h2_min 须按来源分别校准（见 font_size_histogram）：同一阈值跨来源混用，
    会把另一套模板里的正文误判为标题，或把标题误判为正文。
    """
    out: list[str] = []
    for s in iter_spans(pdf_path):
        if s.size >= h1_min:
            out.append(f"# {s.text.strip()}")
        elif s.size >= h2_min:
            out.append(f"## {s.text.strip()}")
        elif out and not out[-1].startswith("#"):
            out[-1] += s.text
        else:
            out.append(s.text)
    return "\n\n".join(out)

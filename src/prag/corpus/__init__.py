"""贯穿语料：规格、生成与加载。"""

from .generate import render_document, generate_corpus
from .loader import Document, load_corpus, parse_document

__all__ = ["render_document", "generate_corpus", "Document", "load_corpus", "parse_document"]

"""切分：把解析后的文档切成带归属与位置信息的块。"""

from .base import Chunk, chunk_document, merge_spans, STRATEGIES
from .splitters import (split_whole, split_fixed, split_recursive, split_sections,
                        split_sentences, split_semantic, CN_SEPARATORS)

__all__ = ["Chunk", "chunk_document", "merge_spans", "STRATEGIES", "split_whole", "split_fixed", "split_recursive",
           "split_sections", "split_sentences", "split_semantic", "CN_SEPARATORS"]

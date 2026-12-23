"""上下文组装：排序、冲突检测、相邻合并、扩展、去重、强标识符保底、截断与呈现，逐块记录去向。"""

from .pipeline import (Block, AssemblyLog, order_blocks, merge_adjacent, dedup, pin_strong_identifiers,
                       truncate, render, assemble, approx_tokens)
from .compress import extractive_compress, compression_failed, token_compress, KEEP_TERMS, NEGATION_RE

__all__ = ["Block", "AssemblyLog", "order_blocks", "merge_adjacent", "dedup", "pin_strong_identifiers",
           "truncate", "render", "assemble", "approx_tokens", "extractive_compress", "compression_failed", "token_compress", "KEEP_TERMS", "NEGATION_RE"]

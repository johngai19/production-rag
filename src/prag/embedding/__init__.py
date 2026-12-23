"""嵌入：bge-m3 稠密与稀疏输出，带磁盘缓存。"""

from .bge import BgeM3Embedder, EmbeddingCache

__all__ = ["BgeM3Embedder", "EmbeddingCache"]

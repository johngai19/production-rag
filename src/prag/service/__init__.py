"""检索服务：文件型版本存储、嵌入缓存、增量更新、对账、重建与版本切换。"""

from .store import (CorruptVersion, EmbeddingCache, IndexVersion, VersionStore, chunk_text, content_hash,
                    normalize)
from .reconcile import reconcile

__all__ = ["CorruptVersion", "EmbeddingCache", "IndexVersion", "VersionStore", "chunk_text", "content_hash",
           "normalize", "reconcile"]

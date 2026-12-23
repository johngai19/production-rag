"""向量存储适配层：Chroma、Qdrant、pgvector、LanceDB 的统一写入、检索与过滤接口。"""

from .base import VectorStore, SearchHit, Filter
from .exact import ExactStore

__all__ = ["VectorStore", "SearchHit", "Filter", "ExactStore"]

"""通用的 Sentence Transformers 嵌入封装（bge-large-zh-v1.5、bge-small-zh-v1.5 等）。

查询侧与文档侧分开配置：前缀（指令）、截断长度、批量大小都可以不同；
归一化是全局配置，两侧必须一致，否则内积会被向量模长污染。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .bge import EmbeddingCache


@dataclass
class SideConfig:
    prefix: str = ""
    max_length: int = 512
    batch_size: int = 32


@dataclass
class EmbedConfig:
    model_name: str
    normalize: bool = True
    query: SideConfig = field(default_factory=SideConfig)
    document: SideConfig = field(default_factory=SideConfig)


BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class STEmbedder:
    def __init__(self, config: EmbedConfig, cache_path: str | None = "runs/emb_cache.sqlite",
                 device: str | None = None):
        self.config = config
        self.device = device
        self.cache = EmbeddingCache(cache_path) if cache_path else None
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.config.model_name, device=self.device)
        return self._model

    def _encode(self, texts: list[str], side: SideConfig) -> np.ndarray:
        tag = f"{self.config.model_name}|{side.max_length}|{self.config.normalize}"
        full = [side.prefix + t for t in texts]
        keys = [EmbeddingCache.key(tag, t) for t in full]
        cached = self.cache.get_many(keys) if self.cache else {}
        todo = sorted({(k, t) for k, t in zip(keys, full) if k not in cached})
        if todo:
            self.model.max_seq_length = side.max_length
            vecs = self.model.encode([t for _, t in todo], batch_size=side.batch_size,
                                     normalize_embeddings=self.config.normalize,
                                     convert_to_numpy=True, show_progress_bar=False)
            new = {k: (v.astype(np.float32), {}) for (k, _), v in zip(todo, vecs)}
            if self.cache:
                self.cache.put_many([(k, v, s) for k, (v, s) in new.items()])
            cached.update(new)
        return np.stack([cached[k][0] for k in keys])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.config.query)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.config.document)


def config_fingerprint(cfg: EmbedConfig) -> str:
    """嵌入配置指纹：模型名、两侧前缀与截断长度、归一化，任何一项变化都意味着索引重建。

    批量大小不计入：它只可能改变浮点数的末位，不改变向量的含义。
    """
    raw = (f"{cfg.model_name}|{cfg.normalize}|{cfg.query.prefix}|{cfg.query.max_length}|"
           f"{cfg.document.prefix}|{cfg.document.max_length}")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

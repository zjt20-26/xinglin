"""本地向量化模型（sentence-transformers）。

- 模型来自 ``models/`` 目录（由 .cache 复制而来），不联网下载；
- 实现 LangChain ``Embeddings`` 协议，可直接喂给 langchain-milvus；
- 懒加载 + 线程锁，避免 FastAPI 多请求并发时重复载入模型。
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Iterable, List, Optional

from langchain_core.embeddings import Embeddings

from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import ConfigurationError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

_LOCK = threading.RLock()
_INSTANCE: Optional["LocalEmbeddings"] = None


class LocalEmbeddings(Embeddings):
    """基于本地 sentence-transformers 模型的向量化实现。"""

    def __init__(
        self,
        model_path: Path,
        device: str = "cpu",
        batch_size: int = 32,
        normalize: bool = True,
    ) -> None:
        self._model_path = Path(model_path)
        self._device = device
        self._batch_size = batch_size
        self._normalize = normalize
        self._model = None
        self._dim: Optional[int] = None

    # ---------------- 懒加载 ----------------
    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with _LOCK:
            if self._model is not None:
                return self._model
            if not self._model_path.exists():
                raise ConfigurationError(
                    f"向量模型目录不存在: {self._model_path}（应从 .cache 复制到 models/）"
                )
            from sentence_transformers import SentenceTransformer

            logger.info("加载本地向量模型: %s (device=%s)", self._model_path, self._device)
            model = SentenceTransformer(str(self._model_path), device=self._device)
            get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
            self._dim = int(get_dim())
            self._model = model
            logger.info("向量模型就绪，维度=%d", self._dim)
        return self._model

    # ---------------- 属性 ----------------
    @property
    def dimension(self) -> int:
        self._ensure_model()
        return int(self._dim or 0)

    @property
    def model_path(self) -> Path:
        return self._model_path

    # ---------------- 编码 ----------------
    def _encode(self, texts: Iterable[str]) -> List[List[float]]:
        model = self._ensure_model()
        items = [t if t else " " for t in texts]
        if not items:
            return []
        vectors = model.encode(
            items,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        vectors = self._encode([text])
        return vectors[0] if vectors else []


def build_embeddings(settings: Settings | None = None) -> LocalEmbeddings:
    """按配置构建向量化器（不带缓存，便于测试注入）。"""
    s = settings or get_settings()
    emb = LocalEmbeddings(
        model_path=s.embedding_model_dir,
        device=s.embedding_device,
        batch_size=s.embedding_batch_size,
    )
    # 配置里的维度必须与模型一致，否则 Milvus 集合会写坏
    actual = emb.dimension
    if s.embedding_dim and actual != s.embedding_dim:
        raise ConfigurationError(
            f"EMBEDDING_DIM={s.embedding_dim} 与模型实际维度={actual} 不一致"
        )
    return emb


def get_embeddings() -> LocalEmbeddings:
    """进程级单例。"""
    global _INSTANCE
    if _INSTANCE is None:
        with _LOCK:
            if _INSTANCE is None:
                _INSTANCE = build_embeddings()
    return _INSTANCE


def reset_embeddings() -> None:
    global _INSTANCE
    _INSTANCE = None

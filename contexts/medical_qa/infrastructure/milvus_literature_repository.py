"""Milvus (Lite) 文献向量仓储实现。

说明：
- 使用官方 pymilvus ``MilvusClient``，URI 指向本地 ``.db`` 文件即为 Milvus Lite；
- 距离度量用 COSINE，返回值为**相似度**（越大越相关）；
- 同一进程内 milvus-lite 只允许一个客户端持有同一 db 文件，因此这里做进程级单例。
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Sequence

from contexts.medical_qa.domain.entities import LiteratureChunk
from contexts.medical_qa.domain.lexical import BM25Index
from contexts.medical_qa.infrastructure.embeddings import LocalEmbeddings, get_embeddings
from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import IngestError, RetrievalError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

_CLIENT_LOCK = threading.RLock()
_CLIENTS: dict[str, "MilvusLiteratureRepository"] = {}

MAX_CONTENT_LEN = 8192
INSERT_BATCH = 64

#: 索引类型。Milvus Lite(Windows) 下 AUTOINDEX(HNSW) 在批量 load 时会 native crash，
#: 改用 FLAT（精确检索），在万级切片规模下性能完全够用且稳定。
INDEX_TYPE = "FLAT"
METRIC_TYPE = "COSINE"


class MilvusLiteratureRepository:
    """文献向量库读写端口实现。"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embeddings: Optional[LocalEmbeddings] = None,
        uri: Optional[str] = None,
        collection: Optional[str] = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embeddings = embeddings or get_embeddings()
        self._uri = uri or self._settings.milvus_uri
        self._collection = collection or self._settings.milvus_collection
        self._client = None
        self._ready = False
        #: 词法索引（懒构建；写入后置空，下次检索重建）
        self._lexical: Optional[BM25Index] = None
        self._lexical_chunks: dict[str, LiteratureChunk] = {}
        self._lexical_lock = threading.RLock()

    # ---------------- 生命周期 ----------------
    def _ensure_client(self):
        if self._client is not None:
            return self._client
        from pymilvus import MilvusClient

        db_path = Path(self._uri)
        if not db_path.is_absolute():
            raise RetrievalError(f"Milvus 路径必须为绝对路径: {self._uri}")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("连接 Milvus Lite: %s", db_path)
        self._client = MilvusClient(uri=str(db_path))
        return self._client

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:  # pragma: no cover
                pass
            self._client = None
            self._ready = False
            self._lexical = None
            self._lexical_chunks = {}

    # ---------------- 结构 ----------------
    def ensure_ready(self) -> None:
        """集合不存在则创建，已存在则加载到内存（lite 必需）。"""
        from pymilvus import DataType

        if self._ready:
            return
        with _CLIENT_LOCK:
            if self._ready:
                return
            client = self._ensure_client()
            if not client.has_collection(self._collection):
                schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
                schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
                schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self._embeddings.dimension)
                schema.add_field("doc_id", DataType.VARCHAR, max_length=32)
                schema.add_field("title", DataType.VARCHAR, max_length=512)
                schema.add_field("source", DataType.VARCHAR, max_length=512)
                schema.add_field("page", DataType.INT32)
                schema.add_field("content", DataType.VARCHAR, max_length=MAX_CONTENT_LEN)

                index_params = client.prepare_index_params()
                index_params.add_index(
                    field_name="vector", index_type=INDEX_TYPE, metric_type=METRIC_TYPE
                )
                client.create_collection(
                    collection_name=self._collection, schema=schema, index_params=index_params
                )
                logger.info("已创建集合 %s (dim=%d)", self._collection, self._embeddings.dimension)
            else:
                try:
                    client.load_collection(self._collection)
                except Exception as exc:  # 已加载时忽略
                    logger.debug("load_collection 忽略: %s", exc)
            self._ready = True

    # ---------------- 写入 ----------------
    def index_chunks(
        self, chunks: Sequence[LiteratureChunk], reset: bool = False, batch_size: int = INSERT_BATCH
    ) -> int:
        """把文献切片写入向量库，返回写入条数。"""
        self.ensure_ready()
        client = self._ensure_client()

        if reset and client.has_collection(self._collection):
            logger.info("重建集合 %s", self._collection)
            client.drop_collection(self._collection)
            self._ready = False
            self.ensure_ready()

        chunks = [c for c in chunks if c.content and c.content.strip()]
        if not chunks:
            return 0

        written = 0
        try:
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                vectors = self._embeddings.embed_documents([c.content for c in batch])
                rows = [
                    {
                        "chunk_id": c.chunk_id,
                        "vector": vectors[i],
                        "doc_id": c.doc_id,
                        "title": c.title[:500],
                        "source": c.source[:500],
                        "page": int(c.page),
                        "content": c.content[:MAX_CONTENT_LEN],
                    }
                    for i, c in enumerate(batch)
                ]
                client.insert(collection_name=self._collection, data=rows)
                written += len(rows)
                if written % 128 == 0 or written == len(chunks):
                    logger.info("已写入 %d/%d 条切片", written, len(chunks))
            client.flush(self._collection)
        except Exception as exc:
            raise IngestError("文献向量化入库失败", detail=str(exc)) from exc
        finally:
            # 内容变了，词法索引必须重建
            with self._lexical_lock:
                self._lexical = None
                self._lexical_chunks = {}
        return written

    # ---------------- 检索 ----------------
    def search(
        self, query: str, top_k: int = 5, score_threshold: float = 0.0
    ) -> list[LiteratureChunk]:
        if not (query or "").strip():
            return []
        self.ensure_ready()
        client = self._ensure_client()
        try:
            vector = self._embeddings.embed_query(query)
            hits = client.search(
                collection_name=self._collection,
                data=[vector],
                limit=max(1, int(top_k)),
                output_fields=["chunk_id", "doc_id", "title", "source", "page", "content"],
                search_params={"metric_type": METRIC_TYPE},
            )
        except Exception as exc:
            raise RetrievalError("文献检索失败", detail=str(exc)) from exc

        results: list[LiteratureChunk] = []
        for hit in (hits[0] if hits else []):
            score = float(hit.get("distance", 0.0))
            if score < score_threshold:
                continue
            entity = hit.get("entity", {})
            results.append(
                LiteratureChunk(
                    chunk_id=str(entity.get("chunk_id", hit.get("id", ""))),
                    doc_id=str(entity.get("doc_id", "")),
                    title=str(entity.get("title", "")),
                    source=str(entity.get("source", "")),
                    page=int(entity.get("page", 0) or 0),
                    content=str(entity.get("content", "")),
                    score=score,
                )
            )
        return results

    # ---------------- 词法检索 ----------------
    def _ensure_lexical(self) -> Optional[BM25Index]:
        """首次使用时从库中拉全部切片建 BM25 索引（进程内缓存）。"""
        if self._lexical is not None:
            return self._lexical
        with self._lexical_lock:
            if self._lexical is not None:
                return self._lexical
            self.ensure_ready()
            client = self._ensure_client()
            try:
                rows = client.query(
                    collection_name=self._collection,
                    filter="",
                    output_fields=["chunk_id", "doc_id", "title", "source", "page", "content"],
                    limit=16384,
                )
            except Exception as exc:  # 词法是增强项，失败不影响向量检索
                logger.warning("词法索引构建失败（本次跳过关键词检索）: %s", exc)
                return None

            chunks: dict[str, LiteratureChunk] = {}
            docs: list[tuple[str, str]] = []
            for row in rows:
                chunk = LiteratureChunk(
                    chunk_id=str(row.get("chunk_id", "")),
                    doc_id=str(row.get("doc_id", "")),
                    title=str(row.get("title", "")),
                    source=str(row.get("source", "")),
                    page=int(row.get("page", 0) or 0),
                    content=str(row.get("content", "")),
                )
                if not chunk.chunk_id or not chunk.content:
                    continue
                chunks[chunk.chunk_id] = chunk
                docs.append((chunk.chunk_id, chunk.content))

            self._lexical_chunks = chunks
            self._lexical = BM25Index(docs)
            logger.info("词法索引就绪：%d 条切片", len(docs))
            return self._lexical

    def lexical_size(self) -> int:
        """当前词法索引覆盖的切片数（未构建时为 0）。"""
        return len(self._lexical_chunks)

    def invalidate_lexical(self) -> None:
        """丢弃词法索引（入库/故障排查后调用，下次检索重建）。"""
        with self._lexical_lock:
            self._lexical = None
            self._lexical_chunks = {}

    def keyword_search(
        self, query: str, top_k: int = 5, min_coverage: float = 0.5
    ) -> list[LiteratureChunk]:
        """BM25 关键词检索（精确术语友好）。失败返回空列表，不影响向量检索。"""
        if not (query or "").strip():
            return []
        index = self._ensure_lexical()
        if index is None:
            return []

        results: list[LiteratureChunk] = []
        for hit in index.search(query, top_k=top_k, min_coverage=min_coverage):
            chunk = self._lexical_chunks.get(hit.chunk_id)
            if chunk is None:
                continue
            results.append(
                LiteratureChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    source=chunk.source,
                    page=chunk.page,
                    content=chunk.content,
                    score=round(hit.coverage, 4),   # 复用 score 字段承载词法覆盖率
                )
            )
        return results

    # ---------------- 状态 ----------------
    def count(self) -> int:
        try:
            self.ensure_ready()
            stats = self._ensure_client().get_collection_stats(self._collection)
            return int(stats.get("row_count", 0))
        except Exception as exc:
            logger.warning("统计文献条数失败: %s", exc)
            return 0

    def health(self) -> bool:
        try:
            self.ensure_ready()
            self._ensure_client().get_collection_stats(self._collection)
            return True
        except Exception as exc:
            logger.warning("Milvus 健康检查失败: %s", exc)
            return False


def get_literature_repository() -> MilvusLiteratureRepository:
    """进程级单例：milvus-lite 同一 db 文件不能被多个客户端实例持有。"""
    settings = get_settings()
    key = f"{settings.milvus_uri}::{settings.milvus_collection}"
    with _CLIENT_LOCK:
        repo = _CLIENTS.get(key)
        if repo is None:
            repo = MilvusLiteratureRepository(settings=settings)
            _CLIENTS[key] = repo
        return repo


def reset_literature_repository() -> None:
    with _CLIENT_LOCK:
        for repo in _CLIENTS.values():
            repo.close()
        _CLIENTS.clear()

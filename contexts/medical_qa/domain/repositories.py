"""仓储/端口接口（领域层只依赖抽象，基础设施层提供实现——依赖倒置）。"""
from __future__ import annotations

from typing import Optional, Protocol, Sequence, runtime_checkable

from contexts.medical_qa.domain.entities import (
    EntityProfile,
    LiteratureChunk,
    RelatedItem,
    SymptomOverlap,
)
from contexts.medical_qa.domain.intents import Intent
from contexts.medical_qa.domain.value_objects import EntityType


@runtime_checkable
class HealthGraphRepository(Protocol):
    """结构化健康知识（Neo4j）只读端口。"""

    def health(self) -> bool: ...

    def find_entities_by_keyword(
        self, keyword: str, entity_type: Optional[EntityType] = None, limit: int = 10
    ) -> list[RelatedItem]:
        """按名称模糊匹配实体，用于问题中的实体锚定。"""
        ...

    def get_profile(self, name: str, entity_type: EntityType) -> Optional[EntityProfile]:
        """取实体及其属性。"""
        ...

    def get_related(self, intent: Intent, subject: str, limit: int = 20) -> list[RelatedItem]:
        """按意图取关联实体（自动处理方向）。"""
        ...

    def get_counts(self) -> dict[str, int]:
        """各类实体数量（管理/健康检查用）。"""
        ...

    def list_entity_names(self, entity_type: EntityType, limit: int = 10000) -> list[str]:
        """列出某类实体的全部名称（症状词典，用于症状群识别）。"""
        ...

    def find_disease_by_symptoms(
        self, symptom_names: Sequence[str], limit: int = 200
    ) -> list[SymptomOverlap]:
        """反查同时包含给定症状的亚健康状态（症状群 → 候选病）。"""
        ...


@runtime_checkable
class LiteratureRepository(Protocol):
    """非结构化医学资料（Milvus）只读端口。"""

    def health(self) -> bool: ...

    def search(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> list[LiteratureChunk]: ...

    def keyword_search(
        self, query: str, top_k: int = 5, min_coverage: float = 0.5
    ) -> list[LiteratureChunk]:
        """关键词（BM25）检索，用于与向量检索互补。

        未实现该能力的仓储可以省略：调用方按可选能力处理。
        """
        ...

    def count(self) -> int: ...

    def ensure_ready(self) -> None:
        """集合不存在时创建（首次入库/首次检索）。"""
        ...


@runtime_checkable
class LiteratureIndexer(Protocol):
    """资料入库端口（管理端使用）。"""

    def index_chunks(self, chunks: Sequence[LiteratureChunk], reset: bool = False) -> int: ...


@runtime_checkable
class AnswerCache(Protocol):
    """回答缓存端口（12.4：缓存不可用不得影响问答）。"""

    def get(self, key: str) -> Optional[dict]: ...

    def set(self, key: str, value: dict, ttl: Optional[int] = None) -> None: ...

    def clear(self) -> None: ...

"""组合根：依赖装配（唯一允许 new 基础设施的地方）。"""
from __future__ import annotations

import threading
from typing import Optional

from contexts.medical_qa.application.agent.nodes import QANodes
from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.application.use_cases.ask_question import AskQuestionUseCase
from contexts.medical_qa.application.use_cases.ingest_literature import IngestLiteratureUseCase
from contexts.medical_qa.infrastructure.milvus_literature_repository import get_literature_repository
from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository
from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import DependencyUnavailableError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)


class Container:
    """进程级组件容器。"""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._graph: Optional[Neo4jGraphRepository] = None
        self._literature = None
        self._builder: Optional[EvidenceBuilder] = None
        self._nodes: Optional[QANodes] = None
        self._ask: Optional[AskQuestionUseCase] = None
        self._ingest: Optional[IngestLiteratureUseCase] = None
        self._cache = None

    # ---------------- 基础设施 ----------------
    @property
    def graph_repository(self) -> Neo4jGraphRepository:
        if self._graph is None:
            with self._lock:
                if self._graph is None:
                    self._graph = Neo4jGraphRepository(self.settings)
        return self._graph

    @property
    def literature_repository(self):
        if self._literature is None:
            with self._lock:
                if self._literature is None:
                    self._literature = get_literature_repository()
        return self._literature

    # ---------------- 应用服务 ----------------
    @property
    def evidence_builder(self) -> EvidenceBuilder:
        if self._builder is None:
            with self._lock:
                if self._builder is None:
                    self._builder = EvidenceBuilder(
                        self.graph_repository, self.literature_repository, self.settings
                    )
        return self._builder

    @property
    def nodes(self) -> QANodes:
        if self._nodes is None:
            with self._lock:
                if self._nodes is None:
                    self._nodes = QANodes(builder=self.evidence_builder, settings=self.settings)
        return self._nodes

    @property
    def ask_use_case(self) -> AskQuestionUseCase:
        if self._ask is None:
            with self._lock:
                if self._ask is None:
                    self._ask = AskQuestionUseCase(
                        self.graph_repository,
                        self.literature_repository,
                        builder=self.evidence_builder,
                        nodes=self.nodes,
                        cache=self.answer_cache,
                    )
        return self._ask

    @property
    def answer_cache(self):
        if self._cache is None:
            with self._lock:
                if self._cache is None:
                    from contexts.medical_qa.infrastructure.memory_cache import TTLCache

                    self._cache = TTLCache(
                        max_size=self.settings.cache_max_size,
                        ttl_seconds=self.settings.cache_ttl_seconds,
                    )
        return self._cache

    @property
    def ingest_use_case(self) -> IngestLiteratureUseCase:
        if self._ingest is None:
            with self._lock:
                if self._ingest is None:
                    self._ingest = IngestLiteratureUseCase(self.literature_repository)
        return self._ingest

    # ---------------- 健康检查 ----------------
    def health(self) -> dict:
        """汇总各依赖状态；任一依赖失败不影响接口本身返回（14.14）。"""
        result: dict = {"service": "ok", "components": {}}
        try:
            graph_ok = self.graph_repository.health()
            counts = self.graph_repository.get_counts() if graph_ok else {}
            result["components"]["knowledge_graph"] = {
                "ok": graph_ok,
                "entities": counts,
            }
        except Exception as exc:  # pragma: no cover
            result["components"]["knowledge_graph"] = {"ok": False, "error": type(exc).__name__}

        try:
            lit_ok = self.literature_repository.health()
            result["components"]["literature_index"] = {
                "ok": lit_ok,
                "chunks": self.literature_repository.count() if lit_ok else 0,
            }
        except Exception as exc:  # pragma: no cover
            result["components"]["literature_index"] = {"ok": False, "error": type(exc).__name__}

        try:
            from contexts.medical_qa.infrastructure.llm import llm_health

            result["components"]["llm"] = {"ok": llm_health()}
        except Exception as exc:  # pragma: no cover
            result["components"]["llm"] = {"ok": False, "error": type(exc).__name__}

        degraded = [k for k, v in result["components"].items() if not v.get("ok")]
        if len(degraded) >= 2:
            result["service"] = "degraded"
        elif degraded:
            result["service"] = "partial"
        return result

    def require_ready(self) -> None:
        """问答前的可用性门槛：至少一路知识来源可用。"""
        graph_ok = False
        lit_ok = False
        try:
            graph_ok = self.graph_repository.health()
        except Exception:
            graph_ok = False
        try:
            lit_ok = self.literature_repository.health()
        except Exception:
            lit_ok = False
        if not graph_ok and not lit_ok:
            raise DependencyUnavailableError("knowledge_services", "图谱与文献库均不可用")

    def close(self) -> None:
        if self._graph is not None:
            self._graph.close()
        with self._lock:
            self._graph = None


_container: Optional[Container] = None
_container_lock = threading.Lock()


def get_container() -> Container:
    global _container
    if _container is None:
        with _container_lock:
            if _container is None:
                _container = Container()
    return _container


def reset_container() -> None:
    global _container
    if _container is not None:
        _container.close()
    _container = None

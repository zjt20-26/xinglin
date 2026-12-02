"""S9：容错与降级测试（依赖故障注入，对应第 12 章 / ACC-022~027）。"""
from __future__ import annotations

import pytest

from contexts.medical_qa.application.agent.nodes import QANodes
from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.application.use_cases.ask_question import AskQuestionUseCase
from contexts.medical_qa.domain.entities import EntityProfile
from contexts.medical_qa.domain.value_objects import AnswerStatus, EntityType
from contexts.medical_qa.infrastructure.milvus_literature_repository import (
    get_literature_repository,
)
from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository
from contexts.shared.errors import DependencyUnavailableError, RetrievalError


class DeadGraph:
    """图谱完全不可用。"""

    def health(self):
        return False

    def find_entities_by_keyword(self, *a, **k):
        raise RetrievalError("neo4j down")

    def get_profile(self, *a, **k):
        raise RetrievalError("neo4j down")

    def get_related(self, *a, **k):
        raise RetrievalError("neo4j down")

    def get_counts(self):
        raise RetrievalError("neo4j down")


class DeadLiterature:
    """文献库完全不可用。"""

    def health(self):
        return False

    def search(self, *a, **k):
        raise RetrievalError("milvus down")

    def count(self):
        return 0

    def ensure_ready(self):
        raise RetrievalError("milvus down")


class DeadLLM:
    """LLM 不可用（抛异常）。"""

    def __call__(self, *a, **k):
        raise RuntimeError("llm down")


# ---------------- 图谱故障 ----------------
@pytest.mark.integration
def test_graph_down_falls_back_to_literature():
    lit = get_literature_repository()
    if not lit.health() or lit.count() == 0:
        pytest.skip("文献库为空")

    uc = AskQuestionUseCase(DeadGraph(), lit)
    ans = uc.execute("感冒有哪些症状")
    assert ans.text
    assert ans.status in {AnswerStatus.OK, AnswerStatus.PARTIAL, AnswerStatus.DEGRADED, AnswerStatus.INSUFFICIENT}
    # 不得伪造图谱结果
    assert "发热" not in ans.text or "资料" in ans.text or "根据" in ans.text


# ---------------- 文献故障 ----------------
@pytest.mark.integration
def test_literature_down_still_answers_from_graph():
    graph = Neo4jGraphRepository()
    if not graph.health():
        pytest.skip("Neo4j 未启动")

    uc = AskQuestionUseCase(graph, DeadLiterature())
    ans = uc.execute("感冒有哪些症状")
    assert ans.status in {AnswerStatus.OK, AnswerStatus.PARTIAL, AnswerStatus.DEGRADED}
    assert ans.text and "不构成诊断" in ans.text


# ---------------- 全量依赖故障 ----------------
def test_all_knowledge_down_returns_insufficient_not_crash():
    uc = AskQuestionUseCase(DeadGraph(), DeadLiterature())
    ans = uc.execute("感冒有哪些症状")
    assert ans.text
    assert ans.status in {AnswerStatus.INSUFFICIENT, AnswerStatus.PARTIAL, AnswerStatus.DEGRADED}
    assert "不构成诊断" in ans.text or "依据" in ans.text


# ---------------- LLM 故障 ----------------
@pytest.mark.integration
def test_llm_down_uses_template_answer():
    graph = Neo4jGraphRepository()
    lit = get_literature_repository()
    if not graph.health() or not lit.health():
        pytest.skip("依赖未启动")

    builder = EvidenceBuilder(graph, lit)
    nodes = QANodes(builder=builder, llm_factory=DeadLLM())
    uc = AskQuestionUseCase(graph, lit, builder=builder, nodes=nodes)

    ans = uc.execute("感冒有哪些症状")
    assert ans.status in {AnswerStatus.OK, AnswerStatus.PARTIAL, AnswerStatus.DEGRADED}
    assert ans.text and "不构成诊断" in ans.text
    # 模板兜底仍应包含真实图谱内容
    assert any(k in ans.text for k in ("发热", "咳嗽", "鼻塞", "头痛", "症状"))


@pytest.mark.integration
def test_llm_down_open_question_still_returns_literature():
    graph = Neo4jGraphRepository()
    lit = get_literature_repository()
    if not lit.health() or lit.count() == 0:
        pytest.skip("文献库为空")

    builder = EvidenceBuilder(graph, lit)
    nodes = QANodes(builder=builder, llm_factory=DeadLLM())
    uc = AskQuestionUseCase(graph, lit, builder=builder, nodes=nodes)

    ans = uc.execute("糖尿病患者日常饮食应该注意什么")
    assert ans.text and len(ans.text) > 30
    assert ans.status is not AnswerStatus.FAILED


# ---------------- 健康检查契约 ----------------
def test_container_require_ready_raises_when_all_down():
    from contexts.medical_qa.interfaces.container import Container

    c = Container()
    c._graph = DeadGraph()  # noqa: SLF001
    c._literature = DeadLiterature()  # noqa: SLF001
    with pytest.raises(DependencyUnavailableError):
        c.require_ready()


def test_container_health_reports_degraded():
    from contexts.medical_qa.interfaces.container import Container

    c = Container()
    c._graph = DeadGraph()  # noqa: SLF001
    c._literature = DeadLiterature()  # noqa: SLF001
    detail = c.health()
    assert detail["service"] in {"degraded", "partial"}
    assert detail["components"]["knowledge_graph"]["ok"] is False

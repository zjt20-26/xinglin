"""S5：混合检索与证据构建测试（RRF 纯函数 + 真实图谱/文献）。"""
from __future__ import annotations

import pytest

from contexts.medical_qa.application.services.evidence_builder import EntityResolver, EvidenceBuilder
from contexts.medical_qa.domain.intents import get_intent
from contexts.medical_qa.domain.services import RRFFuser
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.medical_qa.infrastructure.milvus_literature_repository import (
    get_literature_repository,
)
from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository


# ---------------- RRF（纯函数） ----------------
def test_rrf_prefers_items_in_both_lists():
    fuser = RRFFuser()
    fused = fuser.fuse([["a", "b", "c"], ["b", "a", "d"]])
    ids = [i for i, _ in fused]
    assert ids[0] in {"a", "b"}
    assert set(ids[:2]) == {"a", "b"}
    assert "d" in ids


def test_rrf_scores_descending():
    fused = RRFFuser().fuse([["x", "y"], ["y", "z"]])
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


def test_rrf_weights_applied():
    fused = RRFFuser().fuse([["a"], ["b"]], weights=[1.0, 0.0])
    assert fused[0][0] == "a"


def test_rrf_empty_input():
    assert RRFFuser().fuse([]) == []


# ---------------- 证据构建（集成） ----------------
pytestmark_integration = pytest.mark.integration


@pytest.fixture(scope="module")
def builder():
    graph = Neo4jGraphRepository()
    if not graph.health():
        pytest.skip("Neo4j 未启动")
    lit = get_literature_repository()
    if not lit.health() or lit.count() == 0:
        pytest.skip("文献库为空，请先运行 scripts/ingest_literature.py")
    return EvidenceBuilder(graph, lit)


@pytest.mark.integration
def test_fixed_intent_uses_graph(builder):
    ev = builder.build_fixed(get_intent("disease_symptom"), "感冒")
    assert ev.items, "应命中图谱症状"
    assert ev.subject == "感冒"


@pytest.mark.integration
def test_fixed_property_intent(builder):
    ev = builder.build_fixed(get_intent("disease_cause"), "感冒")
    assert ev.properties.get("cause")


@pytest.mark.integration
def test_fixed_intent_falls_back_to_literature(builder):
    """图谱查不到、但文献里有相关内容时，应回落文献（12.1/12.6）。"""
    ev = builder.build_fixed(
        get_intent("disease_do_eat"), "肌钙蛋白", question="围术期肌钙蛋白管理需要注意什么"
    )
    assert ev.items == []
    assert ev.literature, "应使用文献兜底"


@pytest.mark.integration
def test_unknown_topic_yields_no_evidence(builder):
    """完全不相关的问题：宁可空证据（上层如实告之），也不返回无关文献。"""
    ev = builder.build_fixed(get_intent("disease_do_eat"), "完全不存在的亚健康状态XYZ")
    assert ev.items == []
    assert ev.literature == []
    assert ev.is_empty()


@pytest.mark.integration
def test_literature_multi_query_rrf(builder):
    hits = builder.search_literature_multi(
        ["2型糖尿病 心肾获益 药物治疗", "糖尿病患者 体重管理"], top_k=4
    )
    assert hits
    assert len(hits) <= 4
    assert all(h.content for h in hits)


@pytest.mark.integration
def test_open_question_combines_sources(builder):
    ev = builder.build_open("糖尿病患者日常应该注意什么", extra_queries=["糖尿病 饮食 运动"], subject="糖尿病")
    assert ev.literature
    assert ev.properties or ev.items


@pytest.mark.integration
def test_entity_resolver_prefers_expected_type(builder):
    resolver = EntityResolver(builder._graph)  # noqa: SLF001
    hit = resolver.resolve("感冒", EntityType.DISEASE)
    assert hit is not None and hit.type is EntityType.DISEASE
    assert resolver.resolve("绝对不存在XYZ") is None

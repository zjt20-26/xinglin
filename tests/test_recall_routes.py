"""多路召回：图谱事实 + 文献（向量/词法）并行、单路失败降级、轨迹记录。

这一组测试刻意**不依赖 Neo4j / Milvus**（用假仓储），原因是：
- 多路召回的核心是"调度与合并逻辑"，与真实数据库无关，用假对象才能覆盖
  失败分支（真实依赖很难稳定地制造超时）；
- Milvus Lite 是单进程独占文件，集成测试必须停服务才能跑，不适合作为常规回归。
真实链路的验证放在 ``test_retrieval.py``（integration 标记）。
"""
from __future__ import annotations

import time

import pytest

from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.application.services.recall import LaneTask, execute_lanes, trace_of
from contexts.medical_qa.domain.entities import EntityProfile, LiteratureChunk, RelatedItem
from contexts.medical_qa.domain.intents import get_intent
from contexts.medical_qa.domain.recall import RecallRoute, RecallTrace
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.shared.config import Settings


# ---------------- 假仓储 ----------------
def _chunk(cid: str, content: str = "片段内容", score: float = 0.8) -> LiteratureChunk:
    return LiteratureChunk(
        chunk_id=cid, doc_id="doc", title="测试论文", source="x.pdf", page=1,
        content=content, score=score,
    )


class _FakeGraph:
    """可控的图谱：命中 / 空 / 抛异常三种状态。"""

    def __init__(self, items=None, profile=None, fail=False):
        self._items = list(items or [])
        self._profile = profile
        self._fail = fail

    def get_related(self, intent, subject, limit=20):
        if self._fail:
            raise RuntimeError("neo4j down")
        return list(self._items)

    def get_profile(self, subject, entity_type):
        if self._fail:
            raise RuntimeError("neo4j down")
        return self._profile

    def list_entity_names(self, entity_type, limit=10000):
        return []

    def find_entities_by_keyword(self, *args, **kwargs):
        return []


class _FakeLiterature:
    """可控的文献库：向量路与词法路分别可命中 / 可失败。"""

    def __init__(self, vector=(), keyword=(), fail=False, keyword_fail=False):
        self._vector = list(vector)
        self._keyword = list(keyword)
        self._fail = fail
        self._keyword_fail = keyword_fail
        self.vector_calls = 0
        self.keyword_calls = 0

    def search(self, query, top_k=5, score_threshold=0.0):
        self.vector_calls += 1
        if self._fail:
            raise RuntimeError("milvus down")
        return self._vector[:top_k]

    def keyword_search(self, query, top_k=5, min_coverage=0.5):
        self.keyword_calls += 1
        if self._keyword_fail:
            raise RuntimeError("bm25 broken")
        return self._keyword[:top_k]


def _builder(graph=None, literature=None, **settings) -> EvidenceBuilder:
    """构造被测的 EvidenceBuilder。

    这里**默认关掉实体一致性校验（D7）**：本文件用的是「片段内容」这类不含主体名的假数据，
    目的是验证多路调度、降级与融合，而不是验证文献与主体是否相关。
    D7 的行为由 ``test_alias_and_consistency.py`` 专门覆盖（含开/关两种状态），
    不在本文件重复；需要时调用方可显式传 ``retrieval_entity_check=True``。
    """
    settings.setdefault("retrieval_entity_check", False)
    return EvidenceBuilder(graph or _FakeGraph(), literature or _FakeLiterature(), Settings(**settings))


def _routes(evidence) -> set[RecallRoute]:
    assert evidence.recall is not None, "多路召回必须留下轨迹"
    return set(evidence.recall.routes())


# ---------------- 固定类问题：两路并行 ----------------
def test_fixed_recalls_graph_and_literature_together():
    """图谱命中时也要查文献（改造前是"命中即止"，文献永远不参与）。"""
    graph = _FakeGraph(
        items=[RelatedItem("发热", EntityType.SYMPTOM, "has_symptom", "症状")]
    )
    lit = _FakeLiterature(vector=[_chunk("v1")], keyword=[_chunk("k1")])
    ev = _builder(graph, lit).build_fixed(
        get_intent("disease_symptom"), "感冒", question="感冒有哪些症状"
    )

    assert [i.name for i in ev.items] == ["发热"]
    assert {c.chunk_id for c in ev.literature} == {"v1", "k1"}
    assert _routes(ev) == {
        RecallRoute.GRAPH_RELATION,
        RecallRoute.LITERATURE_VECTOR,
        RecallRoute.LITERATURE_KEYWORD,
    }
    # 图谱有事实时，文献只能作补充（生成侧据此以图谱为主）
    assert ev.literature_as_support is True


def test_fixed_property_intent_uses_property_lane():
    graph = _FakeGraph(profile=EntityProfile("感冒", EntityType.DISEASE, {"cause": "病毒感染"}))
    ev = _builder(graph).build_fixed(get_intent("disease_cause"), "感冒")

    assert ev.properties.get("cause") == "病毒感染"
    assert RecallRoute.GRAPH_PROPERTY in _routes(ev)
    assert RecallRoute.GRAPH_RELATION not in _routes(ev)


def test_fixed_makes_literature_primary_when_graph_empty():
    """图谱为空时文献升级为主要依据（保留原"文献兜底"语义，但不再等图谱先失败）。"""
    ev = _builder(literature=_FakeLiterature(vector=[_chunk("v1")])).build_fixed(
        get_intent("disease_do_eat"), "不存在的状态XYZ"
    )
    assert ev.items == []
    assert ev.literature
    assert ev.literature_as_support is False


def test_fixed_without_any_hit_is_empty():
    ev = _builder().build_fixed(get_intent("disease_do_eat"), "不存在的状态XYZ")
    assert ev.is_empty()
    assert ev.recall is not None and ev.recall.hit_routes() == []


# ---------------- 单路失败降级 ----------------
def test_graph_failure_does_not_block_literature():
    ev = _builder(
        _FakeGraph(fail=True), _FakeLiterature(vector=[_chunk("v1")])
    ).build_fixed(get_intent("disease_symptom"), "感冒")

    assert ev.items == []
    assert [c.chunk_id for c in ev.literature] == ["v1"]
    failed = {lane.route for lane in ev.recall.failed()}
    assert RecallRoute.GRAPH_RELATION in failed


def test_literature_failure_does_not_block_graph():
    ev = _builder(
        _FakeGraph(items=[RelatedItem("发热", EntityType.SYMPTOM)]),
        _FakeLiterature(fail=True, keyword_fail=True),
    ).build_fixed(get_intent("disease_symptom"), "感冒")

    assert [i.name for i in ev.items] == ["发热"]
    assert ev.literature == []
    failed = {lane.route for lane in ev.recall.failed()}
    assert {RecallRoute.LITERATURE_VECTOR, RecallRoute.LITERATURE_KEYWORD} <= failed


def test_literature_keyword_failure_keeps_vector_hits():
    """词法路挂了不应连带丢掉向量结果（两路独立降级）。"""
    ev = _builder(
        literature=_FakeLiterature(vector=[_chunk("v1")], keyword_fail=True)
    ).build_fixed(get_intent("disease_do_eat"), "糖尿病")

    assert [c.chunk_id for c in ev.literature] == ["v1"]
    assert {lane.route for lane in ev.recall.failed()} == {RecallRoute.LITERATURE_KEYWORD}


# ---------------- 融合顺序 ----------------
def test_single_route_returns_its_own_rank_order():
    """只有一个 ranking 时也应按该路排序返回（曾误用插入顺序）。"""
    lit = _FakeLiterature(vector=[_chunk("c1"), _chunk("c2"), _chunk("c3")])
    hits = _builder(literature=lit).search_literature_multi(["高血压"])
    assert [h.chunk_id for h in hits] == ["c1", "c2", "c3"]


def test_keyword_path_can_be_disabled_and_is_not_traced():
    lit = _FakeLiterature(vector=[_chunk("v1")], keyword=[_chunk("k1")])
    builder = _builder(literature=lit, retrieval_keyword_enabled=False)
    trace = RecallTrace()

    hits = builder.search_literature_multi(["二甲双胍"], trace=trace)

    assert [h.chunk_id for h in hits] == ["v1"]
    assert lit.keyword_calls == 0
    # 没启用的路不应出现在轨迹里（否则会被误读成"查了没命中"）
    assert {lane.route for lane in trace.lanes} == {RecallRoute.LITERATURE_VECTOR}


# ---------------- 轨迹与执行器 ----------------
def test_trace_distinguishes_not_hit_from_not_run():
    trace = RecallTrace()
    trace.record(RecallRoute.GRAPH_RELATION, "感冒", 5)
    trace.record(RecallRoute.LITERATURE_VECTOR, "感冒", 0)

    data = trace.as_dict()
    assert data["routes"] == ["graph_relation", "literature_vector"]
    assert data["hit_routes"] == ["graph_relation"]
    assert data["hits"] == {"graph_relation": 5, "literature_vector": 0}
    assert trace.summary() == "图谱 5"


def test_trace_summary_uses_deduped_count_for_multi_query():
    """多查询会让同一路出现多条 lane，汇总必须显示去重后的条数。"""
    trace = RecallTrace()
    for query in ("高血压", "高血压检查", "高血压诊断"):
        trace.record(RecallRoute.LITERATURE_VECTOR, query, 5)
        trace.record(RecallRoute.LITERATURE_KEYWORD, query, 2)
    trace.mark_final("文献", 5)          # 三路融合去重后仍是 5 条片段

    # lane 明细保留"每次调用命中 5 条"，用于调优
    assert trace.hits_of(RecallRoute.LITERATURE_VECTOR) == 15
    # 汇总按大类去重
    assert trace.group_hits("文献") == 5
    assert trace.summary() == "文献 5"


def test_execute_lanes_converges_errors_and_keeps_order():
    def ok(value, delay=0.0):
        def _run():
            time.sleep(delay)
            return [value]
        return _run

    def boom():
        raise ValueError("炸了")

    results = execute_lanes(
        [
            LaneTask(RecallRoute.GRAPH_RELATION, "q1", ok("a", 0.05)),
            LaneTask(RecallRoute.LITERATURE_VECTOR, "q2", ok("b")),
            LaneTask(RecallRoute.LITERATURE_KEYWORD, "q3", boom),
        ]
    )

    # 顺序按提交顺序，不随完成先后漂移
    assert [r.lane.query for r in results] == ["q1", "q2", "q3"]
    assert results[2].lane.error.startswith("ValueError")
    assert results[2].hits == []
    # 失败也被记进轨迹，便于告警
    assert len(trace_of(results).failed()) == 1


def test_open_question_records_both_route_types():
    graph = _FakeGraph(profile=EntityProfile("糖尿病", EntityType.DISEASE, {"desc": "代谢病"}))
    ev = _builder(graph, _FakeLiterature(vector=[_chunk("v1")])).build_open(
        "糖尿病患者日常注意什么", subject="糖尿病"
    )

    assert ev.literature
    assert ev.properties.get("desc") == "代谢病"
    assert RecallRoute.GRAPH_PROPERTY in _routes(ev)
    assert RecallRoute.LITERATURE_VECTOR in _routes(ev)


# ---------------- 孤证门控（无实体锚点） ----------------
def test_open_without_subject_drops_single_weak_hit():
    """没有实体锚点 + 只有 1 条弱相关 → 视为无依据，避免"捡一句就编"。"""
    ev = _builder(literature=_FakeLiterature(vector=[_chunk("weak", score=0.62)])).build_open(
        "完全不存在的亚健康状态XYZ有什么症状"
    )
    assert ev.literature == []
    assert ev.is_empty()


def test_open_without_subject_keeps_single_strong_hit():
    ev = _builder(literature=_FakeLiterature(vector=[_chunk("strong", score=0.78)])).build_open(
        "某个少见但确实存在的问题"
    )
    assert [c.chunk_id for c in ev.literature] == ["strong"]


def test_open_without_subject_keeps_multiple_hits_for_mutual_support():
    """两条以上视为相互印证，不套用孤证门槛。"""
    ev = _builder(
        literature=_FakeLiterature(vector=[_chunk("a", score=0.66), _chunk("b", score=0.65)])
    ).build_open("某个问题")
    assert len(ev.literature) == 2


def test_open_with_subject_keeps_single_hit():
    """有实体锚点时单条片段是正常情况（图谱已确认主体）。"""
    ev = _builder(literature=_FakeLiterature(vector=[_chunk("weak", score=0.66)])).build_open(
        "糖尿病注意什么", subject="糖尿病"
    )
    assert len(ev.literature) == 1


# ---------------- 并行是否真的并行 ----------------
def test_two_lanes_run_concurrently_not_serially():
    """两路各睡 120ms：串行需要 240ms 以上，并行应明显低于此。"""
    def sleepy():
        time.sleep(0.12)
        return []

    started = time.perf_counter()
    execute_lanes(
        [
            LaneTask(RecallRoute.GRAPH_RELATION, "g", sleepy),
            LaneTask(RecallRoute.LITERATURE_VECTOR, "l", sleepy),
        ]
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 0.22, f"疑似串行执行：{elapsed:.3f}s"


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_execute_lanes_respects_worker_bounds(workers):
    results = execute_lanes(
        [LaneTask(RecallRoute.GRAPH_RELATION, "g", lambda: ["x"])], max_workers=workers
    )
    assert len(results) == 1 and results[0].hits == ["x"]

"""S10：症状群 → 候选亚健康状态（领域逻辑单测 + 真实图谱集成）。"""
from __future__ import annotations

import pytest

from contexts.medical_qa.application.agent.graph import route_after_classify
from contexts.medical_qa.application.agent.state import empty_state
from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.domain.differential import (
    SymptomLexicon,
    compose_candidate_answer,
    rank_candidates,
    uncovered_terms,
)
from contexts.medical_qa.domain.entities import SymptomOverlap
from contexts.medical_qa.domain.value_objects import (
    EntityType,
    QuestionAnalysis,
    QuestionCategory,
    RecognizedEntity,
)

#: 模拟图谱症状名：组合式命名（与真实图谱一致）
NAMES = [
    "发热伴寒战",
    "持续性发热",
    "咳嗽",
    "咳痰",
    "湿啰音",
    "胸痛伴冷汗",
    "头痛",
    "腹痛",
    "无力",
    "糖尿",
    "血压",
    "恶心",
    "呕吐",
    "活动后气促",
    "多饮",
    "多尿",
]


# ---------------- 症状词识别 ----------------
def test_match_generic_symptom_from_composite_names():
    """图谱没有单独的"发热"节点，要能通过组合名分段匹配出来。"""
    lexicon = SymptomLexicon(NAMES)
    got = lexicon.match("发热咳嗽咳痰5天，右下肺闻及湿啰音")
    assert got == ["发热", "咳嗽", "咳痰", "湿啰音"]


def test_match_prefers_full_name_without_overlap():
    lexicon = SymptomLexicon(NAMES)
    assert lexicon.match("发热伴寒战") == ["发热伴寒战"]
    assert lexicon.match("胸痛伴冷汗") == ["胸痛伴冷汗"]


def test_match_ignores_punctuation_and_single_char():
    lexicon = SymptomLexicon(NAMES)
    assert lexicon.match("发热 、 咳 嗽。") == ["发热", "咳嗽"]
    assert lexicon.match("痛") == []


def test_match_stops_at_max_terms():
    lexicon = SymptomLexicon(NAMES, max_terms=2)
    assert len(lexicon.match("发热咳嗽咳痰头痛恶心呕吐")) == 2


def test_match_ignores_time_and_body_part_qualifiers():
    lexicon = SymptomLexicon(NAMES)
    assert lexicon.match("突发左侧肢体无力") == ["无力"]
    assert lexicon.match("反复上腹痛3年") == ["腹痛"]


def test_patterns_expand_synonyms():
    lexicon = SymptomLexicon(NAMES)
    assert set(lexicon.patterns_for(["发烧"])) == {"发烧", "发热"}
    assert set(lexicon.patterns_for(["湿啰音"])) >= {"湿啰音"}


# ---------------- 候选排序 ----------------
def test_rank_keeps_only_diseases_covering_most_terms():
    lexicon = SymptomLexicon(NAMES)
    rows = [
        SymptomOverlap("肺炎", ["发热伴寒战", "咳嗽", "咳痰"], 10),
        SymptomOverlap("感冒", ["发热伴寒战", "头痛"], 12),      # 3 词中 1 个 → 过滤
        SymptomOverlap("肺结核", ["咳嗽"], 10),
    ]
    got = rank_candidates(rows, ["发热", "咳嗽", "咳痰"], lexicon)
    assert [c.disease for c in got] == ["肺炎"]
    assert got[0].confidence == "高"
    assert got[0].matched == ("发热", "咳嗽", "咳痰")


def test_rank_requires_at_least_two_terms():
    lexicon = SymptomLexicon(NAMES)
    rows = [SymptomOverlap("肺炎", ["发热伴寒战"], 10)]
    assert rank_candidates(rows, ["发热"], lexicon) == []
    assert rank_candidates(rows, ["发热", "咳嗽"], lexicon) == []


def test_rank_prefers_more_specific_disease_on_tie():
    lexicon = SymptomLexicon(NAMES)
    rows = [
        SymptomOverlap("泛化状态", ["发热伴寒战", "咳嗽"], 60),
        SymptomOverlap("特异状态", ["发热伴寒战", "咳嗽"], 4),
    ]
    got = rank_candidates(rows, ["发热", "咳嗽"], lexicon)
    assert [c.disease for c in got] == ["特异状态", "泛化状态"]


def test_rank_prefers_common_disease_on_tie():
    lexicon = SymptomLexicon(NAMES)
    rows = [
        SymptomOverlap("痰饮", ["发热伴寒战", "咳嗽", "咳痰"], 4),
        SymptomOverlap("肺炎", ["发热伴寒战", "咳嗽", "咳痰"], 10),
    ]
    got = rank_candidates(rows, ["发热", "咳嗽", "咳痰"], lexicon)
    assert [c.disease for c in got] == ["肺炎", "痰饮"]


def test_rank_truncates_to_top_n():
    lexicon = SymptomLexicon(NAMES)
    rows = [SymptomOverlap(f"病{i}", ["发热伴寒战", "咳嗽"], 30) for i in range(10)]
    assert len(rank_candidates(rows, ["发热", "咳嗽"], lexicon, top_n=3)) == 3


def test_uncovered_terms_reports_missing_symptom():
    lexicon = SymptomLexicon(NAMES)
    rows = [SymptomOverlap("肺炎", ["发热伴寒战", "咳嗽"], 10)]
    assert uncovered_terms(rows, ["发热", "咳嗽", "咽痛"], lexicon) == ["咽痛"]


# ---------------- 回答文案 ----------------
def test_compose_lists_candidates_and_boundary_note():
    lexicon = SymptomLexicon(NAMES)
    got = rank_candidates([SymptomOverlap("肺炎", ["发热伴寒战", "咳嗽"], 10)], ["发热", "咳嗽"], lexicon)
    text = compose_candidate_answer(["发热", "咳嗽"], got)
    assert "肺炎" in text and "发热" in text and "咳嗽" in text
    assert "不等同于诊断" in text


def test_compose_without_candidate_is_honest_and_names_gap():
    text = compose_candidate_answer(["发热", "咳嗽"], [], ["咳嗽"])
    assert "没有找到" in text and "咳嗽" in text


# ---------------- 证据构建（假仓储，无外部依赖） ----------------
class _FakeGraph:
    def list_entity_names(self, entity_type, limit=10000):
        if entity_type is EntityType.SYMPTOM:
            return NAMES
        if entity_type is EntityType.DISEASE:
            # "咳嗽" 在图谱里既是病名也是症状，不应被遮蔽；
            # "热咳" 是"发热咳嗽"里的偶然相邻片段，不能按字替换
            return ["糖尿病", "高血压", "咳嗽", "热咳"]
        return []

    def find_disease_by_symptoms(self, patterns, limit=200):
        assert "发热" in patterns and "咳嗽" in patterns
        return [
            SymptomOverlap("肺炎", ["发热伴寒战", "咳嗽", "咳痰"], 10),
            SymptomOverlap("感冒", ["发热伴寒战", "头痛", "咳嗽"], 12),
        ]

    def find_entities_by_keyword(self, *a, **k):
        return []

    def get_profile(self, *a, **k):
        return None

    def get_related(self, *a, **k):
        return []

    def get_counts(self):
        return {}


class _FakeLiterature:
    def health(self):
        return False

    def search(self, *a, **k):
        return []

    def count(self):
        return 0

    def ensure_ready(self):
        return None


def test_build_differential_marks_matched_terms():
    builder = EvidenceBuilder(_FakeGraph(), _FakeLiterature())
    evidence, candidates, uncovered = builder.build_differential(["发热", "咳嗽", "咳痰"])

    assert [c.disease for c in candidates] == ["肺炎", "感冒"]
    assert [i.name for i in evidence.items] == ["肺炎", "感冒"]
    assert evidence.items[0].relation_label == "可能相关"
    assert evidence.items[0].extra["matched"] == ["发热", "咳嗽", "咳痰"]
    assert evidence.subject == "发热、咳嗽、咳痰"
    assert uncovered == []


def test_build_differential_needs_cluster():
    builder = EvidenceBuilder(_FakeGraph(), _FakeLiterature())
    evidence, candidates, _ = builder.build_differential(["发热"])
    assert evidence.is_empty() and candidates == []


def test_match_symptoms_uses_lexicon():
    builder = EvidenceBuilder(_FakeGraph(), _FakeLiterature())
    assert builder.match_symptoms("发热咳嗽三天") == ["发热", "咳嗽"]


def test_match_symptoms_masks_disease_names():
    """「糖尿」「血压」是症状词片段，但出现在病名里时不能算症状。"""
    builder = EvidenceBuilder(_FakeGraph(), _FakeLiterature())
    assert builder.match_symptoms("糖尿病合并高血压怎么选降压药") == []


def test_disease_that_is_also_symptom_is_not_masked():
    builder = EvidenceBuilder(_FakeGraph(), _FakeLiterature())
    assert builder.match_symptoms("咳嗽咳痰三天") == ["咳嗽", "咳痰"]


def test_accidental_disease_substring_does_not_break_symptoms():
    """图谱有"热咳"病名，但它不能把"发热""咳嗽"一起遮掉。"""
    builder = EvidenceBuilder(_FakeGraph(), _FakeLiterature())
    assert builder.match_symptoms("发热咳嗽咳痰5天") == ["发热", "咳嗽", "咳痰"]


# ---------------- 路由 ----------------
def test_route_to_differential_when_two_symptoms():
    state = empty_state("发热咳嗽咳痰5天，右下肺湿啰音")
    state["analysis"] = QuestionAnalysis(question=state["question"], category=QuestionCategory.OPEN)
    state["symptoms"] = ["发热", "咳嗽", "咳痰"]
    assert route_after_classify(state) == "differential"


@pytest.mark.integration
def test_real_graph_returns_pneumonia_for_symptom_cluster():
    from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository

    graph = Neo4jGraphRepository()
    if not graph.health():
        pytest.skip("Neo4j 未启动")

    builder = EvidenceBuilder(graph, _FakeLiterature())
    question = "发热咳嗽咳痰5天，右下肺闻及湿啰音，考虑什么病"
    terms = builder.match_symptoms(question)
    assert {"发热", "咳嗽", "咳痰"} <= set(terms)

    _, candidates, _ = builder.build_differential(terms)
    assert candidates, "症状群应给出候选"
    assert "肺炎" in [c.disease for c in candidates[:3]]


def test_single_symptom_keeps_fixed_route():
    state = empty_state("咳嗽可能是什么病")
    state["analysis"] = QuestionAnalysis(
        question=state["question"],
        category=QuestionCategory.FIXED,
        intent_key="symptom_disease",
        subject=RecognizedEntity(name="咳嗽", type=EntityType.SYMPTOM),
    )
    state["symptoms"] = ["咳嗽"]
    assert route_after_classify(state) == "fixed_lookup"

"""S2：领域层单测（意图注册表、业务规则、回答组织、依据校验）。"""
from __future__ import annotations

import pytest

from contexts.medical_qa.domain.entities import EntityProfile, Evidence, LiteratureChunk, RelatedItem
from contexts.medical_qa.domain.intents import (
    CORE_INTENT_CODES,
    INTENTS,
    RELATION_LABELS,
    Direction,
    get_intent,
    get_intent_by_code,
    intent_catalog_for_prompt,
    resolve_eat_intent,
)
from contexts.medical_qa.domain.services import (
    DISCLAIMER,
    AnswerComposer,
    RiskAdvisor,
    StatusResolver,
    SupportChecker,
    build_citations,
)
from contexts.medical_qa.domain.value_objects import AnswerStatus, EntityType


# ---------------- 意图注册表 ----------------
def test_core_intent_count_is_18():
    codes = {it.code for it in INTENTS.values() if not it.is_extension}
    assert codes == CORE_INTENT_CODES
    assert len(codes) == 18


def test_intent_keys_and_codes_unique():
    keys = list(INTENTS.keys())
    assert len(keys) == len(set(keys))
    codes = [it.code for it in INTENTS.values()]
    assert len(codes) == len(set(codes))


def test_every_relation_intent_maps_to_known_relation():
    for it in INTENTS.values():
        if it.direction is Direction.PROPERTY:
            assert it.properties, f"{it.key} 缺少属性定义"
        else:
            assert it.relation in RELATION_LABELS, f"{it.key} 的关系 {it.relation} 未登记中文名"
            assert it.target_type is not None


def test_lookup_helpers():
    assert get_intent("disease_symptom").code == "1"
    assert get_intent_by_code("18").key == "check_disease"
    assert get_intent("not_exists") is None


def test_prompt_catalog_covers_all_intents():
    text = intent_catalog_for_prompt()
    for it in INTENTS.values():
        assert it.key in text


# ---------------- 业务规则 10.1 ----------------
@pytest.mark.parametrize(
    "q,expected",
    [
        ("感冒不能吃什么", "disease_no_eat"),
        ("感冒忌吃哪些食物", "disease_no_eat"),
        ("高血压哪些食物要避免", "disease_no_eat"),
        ("感冒吃什么好", "disease_do_eat"),
        ("糖尿病适合吃什么", "disease_do_eat"),
        ("胃病推荐吃什么", "disease_do_eat"),
    ],
)
def test_eat_intent_rule(q, expected):
    assert resolve_eat_intent(q) == expected


# ---------------- 回答组织 ----------------
def test_compose_out_relation():
    it = get_intent("disease_symptom")
    items = [RelatedItem("发热", EntityType.SYMPTOM, "has_symptom", "症状"),
             RelatedItem("咳嗽", EntityType.SYMPTOM, "has_symptom", "症状")]
    text = AnswerComposer().compose(it, "感冒", items, None)
    assert "感冒" in text and "发热" in text and "咳嗽" in text


def test_compose_in_relation_wording():
    it = get_intent("symptom_disease")
    items = [RelatedItem("感冒", EntityType.DISEASE, "has_symptom", "症状")]
    text = AnswerComposer().compose(it, "咳嗽", items, None)
    assert "咳嗽" in text and "感冒" in text


def test_compose_property():
    it = get_intent("disease_cause")
    profile = EntityProfile("感冒", EntityType.DISEASE, {"cause": "病毒感染"})
    text = AnswerComposer().compose(it, "感冒", [], profile)
    assert "病毒感染" in text and "病因" in text


def test_compose_empty_items_gives_honest_message():
    it = get_intent("disease_symptom")
    text = AnswerComposer().compose(it, "不存在的病", [], None)
    assert "暂未收录" in text


def test_truncate_limits_length():
    long_text = "症状" * 2000
    out = AnswerComposer.truncate(long_text, max_chars=100)
    assert len(out) <= 100 and out.endswith("…")


# ---------------- 依据校验 ----------------
def test_support_checker_no_evidence():
    ok, cov = SupportChecker().evaluate("随便说说", Evidence())
    assert ok is False and cov == 0.0


def test_support_checker_supported_answer():
    ev = Evidence(items=[RelatedItem("发热", EntityType.SYMPTOM), RelatedItem("咳嗽", EntityType.SYMPTOM)])
    ok, cov = SupportChecker().evaluate("感冒常见的症状是发热、咳嗽。", ev)
    assert ok is True and cov == 1.0


def test_support_checker_unsupported_answer():
    ev = Evidence(items=[RelatedItem("发热", EntityType.SYMPTOM), RelatedItem("咳嗽", EntityType.SYMPTOM)])
    ok, cov = SupportChecker().evaluate("建议立即服用某处方药，剂量加倍。", ev)
    assert ok is False and cov == 0.0


# ---------------- 状态与提示 ----------------
def test_status_resolution():
    empty = Evidence()
    filled = Evidence(items=[RelatedItem("发热", EntityType.SYMPTOM)])
    assert StatusResolver.resolve(empty, grounded=False) is AnswerStatus.INSUFFICIENT
    assert StatusResolver.resolve(filled, grounded=True) is AnswerStatus.OK
    assert StatusResolver.resolve(filled, grounded=False) is AnswerStatus.PARTIAL
    assert StatusResolver.resolve(filled, grounded=True, degraded=True) is AnswerStatus.DEGRADED


def test_risk_advisor_detects_diagnosis_words():
    adv = RiskAdvisor()
    assert adv.needs_boundary_note("我是不是得了糖尿病，需要吃什么药") is True
    assert adv.needs_boundary_note("感冒有哪些症状") is False


def test_disclaimer_mentions_no_diagnosis():
    assert "不构成诊断" in DISCLAIMER


def test_build_citations_traceable():
    ev = Evidence(
        subject="感冒",
        literature=[LiteratureChunk("c1", "d1", "中国全科医学", "期刊", 3, "内容", 0.9)],
    )
    cites = build_citations(ev)
    assert len(cites) == 2
    assert "第3页" in cites[1].label


# ---------------- 一义多关系（宜吃 含推荐食谱） ----------------
def test_eat_intents_cover_recipes():
    """FR-014 / FR-016：推荐口径同时覆盖 do_eat（食材）与 recommand_eat（食谱）。"""
    for key in ("disease_do_eat", "food_disease_recommend"):
        intent = get_intent(key)
        assert intent.relation in intent.all_relations
        assert "recommand_eat" in intent.all_relations
    # 忌吃只查 no_eat，不应把食谱混进来
    assert get_intent("disease_no_eat").all_relations == ("no_eat",)

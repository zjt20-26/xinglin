"""S3：Neo4j 图谱仓储集成测试（需 Neo4j 在线）。"""
from __future__ import annotations

import pytest

from contexts.medical_qa.domain.intents import get_intent
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository
from contexts.shared.errors import RetrievalError

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def repo():
    r = Neo4jGraphRepository()
    if not r.health():
        pytest.skip("Neo4j 未启动")
    yield r
    r.close()


def test_health_and_counts(repo):
    counts = repo.get_counts()
    assert counts["Disease"] > 1000
    assert counts["Symptom"] > 1000
    assert counts["Drug"] > 100
    assert counts["Food"] > 100
    assert counts["Check"] > 100


def test_disease_to_symptom(repo):
    items = repo.get_related(get_intent("disease_symptom"), "感冒")
    assert items, "感冒 应能查到症状"
    assert all(i.type is EntityType.SYMPTOM for i in items)
    assert all(i.relation_label == "症状" for i in items)


def test_symptom_to_disease_reverse(repo):
    items = repo.get_related(get_intent("symptom_disease"), "咳嗽")
    assert items, "咳嗽 应能反查到亚健康状态"
    assert all(i.type is EntityType.DISEASE for i in items)


def test_disease_profile_properties(repo):
    profile = repo.get_profile("感冒", EntityType.DISEASE)
    assert profile is not None
    assert profile.get("desc"), "感冒应含描述"
    assert profile.get("cause") or profile.get("prevent")


def test_eat_relations(repo):
    do_eat = repo.get_related(get_intent("disease_do_eat"), "糖尿病")
    no_eat = repo.get_related(get_intent("disease_no_eat"), "糖尿病")
    assert do_eat and no_eat
    # 宜吃是「食材 + 推荐食谱」的并集，两条关系都算推荐口径
    assert {i.relation_label for i in do_eat} <= {"宜吃", "推荐食谱"}
    assert all(i.relation_label == "忌吃" for i in no_eat)


def test_check_and_drug(repo):
    checks = repo.get_related(get_intent("disease_check"), "高血压")
    drugs = repo.get_related(get_intent("disease_drug"), "高血压")
    assert checks and drugs
    assert all(i.type is EntityType.CHECK for i in checks)
    assert all(i.type is EntityType.DRUG for i in drugs)


def test_complication_and_department(repo):
    comp = repo.get_related(get_intent("disease_complication"), "糖尿病")
    dept = repo.get_related(get_intent("disease_department"), "糖尿病")
    assert comp and dept
    assert all(i.type is EntityType.DEPARTMENT for i in dept)


def test_food_to_disease_reverse(repo):
    items = repo.get_related(get_intent("food_disease_limit"), "白酒")
    assert items
    assert all(i.type is EntityType.DISEASE for i in items)


def test_food_recommend_includes_recipes(repo):
    """「推荐关系」既要 do_eat（食材）也要 recommand_eat（推荐食谱），否则海带粥这类食谱查不到（FR-016）。"""
    intent = get_intent("food_disease_recommend")
    assert "recommand_eat" in intent.all_relations

    recipes = repo.get_related(intent, "海带粥")
    assert recipes, "海带粥有 16 条 recommand_eat 关系，不应为空"
    assert all(i.type is EntityType.DISEASE for i in recipes)
    assert all(i.relation_label in {"宜吃", "推荐食谱"} for i in recipes)

    ingredient = repo.get_related(intent, "鸡蛋")
    assert ingredient, "鸡蛋有 do_eat 关系"


def test_disease_eat_includes_recipes(repo):
    """亚健康状态—宜吃同样要覆盖推荐食谱：感冒在库里只有 recommand_eat。"""
    items = repo.get_related(get_intent("disease_do_eat"), "感冒")
    assert items
    assert any(i.relation == "recommand_eat" for i in items)


def test_relation_union_dedupes(repo):
    """并集查询不得返回重复实体。"""
    items = repo.get_related(get_intent("food_disease_recommend"), "鸡蛋", limit=50)
    names = [i.name for i in items]
    assert len(names) == len(set(names))


def test_limit_respected(repo):
    items = repo.get_related(get_intent("disease_symptom"), "感冒", limit=3)
    assert 0 < len(items) <= 3


def test_keyword_search_ranks_exact_first(repo):
    items = repo.find_entities_by_keyword("感冒", EntityType.DISEASE, limit=5)
    assert items and items[0].name == "感冒"


def test_keyword_search_fuzzy(repo):
    items = repo.find_entities_by_keyword("糖尿", limit=5)
    assert items
    assert any("糖尿" in i.name for i in items)


def test_unknown_entity_returns_empty(repo):
    assert repo.get_related(get_intent("disease_symptom"), "绝对不存在的病名XYZ") == []
    assert repo.get_profile("绝对不存在的病名XYZ", EntityType.DISEASE) is None


def test_illegal_relation_rejected(repo):
    from contexts.medical_qa.domain.intents import Intent, Direction

    bad = Intent(
        code="99", key="bad", name="坏意图", subject_type=EntityType.DISEASE,
        target_type=EntityType.FOOD, direction=Direction.OUT, relation="MATCH_DELETE_ALL",
    )
    with pytest.raises(RetrievalError):
        repo.get_related(bad, "感冒")

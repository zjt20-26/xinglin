"""依据校验 → 修订循环（ReAct）：路由收敛、确定性删句兜底、口语症状同义词。

这一组不依赖 Neo4j / Milvus / LLM：
- 路由是纯函数（`route_after_verify`）；
- 修订兜底在 LLM 不可用时也必须有确定行为（`QANodes.revise`）；
- 同义词表属于领域规则，直接构造 `SymptomLexicon` 验证。
"""
from __future__ import annotations

from contexts.medical_qa.application.agent.graph import (
    GENERIC_CRITIQUE,
    route_after_classify,
    route_after_verify,
)
from contexts.medical_qa.application.agent.nodes import QANodes
from contexts.medical_qa.domain.differential import SymptomLexicon
from contexts.medical_qa.domain.entities import Evidence, RelatedItem
from contexts.medical_qa.domain.value_objects import (
    EntityType,
    QuestionAnalysis,
    QuestionCategory,
    RecognizedEntity,
)
from contexts.shared.config import Settings


# ---------------- 口语症状同义词（"嗓子疼还发烧是啥病" 能进症状群） ----------------
def test_colloquial_throat_pain_maps_to_graph_term():
    lexicon = SymptomLexicon(["咽痛", "发热伴寒战", "发热", "咳嗽"])

    terms = lexicon.match("嗓子疼还发烧是啥病")

    assert terms == ["嗓子疼", "发烧"], "两个口语症状都要识别出来"
    assert lexicon.patterns_for(["嗓子疼"]) == ["咽痛"], "图谱里没有'嗓子疼'节点，必须映射到'咽痛'"
    assert "发热" in lexicon.patterns_for(["发烧"]), "发烧要能展开成图谱的'发热'"

    # 两个症状 → 满足症状群门槛，会走 differential 分支
    assert len(terms) >= 2


def test_colloquial_synonyms_are_not_graph_nodes():
    """同义词只做检索映射，不能反过来污染症状词表（术语本身不进图谱查询）。"""
    lexicon = SymptomLexicon(["咽痛"])
    assert "嗓子疼" not in lexicon.patterns_for(["咽痛"])


# ---------------- 路由：什么时候继续修，什么时候收口 ----------------
def _state(**kwargs):
    base = {
        "grounded": False,
        "stalled": False,
        "critique": ["某项断言在材料中找不到"],
        "verify_round": 0,
        "max_rounds": 5,
        "evidence": Evidence(subject="感冒", items=[RelatedItem("发热", EntityType.SYMPTOM)]),
    }
    base.update(kwargs)
    return base


def test_route_goes_to_finalize_when_grounded():
    assert route_after_verify(_state(grounded=True)) == "finalize"


def test_route_goes_to_revise_when_ungrounded_with_critique():
    assert route_after_verify(_state()) == "revise"


def test_route_stops_when_evidence_is_empty():
    """没有证据时重写只会变成编造，必须直接收口。"""
    assert route_after_verify(_state(evidence=Evidence(subject="感冒"))) == "finalize"


def test_route_stops_when_text_did_not_change():
    assert route_after_verify(_state(stalled=True)) == "finalize"


def test_route_stops_at_max_rounds():
    assert route_after_verify(_state(verify_round=5, max_rounds=5)) == "finalize"
    assert route_after_verify(_state(verify_round=4, max_rounds=5)) == "revise"


def test_route_stops_when_no_concrete_critique():
    assert route_after_verify(_state(critique=[])) == "finalize"


def test_route_does_not_differential_when_question_names_a_disease():
    """`糖尿病为什么会口渴多尿` 已点明疾病，问的是原因，不能被 2 个症状劫持成鉴别。"""
    from contexts.medical_qa.application.agent.state import empty_state

    state = empty_state("糖尿病为什么会口渴多尿")
    state["analysis"] = QuestionAnalysis(
        question=state["question"],
        category=QuestionCategory.FIXED,
        intent_key="disease_cause",
        subject=RecognizedEntity(name="糖尿病", type=EntityType.DISEASE),
    )
    state["symptoms"] = ["口渴", "多尿"]
    assert route_after_classify(state) == "fixed_lookup"


def test_route_keeps_differential_for_open_symptom_cluster():
    from contexts.medical_qa.application.agent.state import empty_state

    state = empty_state("发热咳嗽咳痰5天")
    state["analysis"] = QuestionAnalysis(question=state["question"], category=QuestionCategory.OPEN)
    state["symptoms"] = ["发热", "咳嗽", "咳痰"]
    assert route_after_classify(state) == "differential"


def test_route_keeps_differential_for_symptom_disease_intent():
    from contexts.medical_qa.application.agent.state import empty_state

    state = empty_state("嗓子疼还发烧是啥病")
    state["analysis"] = QuestionAnalysis(
        question=state["question"],
        category=QuestionCategory.FIXED,
        intent_key="symptom_disease",
    )
    state["symptoms"] = ["嗓子疼", "发烧"]
    assert route_after_classify(state) == "differential"


def test_generic_critique_only_buys_one_round():
    """覆盖率不足的泛化意见没有具体靶子，只允许它推动一轮修订。"""
    generic = [GENERIC_CRITIQUE + "，请只保留材料里明确出现的信息"]
    assert route_after_verify(_state(critique=generic, verify_round=0)) == "revise"
    assert route_after_verify(_state(critique=generic, verify_round=1)) == "finalize"


# ---------------- 修订节点：LLM 不可用时的确定性兜底 ----------------
class _FakeBuilder:
    def search_literature_multi(self, queries, top_k=5, **kwargs):
        return []


def _nodes_without_llm() -> QANodes:
    def _boom(_temperature):
        raise RuntimeError("llm down")

    return QANodes(builder=_FakeBuilder(), settings=Settings(), llm_factory=_boom)


def test_revise_removes_unsupported_sentences_without_llm():
    nodes = _nodes_without_llm()
    evidence = Evidence(subject="感冒", items=[RelatedItem("发热", EntityType.SYMPTOM)])
    state = {
        "question": "感冒有哪些症状",
        "answer_text": "感冒常见发热和鼻塞，一般预后良好，多数人一周左右可以自行恢复。"
        "另外服用某某胶囊三天即可痊愈。",
        "critique": ["服用某某胶囊三天即可痊愈"],
        "evidence": evidence,
        "steps": [],
        "errors": [],
        "verify_round": 0,
    }

    result = nodes.revise(state)

    assert "某某胶囊" not in result["answer_text"], "被点名的无依据断言必须删掉"
    assert "发热" in result["answer_text"], "有依据的部分要保留"
    assert result["verify_round"] == 1
    assert "revise:template" in result["steps"]
    assert "revise:llm_unavailable" in result["steps"], "LLM 不可用要留在轨迹里，便于排查"


def test_revise_falls_back_to_insufficient_when_everything_is_unsupported():
    nodes = _nodes_without_llm()
    evidence = Evidence(subject="感冒", items=[RelatedItem("发热", EntityType.SYMPTOM)])
    state = {
        "question": "感冒怎么治",
        "answer_text": "服用某某胶囊三天即可痊愈。",
        "critique": ["服用某某胶囊三天即可痊愈"],
        "evidence": evidence,
        "steps": [],
        "errors": [],
        "verify_round": 0,
    }

    result = nodes.revise(state)

    assert "某某胶囊" not in result["answer_text"]
    assert "未涵盖" in result["answer_text"], "全删干净时要如实说未涵盖，不能留空"


def test_revise_increments_round_and_marks_stalled():
    """LLM 不可用且没有可删内容时，文本不变 → 标记 stalled，路由下一跳收口。"""
    nodes = _nodes_without_llm()
    evidence = Evidence(subject="感冒", items=[RelatedItem("发热", EntityType.SYMPTOM)])
    text = "感冒常见发热，注意休息并咨询专业医生。"
    state = {
        "question": "感冒有哪些症状",
        "answer_text": text,
        "critique": ["完全不存在的断言"],
        "evidence": evidence,
        "steps": [],
        "errors": [],
        "verify_round": 2,
    }

    result = nodes.revise(state)

    assert result["verify_round"] == 3
    assert result["stalled"] is True
    assert route_after_verify({**state, **result}) == "finalize"


def test_verify_gives_generic_critique_when_answer_ignores_evidence():
    """回答只有合规话术 → 覆盖率 0，必须给出可执行的修订意见（而不是空）。"""
    nodes = _nodes_without_llm()
    evidence = Evidence(
        subject="感冒",
        items=[RelatedItem("发热", EntityType.SYMPTOM), RelatedItem("鼻塞", EntityType.SYMPTOM)],
    )
    state = {
        "question": "感冒有哪些症状",
        "answer_text": "建议咨询专业医生。",
        "evidence": evidence,
        "caveats": [],
        "steps": [],
        "errors": [],
        "verify_round": 0,
    }

    result = nodes.verify(state)

    assert result["grounded"] is False
    assert result["critique"] and result["critique"][0].startswith(GENERIC_CRITIQUE)
    assert route_after_verify({**state, **result}) == "revise"

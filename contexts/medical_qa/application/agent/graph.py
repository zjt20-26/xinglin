"""LangGraph 问答图装配。

流程（对应需求第 11 章）：
guard → classify → ├─ fixed_lookup ─┐
                    ├─ open_retrieve ┴→ generate → verify ─通过─→ finalize
                    └─ chitchat → END              ↑        │
                                                   └─ revise ┘（不通过时，最多 REACT_MAX_ROUNDS 轮）

``verify → revise → verify`` 是 ReAct 式的"审核-修订"循环：
verify 给出具体无依据断言（Reason），revise 先补检索再重写（Act），回到 verify 复核（Observation）。
只改措辞、不引入新材料；轮次上限与"文本没变化"两个条件都能让它提前收口。
"""
from __future__ import annotations

from typing import Optional

from contexts.medical_qa.application.agent.nodes import QANodes
from contexts.medical_qa.application.agent.state import QAState
from contexts.medical_qa.domain.differential import MIN_CLUSTER_SIZE
from contexts.medical_qa.domain.value_objects import AnswerStatus, EntityType, QuestionCategory
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

END = "__end__"


def route_after_guard(state: QAState) -> str:
    if state.get("status") == AnswerStatus.REJECTED.value:
        return "end"
    return "classify"


#: 这些意图本来就在问"这种表现可能是什么病"，多症状才是鉴别需求；
#: 问病因/用药/饮食时，症状只是问题里的描述，走鉴别会答非所问。
_CLUSTER_INTENTS = frozenset({"", "symptom_disease"})


def _cluster_applies(category: QuestionCategory, analysis) -> bool:
    """多症状是否应该改走鉴别分支。

    坑：`糖尿病为什么会口渴多尿` 识别出 2 个症状后若一律走 differential，
    回答会退化成"可能是糖尿病/尿崩症"——用户已经说了是糖尿病，问的是原因。
    """
    if category is QuestionCategory.FIXED:
        return (getattr(analysis, "intent_key", "") or "") in _CLUSTER_INTENTS
    if category is QuestionCategory.OPEN:
        subject = getattr(analysis, "subject", None)
        subject_type = getattr(subject, "type", None)
        return subject is None or subject_type is EntityType.SYMPTOM
    return False


def route_after_classify(state: QAState) -> str:
    analysis = state.get("analysis")
    category = analysis.category if analysis else QuestionCategory.OPEN
    if category is QuestionCategory.INVALID:
        return "reject"
    # 症状群模式：识别到 ≥2 个症状、且问题确实在问"这可能是什么病"时才走鉴别分支
    if len(state.get("symptoms") or []) >= MIN_CLUSTER_SIZE and _cluster_applies(category, analysis):
        return "differential"
    if category is QuestionCategory.FIXED:
        return "fixed_lookup"
    if category is QuestionCategory.CHITCHAT:
        return "chitchat"
    return "open_retrieve"


def route_after_fixed(state: QAState) -> str:
    analysis = state.get("analysis")
    if analysis is not None and analysis.category is QuestionCategory.OPEN:
        return "open_retrieve"
    return "generate"


#: 审核意见只有这一句时说明是"覆盖率不足"的泛化结论，没有可逐条修订的靶子，
#: 只允许它推动一轮修订，避免白白多花五次生成。
GENERIC_CRITIQUE = "回答中有材料未直接支持的内容"


def route_after_verify(state: QAState) -> str:
    """依据校验之后的走向：通过就走收口，不通过就退回修订（最多 N 轮）。"""
    if state.get("grounded", True):
        return "finalize"
    if state.get("stalled"):
        return "finalize"
    critique = list(state.get("critique") or [])
    if not critique:
        # 没有具体意见（典型是"证据为空"）时重写只会变成编造
        return "finalize"
    evidence = state.get("evidence")
    if evidence is None or evidence.is_empty():
        return "finalize"
    rounds = int(state.get("verify_round", 0))
    max_rounds = int(state.get("max_rounds") or 5)
    if rounds >= max_rounds:
        return "finalize"
    if rounds >= 1 and any(c.startswith(GENERIC_CRITIQUE) for c in critique):
        return "finalize"
    return "revise"


def reject_node(state: QAState) -> dict:
    steps = list(state.get("steps", []))
    steps.append("reject")
    return {
        "steps": steps,
        "status": AnswerStatus.REJECTED.value,
        "answer_text": "该问题涉及系统操作类指令，已拒绝处理。系统仅提供健康信息咨询。",
        "grounded": False,
    }


def build_qa_graph(nodes: QANodes, checkpointer=None):
    """构建并编译问答图。"""
    from langgraph.graph import END as LG_END
    from langgraph.graph import StateGraph

    graph = StateGraph(QAState)
    graph.add_node("guard", nodes.guard)
    graph.add_node("classify", nodes.classify)
    graph.add_node("fixed_lookup", nodes.fixed_lookup)
    graph.add_node("differential", nodes.differential)
    graph.add_node("open_retrieve", nodes.open_retrieve)
    graph.add_node("chitchat", nodes.chitchat)
    graph.add_node("reject", reject_node)
    graph.add_node("generate", nodes.generate)
    graph.add_node("verify", nodes.verify)
    graph.add_node("revise", nodes.revise)
    graph.add_node("finalize", nodes.finalize)

    graph.set_entry_point("guard")
    graph.add_conditional_edges("guard", route_after_guard, {"classify": "classify", "end": LG_END})
    graph.add_conditional_edges(
        "classify",
        route_after_classify,
        {
            "fixed_lookup": "fixed_lookup",
            "differential": "differential",
            "open_retrieve": "open_retrieve",
            "chitchat": "chitchat",
            "reject": "reject",
        },
    )
    graph.add_conditional_edges(
        "fixed_lookup", route_after_fixed, {"open_retrieve": "open_retrieve", "generate": "generate"}
    )
    graph.add_edge("differential", "generate")
    graph.add_edge("open_retrieve", "generate")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges(
        "verify", route_after_verify, {"revise": "revise", "finalize": "finalize"}
    )
    graph.add_edge("revise", "verify")
    graph.add_edge("finalize", LG_END)
    graph.add_edge("chitchat", LG_END)
    graph.add_edge("reject", LG_END)

    if checkpointer is not None:
        return graph.compile(checkpointer=checkpointer)
    return graph.compile()


class QAGraphFactory:
    """按依赖构建图实例（单例复用，避免每请求重编译）。"""

    def __init__(self, nodes: Optional[QANodes] = None) -> None:
        self._nodes = nodes
        self._graph = None

    def get(self):
        if self._graph is None:
            if self._nodes is None:
                raise RuntimeError("QAGraphFactory 未注入 nodes")
            self._graph = build_qa_graph(self._nodes)
        return self._graph

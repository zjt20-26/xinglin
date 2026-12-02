"""LangGraph 问答图装配。

流程（对应需求第 11 章）：
guard → classify → ├─ fixed_lookup ─┐
                    ├─ open_retrieve ┴→ generate → verify → finalize
                    └─ chitchat → END
"""
from __future__ import annotations

from typing import Optional

from contexts.medical_qa.application.agent.nodes import QANodes
from contexts.medical_qa.application.agent.state import QAState
from contexts.medical_qa.domain.differential import MIN_CLUSTER_SIZE
from contexts.medical_qa.domain.value_objects import AnswerStatus, QuestionCategory
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

END = "__end__"


def route_after_guard(state: QAState) -> str:
    if state.get("status") == AnswerStatus.REJECTED.value:
        return "end"
    return "classify"


def route_after_classify(state: QAState) -> str:
    analysis = state.get("analysis")
    category = analysis.category if analysis else QuestionCategory.OPEN
    if category is QuestionCategory.INVALID:
        return "reject"
    # 症状群模式：识别到 ≥2 个症状时，无论被判成固定类型还是开放式，都走鉴别分支
    if category in {QuestionCategory.FIXED, QuestionCategory.OPEN}:
        if len(state.get("symptoms") or []) >= MIN_CLUSTER_SIZE:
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
    graph.add_edge("verify", "finalize")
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

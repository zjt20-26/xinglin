"""LangGraph 状态定义。"""
from __future__ import annotations

from typing import Any, TypedDict

from contexts.medical_qa.domain.entities import Evidence
from contexts.medical_qa.domain.value_objects import QuestionAnalysis


class QAState(TypedDict, total=False):
    """问答流程状态（节点间传递）。"""

    # 输入
    question: str
    trace_id: str

    # 理解
    analysis: QuestionAnalysis
    intent_key: str
    subject: str
    prev_subject: str          # 多轮补充查询时的上一轮主体
    symptoms: list[str]        # 从问题中识别到的症状（症状群模式）
    differential: bool         # 是否走了症状群 → 候选病分支

    # 证据
    evidence: Evidence
    queries: list[str]
    retrieval_rounds: int

    # 产出
    draft_text: str
    answer_text: str
    grounded: bool
    coverage: float
    caveats: list[str]
    degraded: bool
    status: str

    # 观测
    steps: list[str]
    errors: list[str]
    meta: dict[str, Any]


def empty_state(question: str, trace_id: str = "") -> QAState:
    return QAState(
        question=question,
        trace_id=trace_id,
        analysis=QuestionAnalysis(question=question),
        intent_key="",
        subject="",
        symptoms=[],
        differential=False,
        evidence=Evidence(),
        queries=[],
        retrieval_rounds=0,
        draft_text="",
        answer_text="",
        grounded=True,
        coverage=0.0,
        caveats=[],
        degraded=False,
        status="",
        steps=[],
        errors=[],
        meta={},
    )

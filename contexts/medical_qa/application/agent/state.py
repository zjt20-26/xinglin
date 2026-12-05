"""LangGraph 状态定义。"""
from __future__ import annotations

from typing import Any, Optional, TypedDict

from contexts.medical_qa.domain.entities import Evidence
from contexts.medical_qa.domain.value_objects import QuestionAnalysis


class QAState(TypedDict, total=False):
    """问答流程状态（节点间传递）。"""

    # 输入
    question: str               # 已消解指代的问句（检索/生成都用它）
    raw_question: str           # 用户原话：guard 必须同时检查它，避免改写把非法指令洗白
    history: list[dict[str, str]]  # 当前会话的最近几轮（只用于理解指代）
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

    # 依据校验 → 修订 循环（ReAct：Reason 在 verify，Act 在 revise）
    verify_round: int           # 已修订轮次（0 表示还没修过）
    max_rounds: int             # 最多修订几轮（REACT_MAX_ROUNDS，默认 5）
    critique: list[str]         # 本轮审核结论：哪些断言缺依据 / 缺哪类信息
    stalled: bool               # 修订后文本没有变化 → 立即停止，避免空转 5 轮

    # 观测
    steps: list[str]
    errors: list[str]
    meta: dict[str, Any]


def empty_state(
    question: str,
    trace_id: str = "",
    history: Optional[list[dict[str, str]]] = None,
    raw_question: str = "",
    max_rounds: int = 5,
) -> QAState:
    return QAState(
        question=question,
        raw_question=raw_question or question,
        history=list(history or []),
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
        verify_round=0,
        max_rounds=max(1, int(max_rounds)),
        critique=[],
        stalled=False,
        steps=[],
        errors=[],
        meta={},
    )

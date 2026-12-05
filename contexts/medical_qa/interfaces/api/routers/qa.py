"""问答路由。"""
from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Request

from contexts.medical_qa.domain.identity import User
from contexts.medical_qa.domain.services import split_answer_body
from contexts.medical_qa.domain.value_objects import AnswerStatus
from contexts.medical_qa.infrastructure.activity_store import get_activity_store
from contexts.medical_qa.infrastructure.metrics_store import get_metrics_store
from contexts.medical_qa.interfaces.api.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    FeedbackReportRequest,
    FeedbackRequest,
)
from contexts.medical_qa.interfaces.api.security import require_permission
from contexts.medical_qa.interfaces.container import get_container
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["qa"])


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="自然语言健康问答",
)
def ask(
    payload: AskRequest,
    request: Request,
    user: Optional[User] = Depends(require_permission("ask")),
) -> AskResponse:
    container = get_container()
    trace_id = payload.trace_id or uuid.uuid4().hex[:12]

    container.require_ready()
    answer = container.ask_use_case.execute(
        payload.question,
        trace_id=trace_id,
        history=[turn.model_dump() for turn in payload.history],
    )
    body, _notes = split_answer_body(answer.text)

    response = AskResponse(
        answer=answer.text,
        body=body,
        status=answer.status.value,
        intents=answer.intents,
        citations=[CitationOut(**c.as_dict()) for c in answer.citations],
        caveats=answer.caveats,
        degraded=answer.degraded,
        cached=answer.cached,
        resolved_question=str(answer.meta.get("resolved_question") or ""),
        trace_id=trace_id,
        elapsed=float(answer.meta.get("elapsed", 0.0)),
        recall=(answer.meta.get("evidence") or {}).get("recall"),
    )

    # 按账号记录会话（管理员可见、本人换浏览器也能看到）；失败不影响答题
    if user is not None:
        try:
            get_activity_store().record_qa(
                user.username,
                payload.session_id,
                payload.question,
                status=response.status,
                intents=response.intents,
                body=response.body,
                elapsed=response.elapsed,
                trace_id=trace_id,
            )
        except Exception as exc:
            logger.warning("活动记录写入失败（不影响本次回答）: %s", exc)

    # 指标（访问/提问/异常）只用于大盘，失败一律降级
    try:
        get_metrics_store().record_ask(
            payload.question,
            status=response.status,
            intents=response.intents,
            username=user.username if user else "",
        )
    except Exception as exc:
        logger.warning("指标记录失败（不影响本次回答）: %s", exc)

    return response


@router.post(
    "/feedback",
    response_model=dict,
    summary="回答反馈（有用 / 没用），用于统计大盘",
)
def feedback(
    payload: FeedbackRequest,
    user: Optional[User] = Depends(require_permission("feedback")),
) -> dict:
    result = get_metrics_store().record_vote(
        payload.vote,
        question=payload.question,
        username=user.username if user else "",
        session_id=payload.session_id,
    )
    if not result.get("counted", False) and result.get("reason") == "duplicate":
        return {
            "ok": True,
            "counted": False,
            "message": "这条回答你已经评价过，评价不能修改",
        }
    return {"ok": True, "counted": True, "message": "感谢反馈，已计入运营统计"}


@router.post(
    "/feedback/report",
    response_model=dict,
    summary="上报回答有误（与资料缺口分开统计）",
)
def feedback_report(
    payload: FeedbackReportRequest,
    user: Optional[User] = Depends(require_permission("feedback")),
) -> dict:
    get_metrics_store().record_report(
        payload.question,
        payload.detail,
        username=user.username if user else "",
    )
    return {"ok": True, "message": "已上报，管理员与维护人员会在统计大盘看到"}


@router.post(
    "/ask/debug",
    response_model=dict,
    summary="调试用：返回完整流程轨迹（仅内网，需登录或 token）",
    dependencies=[Depends(require_permission("ops.status"))],
    include_in_schema=False,
)
def ask_debug(payload: AskRequest) -> dict:
    container = get_container()
    answer = container.ask_use_case.execute(payload.question)
    body, _notes = split_answer_body(answer.text)
    return {
        "question": payload.question,
        "answer": answer.text,
        "body": body,
        "status": answer.status.value,
        "intents": answer.intents,
        "citations": [c.as_dict() for c in answer.citations],
        "caveats": answer.caveats,
        "degraded": answer.degraded,
        "cached": answer.cached,
        "elapsed": float(answer.meta.get("elapsed", 0.0)),
        "steps": answer.meta.get("steps", []),
        "errors": answer.meta.get("errors", []),
        "meta": {k: v for k, v in answer.meta.items() if k != "steps"},
    }

"""问答路由。"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Request

from contexts.medical_qa.domain.services import split_answer_body
from contexts.medical_qa.domain.value_objects import AnswerStatus
from contexts.medical_qa.interfaces.api.schemas import AskRequest, AskResponse, CitationOut
from contexts.medical_qa.interfaces.container import Container, get_container
from contexts.medical_qa.interfaces.deps import require_token

router = APIRouter(prefix="/api/v1", tags=["qa"])


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="自然语言健康问答",
    dependencies=[Depends(require_token)],
)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    container = get_container()
    trace_id = payload.trace_id or uuid.uuid4().hex[:12]

    container.require_ready()
    answer = container.ask_use_case.execute(payload.question, trace_id=trace_id)
    body, _notes = split_answer_body(answer.text)

    return AskResponse(
        answer=answer.text,
        body=body,
        status=answer.status.value,
        intents=answer.intents,
        citations=[CitationOut(**c.as_dict()) for c in answer.citations],
        caveats=answer.caveats,
        degraded=answer.degraded,
        cached=answer.cached,
        trace_id=trace_id,
        elapsed=float(answer.meta.get("elapsed", 0.0)),
    )


@router.post(
    "/ask/debug",
    response_model=dict,
    summary="调试用：返回完整流程轨迹（仅内网，需 token）",
    dependencies=[Depends(require_token)],
    include_in_schema=False,
)
def ask_debug(payload: AskRequest) -> dict:
    container = get_container()
    answer = container.ask_use_case.execute(payload.question)
    return {
        "answer": answer.text,
        "status": answer.status.value,
        "steps": answer.meta.get("steps", []),
        "errors": answer.meta.get("errors", []),
        "meta": {k: v for k, v in answer.meta.items() if k != "steps"},
    }

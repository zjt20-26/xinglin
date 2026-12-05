"""本人问答历史（按账号隔离）。

前端「历史会话」「最近提问」都读这里，因此换浏览器/换设备仍能看到自己的记录；
账号之间彼此不可见（用户名只从会话里取，不接受前端传入）。
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Request

from contexts.medical_qa.domain.identity import User
from contexts.medical_qa.infrastructure.activity_store import get_activity_store
from contexts.medical_qa.interfaces.api.schemas import SessionIdsRequest
from contexts.medical_qa.interfaces.api.security import require_permission, user_from_request
from contexts.shared.errors import NotFoundError

router = APIRouter(prefix="/api/v1/activity", tags=["activity"])


def _current(request: Request) -> User:
    user = user_from_request(request)
    assert user is not None
    return user


@router.get("/sessions", response_model=list[dict], summary="我的历史会话")
def my_sessions(
    request: Request,
    limit: int = Query(default=20, ge=1, le=50),
    _: Optional[User] = Depends(require_permission("ask")),
) -> list[dict]:
    return get_activity_store().list_sessions(_current(request).username, limit=limit)


@router.get("/sessions/{session_id}", response_model=dict, summary="我的某段会话详情")
def my_session(
    request: Request,
    session_id: str,
    _: Optional[User] = Depends(require_permission("ask")),
) -> dict:
    session = get_activity_store().get_session(_current(request).username, session_id)
    if session is None:
        raise NotFoundError(detail=f"会话不存在: {session_id}", user_message="这段会话已被删除或不存在。")
    return session


@router.delete("/sessions/{session_id}", summary="删除我的某段会话")
def delete_my_session(
    request: Request,
    session_id: str,
    _: Optional[User] = Depends(require_permission("ask")),
) -> dict:
    removed = get_activity_store().delete_session(_current(request).username, session_id)
    if not removed:
        raise NotFoundError(detail=f"会话不存在: {session_id}", user_message="这段会话已被删除或不存在。")
    return {"ok": True}


@router.post("/sessions/delete", response_model=dict, summary="批量删除我的历史会话")
def delete_my_sessions(
    payload: SessionIdsRequest,
    request: Request,
    _: Optional[User] = Depends(require_permission("ask")),
) -> dict:
    removed = get_activity_store().delete_sessions(_current(request).username, payload.ids)
    return {"ok": True, "removed": removed, "message": f"已删除 {removed} 段会话"}


@router.get("/questions", response_model=list[dict], summary="我的最近提问")
def my_questions(
    request: Request,
    limit: int = Query(default=12, ge=1, le=50),
    _: Optional[User] = Depends(require_permission("ask")),
) -> list[dict]:
    return get_activity_store().recent_questions(_current(request).username, limit=limit)

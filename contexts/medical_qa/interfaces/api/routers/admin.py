"""系统管理员：账号管理 + 异常记录 + 权限审计。

权限点：``admin.users`` / ``admin.incidents`` / ``admin.audit``；
统计大盘在 ``report.py``（``report.view``，只读）；
知识库入库与统计在 ``ops.py``（``admin.data``）。
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Request

from contexts.medical_qa.domain.identity import User
from contexts.medical_qa.infrastructure.activity_store import get_activity_store
from contexts.medical_qa.infrastructure.audit_store import ACTION_LABELS, get_audit_store
from contexts.medical_qa.infrastructure.user_store import get_user_store
from contexts.medical_qa.interfaces.api.incidents import get_incident_log
from contexts.medical_qa.interfaces.api.schemas import (
    CreateUserRequest,
    IncidentOut,
    SessionIdsRequest,
    UpdateUserRequest,
    UserOut,
)
from contexts.medical_qa.interfaces.api.security import require_permission
from contexts.shared.errors import InvalidQueryError

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


def _bad_request(message: str) -> InvalidQueryError:
    return InvalidQueryError(detail=message, user_message=message)


@router.get("/users", response_model=list[UserOut], summary="账号列表")
def list_users(_: Optional[User] = Depends(require_permission("admin.users"))) -> list[UserOut]:
    return [UserOut(**u.as_dict()) for u in get_user_store().list_users()]


@router.post("/users", response_model=UserOut, summary="新建账号")
def create_user(
    payload: CreateUserRequest,
    _: Optional[User] = Depends(require_permission("admin.users")),
) -> UserOut:
    try:
        user = get_user_store().create(
            payload.username, payload.display_name or payload.username, payload.role, payload.password
        )
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc
    return UserOut(**user.as_dict())


@router.patch("/users/{username}", response_model=UserOut, summary="修改账号（角色/状态/重置密码）")
def update_user(
    username: str,
    payload: UpdateUserRequest,
    request: Request,
    current: Optional[User] = Depends(require_permission("admin.users")),
) -> UserOut:
    if current is not None and current.username == username and payload.disabled:
        raise _bad_request("不能停用当前登录的账号")
    try:
        user = get_user_store().update(
            username,
            display_name=payload.display_name,
            role=payload.role,
            disabled=payload.disabled,
            password=payload.password,
        )
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc
    return UserOut(**user.as_dict())


@router.get("/incidents", response_model=list[IncidentOut], summary="最近的异常记录")
def list_incidents(
    limit: int = Query(default=50, ge=1, le=200),
    _: Optional[User] = Depends(require_permission("admin.incidents")),
) -> list[IncidentOut]:
    return [IncidentOut(**item) for item in get_incident_log().recent(limit)]


@router.delete("/incidents", summary="清空异常记录")
def clear_incidents(_: Optional[User] = Depends(require_permission("admin.incidents"))) -> dict:
    get_incident_log().clear()
    return {"ok": True}


# ---------------- 权限审计 ----------------
@router.get("/audit", response_model=dict, summary="权限审计：谁在什么时候上传/修改/删除了知识")
def audit_log(
    limit: int = Query(default=100, ge=1, le=300),
    action: str = Query(default="", max_length=32, description="按动作过滤，如 upload/delete/ingest"),
    _: Optional[User] = Depends(require_permission("admin.audit")),
) -> dict:
    return {
        "items": get_audit_store().recent(limit=limit, action=action),
        "actions": [{"key": key, "label": label} for key, label in ACTION_LABELS.items()],
        "scope": "知识库与检索参数（只读留痕，不可改删）",
    }


# ---------------- 用户动态（会话与提问记录） ----------------
@router.get("/activity", response_model=list[dict], summary="各账号的会话与提问统计")
def activity_overview(
    _: Optional[User] = Depends(require_permission("admin.activity")),
) -> list[dict]:
    store = get_activity_store()
    rows = []
    for user in get_user_store().list_users():
        summary = store.summary(user.username)
        rows.append(
            {
                "username": user.username,
                "display_name": user.display_name,
                "role_label": user.role_label,
                "disabled": user.disabled,
                **summary,
            }
        )
    rows.sort(key=lambda r: r["last_active"], reverse=True)
    return rows


@router.get("/activity/{username}", response_model=dict, summary="某账号的会话与最近提问")
def activity_detail(
    username: str,
    limit: int = Query(default=30, ge=1, le=50),
    _: Optional[User] = Depends(require_permission("admin.activity")),
) -> dict:
    user = get_user_store().get(username)
    if user is None:
        raise _bad_request("账号不存在")
    store = get_activity_store()
    return {
        "username": user.username,
        "display_name": user.display_name,
        "role_label": user.role_label,
        "summary": store.summary(user.username),
        "sessions": store.list_sessions(user.username, limit=limit),
        "questions": store.recent_questions(user.username, limit=50),
    }


@router.post(
    "/activity/{username}/sessions/delete",
    response_model=dict,
    summary="批量删除某账号的历史会话（管理员）",
)
def admin_delete_sessions(
    username: str,
    payload: SessionIdsRequest,
    current: Optional[User] = Depends(require_permission("admin.activity")),
) -> dict:
    user = get_user_store().get(username)
    if user is None:
        raise _bad_request("账号不存在")
    removed = get_activity_store().delete_sessions(username, payload.ids)
    # 删别人的问答记录是敏感动作，留审计痕迹（自助删除不记，避免噪音）
    get_audit_store().record(
        actor=current.username if current else "api-token",
        role_label=current.role_label if current else "机器凭证",
        action="history_delete",
        target=f"{username} 的 {removed} 段会话",
        detail="管理员批量删除问答记录",
    )
    return {
        "ok": True,
        "removed": removed,
        "message": f"已删除 {user.display_name} 的 {removed} 段会话",
    }


@router.get(
    "/activity/{username}/sessions/{session_id}",
    response_model=dict,
    summary="某账号的某段会话内容",
)
def activity_session(
    username: str,
    session_id: str,
    _: Optional[User] = Depends(require_permission("admin.activity")),
) -> dict:
    session = get_activity_store().get_session(username, session_id)
    if session is None:
        raise _bad_request("会话不存在")
    return session

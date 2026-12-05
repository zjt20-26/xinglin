"""登录 / 登出 / 当前用户 / 改密。"""
from __future__ import annotations

import threading
from collections import deque
from time import time

from fastapi import APIRouter, Request, Response

from contexts.medical_qa.infrastructure.user_store import get_user_store
from contexts.medical_qa.interfaces.api.schemas import (
    ChangePasswordRequest,
    LoginRequest,
    LoginResponse,
    ProfileUpdateRequest,
    UserOut,
)
from contexts.medical_qa.interfaces.api.security import issue_session, user_from_request
from contexts.medical_qa.domain.identity import User
from contexts.shared.config import get_settings
from contexts.shared.errors import (
    InvalidCredentialsError,
    InvalidQueryError,
    RateLimitedError,
)
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

LOGIN_LIMIT_PER_MINUTE = 20


class _LoginThrottle:
    """按来源 IP 的登录频控（失败也算一次，避免密码爆破）。"""

    def __init__(self) -> None:
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int = LOGIN_LIMIT_PER_MINUTE) -> None:
        now = time()
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] < now - 60:
                bucket.popleft()
            if len(bucket) >= max(1, limit):
                raise RateLimitedError(detail=f"登录过于频繁: {key}")
            bucket.append(now)


_throttle = _LoginThrottle()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _set_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key=settings.session_cookie,
        value=token,
        max_age=max(1, settings.session_ttl_hours) * 3600,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


@router.post("/login", response_model=LoginResponse, summary="登录（三种角色共用）")
def login(payload: LoginRequest, request: Request, response: Response) -> LoginResponse:
    _throttle.check(_client_ip(request), get_settings().login_rate_limit)
    user = get_user_store().authenticate(payload.username, payload.password)
    if user is None:
        logger.info("登录失败: user=%s ip=%s", payload.username[:32], _client_ip(request))
        raise InvalidCredentialsError(detail="用户名或密码不正确")
    _set_cookie(response, issue_session(user))
    logger.info("登录成功: %s(%s)", user.username, user.role.value)
    return LoginResponse(user=UserOut(**user.as_dict()))


@router.post("/logout", summary="退出登录")
def logout(response: Response) -> dict:
    settings = get_settings()
    response.delete_cookie(settings.session_cookie, path="/")
    return {"ok": True}


@router.get("/me", response_model=LoginResponse, summary="当前登录用户")
def me(request: Request) -> LoginResponse:
    user: User = user_from_request(request)  # 未登录 → 401 统一错误体
    return LoginResponse(user=UserOut(**user.as_dict()))


@router.patch(
    "/profile",
    response_model=LoginResponse,
    summary="修改个人资料（姓名 / 手机 / 邮箱 / 科室 / 头像）",
)
def update_profile(payload: ProfileUpdateRequest, request: Request) -> LoginResponse:
    user = user_from_request(request)
    assert user is not None
    fields = payload.model_dump(exclude_unset=True)
    if not fields:
        return LoginResponse(user=UserOut(**user.as_dict()))
    try:
        updated = get_user_store().update_profile(user.username, **fields)
    except ValueError as exc:
        raise InvalidQueryError(detail=str(exc), user_message=str(exc)) from exc
    logger.info("个人资料已更新: %s (%s)", user.username, ", ".join(fields))
    return LoginResponse(user=UserOut(**updated.as_dict()))


@router.post("/password", summary="修改自己的密码")
def change_password(
    payload: ChangePasswordRequest, request: Request, response: Response
) -> dict:
    user = user_from_request(request)
    assert user is not None
    try:
        updated = get_user_store().change_password(
            user.username, payload.old_password, payload.new_password
        )
    except ValueError as exc:
        raise InvalidQueryError(detail=str(exc), user_message=str(exc)) from exc
    # 密码变了 → 重新签发，避免当前会话因版本不一致被踢
    _set_cookie(response, issue_session(updated))
    logger.info("密码已修改: %s", user.username)
    return {"ok": True}

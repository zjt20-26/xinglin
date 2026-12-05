"""会话签发与访问控制。

设计取舍：
- **签名 Cookie**（HMAC-SHA256）而非 JWT：少一个依赖，服务端无需存会话表；
- 会话里带「密码版本」：改密/重置后旧会话立即失效；
- 每次请求回查账号库：停用账号立即生效（管理员踢人不必等 Cookie 过期）；
- 页面访问失败跳登录页，接口访问失败回统一 JSON 错误体（`code/message/trace_id`）。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from typing import Optional

from fastapi import Header, Request
from fastapi.responses import RedirectResponse

from contexts.medical_qa.domain.identity import Role, User
from contexts.medical_qa.infrastructure.user_store import get_user_store
from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import (
    AuthenticationError,
    PermissionDeniedError,
)
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

_secret_lock = threading.Lock()
_secret_cache: Optional[str] = None


# ---------------- 签名密钥 ----------------
def get_secret(settings: Optional[Settings] = None) -> str:
    """优先用环境变量；否则读/生成 data/security/secret.key（重启后会话仍有效）。"""
    global _secret_cache
    settings = settings or get_settings()
    if settings.auth_secret:
        return settings.auth_secret
    if _secret_cache:
        return _secret_cache
    with _secret_lock:
        if _secret_cache:
            return _secret_cache
        path = settings.secret_file
        try:
            if path.is_file():
                _secret_cache = path.read_text(encoding="utf-8").strip()
            if not _secret_cache:
                path.parent.mkdir(parents=True, exist_ok=True)
                _secret_cache = secrets.token_urlsafe(48)
                path.write_text(_secret_cache, encoding="utf-8")
                try:
                    os.chmod(path, 0o600)
                except OSError:  # Windows 下不保证生效
                    pass
                logger.info("已生成会话签名密钥: %s", path)
        except OSError as exc:
            logger.error("会话密钥读写失败，改用进程内随机密钥（重启后需重新登录）: %s", exc)
            _secret_cache = secrets.token_urlsafe(48)
        return _secret_cache or ""


def reset_secret_cache() -> None:
    global _secret_cache
    _secret_cache = None


# ---------------- 会话令牌 ----------------
def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def issue_session(user: User, settings: Optional[Settings] = None) -> str:
    settings = settings or get_settings()
    payload = {
        "u": user.username,
        "r": user.role.value,
        "pv": get_user_store().get_password_version(user.username),
        "exp": int(time.time()) + max(1, settings.session_ttl_hours) * 3600,
    }
    body = _b64e(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    signature = hmac.new(get_secret(settings).encode("utf-8"), body.encode("ascii"), hashlib.sha256)
    return body + "." + _b64e(signature.digest())


def read_session(token: str, settings: Optional[Settings] = None) -> Optional[dict]:
    settings = settings or get_settings()
    if not token or "." not in token:
        return None
    body, _, sig = token.partition(".")
    expected = hmac.new(get_secret(settings).encode("utf-8"), body.encode("ascii"), hashlib.sha256)
    if not hmac.compare_digest(_b64e(expected.digest()), sig):
        return None
    try:
        payload = json.loads(_b64d(body).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or int(payload.get("exp", 0)) < time.time():
        return None
    return payload


# ---------------- 当前用户 ----------------
def user_from_request(request: Request, *, raise_on_missing: bool = True) -> Optional[User]:
    settings = get_settings()
    payload = read_session(request.cookies.get(settings.session_cookie, ""), settings)
    if not payload:
        if raise_on_missing:
            raise AuthenticationError(detail="缺少或过期的会话 Cookie")
        return None

    username = str(payload.get("u", ""))
    user = get_user_store().get(username)
    if user is None or user.disabled:
        if raise_on_missing:
            raise AuthenticationError(detail=f"账号不可用: {username}")
        return None
    # 密码已变更 → 旧会话作废
    if str(payload.get("pv", "")) != get_user_store().get_password_version(username):
        if raise_on_missing:
            raise AuthenticationError(detail="密码已变更，需重新登录")
        return None
    return user


def _token_valid(x_api_token: Optional[str]) -> bool:
    expected = get_settings().api_access_token
    return bool(expected) and bool(x_api_token) and hmac.compare_digest(x_api_token, expected)


def require_permission(permission: str):
    """接口依赖：需要登录且具备权限；配置了 API_ACCESS_TOKEN 时也接受机器凭证。"""

    def dependency(
        request: Request, x_api_token: Optional[str] = Header(default=None, alias="X-API-Token")
    ) -> Optional[User]:
        if _token_valid(x_api_token):
            return None
        user = user_from_request(request)
        assert user is not None
        if not user.can(permission):
            raise PermissionDeniedError(detail=f"{user.username} 缺少权限 {permission}")
        return user

    return dependency


def require_login(
    request: Request, x_api_token: Optional[str] = Header(default=None, alias="X-API-Token")
) -> Optional[User]:
    """接口依赖：登录即可（或使用机器凭证）。"""
    if _token_valid(x_api_token):
        return None
    return user_from_request(request)


# ---------------- 页面守卫 ----------------
def page_guard(request: Request, permission: str):
    """页面访问：未登录跳登录页，权限不足跳自己的首页。返回 RedirectResponse 或 None。"""
    user = user_from_request(request, raise_on_missing=False)
    if user is None:
        target = request.url.path
        if request.url.query:
            target = f"{target}?{request.url.query}"
        return RedirectResponse(url=f"/login?next={target}", status_code=303)
    if not user.can(permission):
        logger.info("角色越权访问被重定向: %s -> %s", user.username, user.home)
        return RedirectResponse(url=user.home, status_code=303)
    return None


def role_home(role: Role) -> str:
    from contexts.medical_qa.domain.identity import ROLE_HOME

    return ROLE_HOME.get(role.value, "/")

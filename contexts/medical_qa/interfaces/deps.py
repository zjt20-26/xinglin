"""接口层依赖：访问控制（13.4）与请求限流。"""
from __future__ import annotations

import threading
import time
from collections import deque

from fastapi import Header, HTTPException, Request, status

from contexts.shared.config import get_settings
from contexts.shared.errors import InvalidQueryError


def require_token(x_api_token: str | None = Header(default=None, alias="X-API-Token")) -> None:
    """配置了 API_ACCESS_TOKEN 时校验请求头；未配置则跳过（本地/内网模式）。"""
    expected = get_settings().api_access_token
    if not expected:
        return
    if not x_api_token or x_api_token != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "UNAUTHORIZED", "message": "访问凭证无效"},
        )


class RateLimiter:
    """进程内滑动窗口限流（单实例部署够用；多实例请换 Redis）。"""

    def __init__(self, limit_per_minute: int = 60) -> None:
        self.limit = max(1, limit_per_minute)
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.time()
        window_start = now - 60
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] < window_start:
                bucket.popleft()
            if len(bucket) >= self.limit:
                raise InvalidQueryError("请求过于频繁", user_message="请求过于频繁，请稍后再试。")
            bucket.append(now)


_limiter: RateLimiter | None = None


def get_rate_limiter() -> RateLimiter:
    global _limiter
    if _limiter is None:
        _limiter = RateLimiter(get_settings().rate_limit_per_minute)
    return _limiter


async def rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    get_rate_limiter().check(client)

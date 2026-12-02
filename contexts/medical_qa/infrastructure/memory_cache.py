"""进程内缓存实现（FR-028/029、12.4）。

- TTL + LRU：避免重复问题重复计算；
- SingleFlight：相同问题并发到达时只执行一次，其余等待结果（NFR-PERF-02）；
- 任何缓存异常都被吞掉，绝不影响问答主流程（12.4）。
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Optional

from contexts.shared.logging import get_logger

logger = get_logger(__name__)

_PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’()（）【】\[\]…—\-~·,.!?;:'\"<>]+")


def normalize_question(text: str) -> str:
    """归一化：去空白与标点、统一大小写。"""
    return _PUNCT_RE.sub("", (text or "").strip()).lower()


def cache_key(question: str, namespace: str = "qa") -> str:
    digest = hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()[:32]
    return f"{namespace}:{digest}"


class TTLCache:
    """线程安全的 TTL + LRU 缓存。"""

    def __init__(self, max_size: int = 512, ttl_seconds: int = 3600) -> None:
        self.max_size = max(1, max_size)
        self.ttl = max(1, ttl_seconds)
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self._misses += 1
                return None
            expires_at, value = item
            if expires_at < time.time():
                self._data.pop(key, None)
                self._misses += 1
                return None
            self._data.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        with self._lock:
            self._data[key] = (time.time() + (ttl or self.ttl), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "size": len(self._data),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round(self._hits / total, 3) if total else 0.0,
            }


class SingleFlight:
    """相同 key 的并发调用合并为一次执行。"""

    def __init__(self) -> None:
        self._locks: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def run(self, key: str, func: Callable[[], Any]) -> tuple[Any, bool]:
        """返回 (结果, 是否为本次实际执行)。"""
        with self._lock:
            event = self._locks.get(key)
            leader = event is None
            if leader:
                event = threading.Event()
                self._locks[key] = event

        if not leader:
            event.wait(timeout=120)  # 等待首个调用完成
            return None, False

        try:
            return func(), True
        finally:
            with self._lock:
                self._locks.pop(key, None)
            event.set()

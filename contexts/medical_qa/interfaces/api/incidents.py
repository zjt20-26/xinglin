"""异常记录（管理端排查用）。

只保留**脱敏后**的字段：时间、trace_id、路径、HTTP 状态、错误码、用户可读文案。
绝不记录请求体、堆栈、连接串（13.3 / ACC-031）。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Incident:
    time: str
    trace_id: str
    path: str
    status: int
    code: str
    message: str

    def as_dict(self) -> dict:
        return {
            "time": self.time,
            "trace_id": self.trace_id,
            "path": self.path,
            "status": self.status,
            "code": self.code,
            "message": self.message,
        }


@dataclass
class IncidentLog:
    """进程内环形缓冲；重启即清空（异常排查本就是短期需求）。"""

    capacity: int = 200
    _items: deque = field(default_factory=deque)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def record(
        self,
        *,
        path: str,
        status: int,
        code: str,
        message: str,
        trace_id: str = "",
        when: Optional[float] = None,
    ) -> None:
        item = Incident(
            time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(when or time.time())),
            trace_id=trace_id,
            path=path,
            status=int(status),
            code=code,
            message=message,
        )
        with self._lock:
            self._items.appendleft(item)
            while len(self._items) > self.capacity:
                self._items.pop()

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return [i.as_dict() for i in list(self._items)[: max(1, limit)]]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def count(self) -> int:
        with self._lock:
            return len(self._items)


_log = IncidentLog()


def get_incident_log() -> IncidentLog:
    return _log

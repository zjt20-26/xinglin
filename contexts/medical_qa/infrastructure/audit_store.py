"""权限审计：谁在什么时候对知识做了什么。

需求口径（系统管理员）：「谁在什么时候上传、修改、删除了知识，记录下来」。
因此这里只记**知识库相关**的操作（上传 / 入库更新 / 删除），外加运维台改动检索参数
（同样是"有权限才能做"的动作，排查问题时往往要一起看）。

只记录审计必需字段：时间、操作人、角色、动作、对象、说明、结果。
不记录请求体、文件内容、堆栈；单进程保留最近 500 条并落 ``data/audit/audit.json``。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from contexts.shared.config import Settings, get_settings
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

#: 动作 → 中文标签（UI 与接口共用同一张表，避免两处写法漂移）
ACTION_LABELS: dict[str, str] = {
    "upload": "上传文献",
    "delete": "删除文献",
    "ingest": "更新知识索引",
    "config_update": "修改检索参数",
    "config_reset": "恢复默认参数",
    "history_delete": "删除问答记录",
}

MAX_ITEMS = 500


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class AuditStore:
    """追加型审计日志；写入失败只降级（不能让上传因为审计失败而失败）。"""

    def __init__(self, settings: Optional[Settings] = None, base_dir: Optional[Path] = None) -> None:
        self._settings = settings or get_settings()
        self._base = Path(base_dir) if base_dir else self._settings.audit_path
        self._lock = threading.RLock()

    @property
    def base_dir(self) -> Path:
        return self._base

    @property
    def _file(self) -> Path:
        return self._base / "audit.json"

    def _load(self) -> list[dict[str, Any]]:
        try:
            payload = json.loads(self._file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except Exception as exc:
            logger.warning("审计文件读取失败（按空处理）%s: %s", self._file, exc)
            return []
        items = payload.get("items") if isinstance(payload, dict) else None
        return items if isinstance(items, list) else []

    def record(
        self,
        *,
        actor: str,
        role_label: str,
        action: str,
        target: str,
        detail: str = "",
        ok: bool = True,
    ) -> None:
        if not actor:
            actor = "unknown"
        item = {
            "time": _now(),
            "actor": actor[:32],
            "role_label": role_label or "",
            "action": action,
            "action_label": ACTION_LABELS.get(action, action),
            "target": target[:160],
            "detail": detail[:200],
            "ok": bool(ok),
        }
        with self._lock:
            items = self._load()
            items.insert(0, item)
            items = items[:MAX_ITEMS]
            try:
                self._base.mkdir(parents=True, exist_ok=True)
                tmp = self._file.with_suffix(".tmp")
                tmp.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
                os.replace(tmp, self._file)
            except Exception as exc:
                logger.warning("审计写入失败（忽略）: %s", exc)

    def recent(self, limit: int = 100, action: str = "") -> list[dict[str, Any]]:
        with self._lock:
            items = self._load()
        if action:
            items = [i for i in items if i.get("action") == action]
        return items[: max(1, limit)]


_store: Optional[AuditStore] = None
_store_lock = threading.Lock()


def get_audit_store() -> AuditStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = AuditStore()
    return _store


def reset_audit_store() -> None:
    """测试用：丢弃缓存。"""
    global _store
    with _store_lock:
        _store = None

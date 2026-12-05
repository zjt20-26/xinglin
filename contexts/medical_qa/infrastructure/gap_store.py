"""资料缺口（问题归集）。

咨询人员的诉求："把没答上来的问题、高频疑问集中提交给知识维护员补资料"。
两类来源：

- **自动**：从问答活动记录里筛 ``status ∈ {insufficient, rejected, failed, degraded}``
  的回答，反查它对应的问题（在 ``application/services/analytics.py`` 合并）；
- **手工**：咨询人员在咨询台点「提交补资料」，可附一句备注。
  同一问题按归一化文本去重（``id = sha1(归一化文本)[:12]``），只累加次数与最近时间。

状态只有 ``open`` / ``resolved``；``resolved`` 由知识维护员补完资料后标记。
存储：``data/gaps/gaps.json``（已 gitignore）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

from contexts.shared.config import Settings, get_settings
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

MAX_ITEMS = 500
MAX_QUESTION = 500
MAX_NOTE = 200

_STRIP_RE = re.compile(r"[\s，。！？、；：“”‘’（）()【】\[\]<>《》,.!?;:'\"_\-—]+")


def normalize(text: str) -> str:
    """归一化问题文本：去空白与标点、统一小写，用于去重。"""
    return _STRIP_RE.sub("", (text or "").strip().lower())


def gap_id(text: str) -> str:
    return hashlib.sha1(normalize(text).encode("utf-8")).hexdigest()[:12]


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _trim(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


class GapStore:
    """手工提交的资料缺口（自动来源不落盘，读时从活动记录合成）。"""

    def __init__(self, settings: Optional[Settings] = None, base_dir: Optional[Path] = None) -> None:
        self._settings = settings or get_settings()
        self._base = Path(base_dir) if base_dir else self._settings.gap_path
        self._lock = threading.RLock()

    @property
    def base_dir(self) -> Path:
        return self._base

    @property
    def _file(self) -> Path:
        return self._base / "gaps.json"

    def _load(self) -> list[dict[str, Any]]:
        try:
            payload = json.loads(self._file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        except Exception as exc:
            logger.warning("资料缺口文件读取失败（按空处理）%s: %s", self._file, exc)
            return []
        items = payload.get("items") if isinstance(payload, dict) else None
        return items if isinstance(items, list) else []

    def _save(self, items: list[dict[str, Any]]) -> None:
        try:
            self._base.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self._file)
        except Exception as exc:
            logger.warning("资料缺口写入失败（忽略）: %s", exc)

    # ---------------- 写入 ----------------
    def submit(self, actor: str, question: str, note: str = "") -> dict[str, Any]:
        """提交一条资料缺口；同问题合并计数，不重复建档。"""
        question = _trim(question, MAX_QUESTION)
        if not question:
            raise ValueError("问题不能为空")
        note = _trim(note, MAX_NOTE)
        sid = gap_id(question)
        now = _now()

        with self._lock:
            items = self._load()
            for item in items:
                if item.get("id") == sid:
                    item["count"] = int(item.get("count", 1)) + 1
                    item["last_ts"] = now
                    actors = item.setdefault("actors", [])
                    if actor and actor not in actors:
                        actors.append(actor)
                    if note:
                        item["note"] = note
                    # 新提交说明问题还在，重新打开
                    item["resolved"] = False
                    item["resolved_by"] = ""
                    item["resolved_at"] = ""
                    self._save(items)
                    return item

            item = {
                "id": sid,
                "question": question,
                "note": note,
                "actors": [actor] if actor else [],
                "count": 1,
                "first_ts": now,
                "last_ts": now,
                "resolved": False,
                "resolved_by": "",
                "resolved_at": "",
            }
            items.insert(0, item)
            self._save(items[:MAX_ITEMS])
            return item

    def resolve(self, sid: str, actor: str) -> bool:
        """维护人员补完资料后归档；找不到返回 False。"""
        with self._lock:
            items = self._load()
            for item in items:
                if item.get("id") == sid:
                    item["resolved"] = True
                    item["resolved_by"] = actor
                    item["resolved_at"] = _now()
                    self._save(items)
                    return True
        return False

    # ---------------- 读取 ----------------
    def items(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._load())

    def get(self, sid: str) -> Optional[dict[str, Any]]:
        for item in self.items():
            if item.get("id") == sid:
                return item
        return None


_store: Optional[GapStore] = None
_store_lock = threading.Lock()


def get_gap_store() -> GapStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = GapStore()
    return _store


def reset_gap_store() -> None:
    """测试用：丢弃缓存。"""
    global _store
    with _store_lock:
        _store = None

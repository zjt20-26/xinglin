"""问答活动记录（按账号隔离的会话与提问流水）。

为什么要落服务端：
- 「历史会话」原先只存在浏览器 localStorage，同一台机器上换个账号登录就能看到别人的对话，
  换浏览器又全部丢失；
- 管理员需要能看到各账号的会话与提问（排查"为什么这个问题答错了"）。

存储策略（内网小体量，够用且可迁移）：
- 一个账号一个 JSON 文件：`data/activity/<username>.json`（已 gitignore）；
- 每账号最多 30 段会话、每段最多 60 条消息；正文截断到 1500 字，避免文件无限膨胀；
- 读写走进程内锁 + 临时文件替换，保证不会写出半个 JSON。
"""
from __future__ import annotations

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

MAX_SESSIONS = 30
MAX_MESSAGES = 60
MAX_BODY_CHARS = 1500
MAX_QUESTION_CHARS = 500
_TITLE_CHARS = 28
_SID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SAFE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _trim(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


class ActivityStore:
    """按账号存会话；同一进程内串行写入。"""

    def __init__(self, settings: Optional[Settings] = None, base_dir: Optional[Path] = None) -> None:
        self._settings = settings or get_settings()
        self._base = Path(base_dir) if base_dir else self._settings.activity_path
        self._lock = threading.RLock()

    @property
    def base_dir(self) -> Path:
        return self._base

    def _path(self, username: str) -> Path:
        name = (username or "").strip()
        if not _SAFE_NAME_RE.match(name):
            # 用户名之外的值不应该出现在这里；兜底避免路径穿越
            safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:64] or "unknown"
            name = "u_" + safe
        return self._base / f"{name}.json"

    def _load(self, username: str) -> dict[str, Any]:
        path = self._path(username)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"version": 1, "username": username, "sessions": []}
        except Exception as exc:
            logger.warning("活动记录读取失败（按空处理）%s: %s", path, exc)
            return {"version": 1, "username": username, "sessions": []}
        if not isinstance(payload, dict) or not isinstance(payload.get("sessions"), list):
            return {"version": 1, "username": username, "sessions": []}
        return payload

    def _save(self, username: str, payload: dict[str, Any]) -> None:
        self._base.mkdir(parents=True, exist_ok=True)
        path = self._path(username)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    # ---------------- 写入 ----------------
    def record_qa(
        self,
        username: str,
        session_id: str,
        question: str,
        *,
        status: str = "",
        intents: Optional[list[str]] = None,
        body: str = "",
        elapsed: float = 0.0,
        trace_id: str = "",
    ) -> None:
        """记录一轮问答（用户问题 + 回答摘要）。用户名/会话号不合法时静默跳过。"""
        if not username or not _SAFE_NAME_RE.match(username):
            return
        sid = session_id if _SID_RE.match(session_id or "") else f"s{int(time.time() * 1000)}"

        with self._lock:
            payload = self._load(username)
            sessions: list[dict[str, Any]] = payload["sessions"]
            session = next((s for s in sessions if s.get("id") == sid), None)
            now = _now()
            if session is None:
                session = {
                    "id": sid,
                    "title": _trim(question, _TITLE_CHARS),
                    "created_at": now,
                    "updated_at": now,
                    "messages": [],
                }
                sessions.insert(0, session)

            session["updated_at"] = now
            session.setdefault("messages", []).extend(
                [
                    {"role": "user", "text": _trim(question, MAX_QUESTION_CHARS), "ts": now},
                    {
                        "role": "assistant",
                        "status": status,
                        "intents": list(intents or []),
                        "body": _trim(body, MAX_BODY_CHARS),
                        "elapsed": round(float(elapsed or 0.0), 2),
                        "trace_id": trace_id,
                        "ts": now,
                    },
                ]
            )
            session["messages"] = session["messages"][-MAX_MESSAGES:]

            # 最近更新的排在最前，并限制总段数
            sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
            payload["sessions"] = sessions[:MAX_SESSIONS]
            self._save(username, payload)

    def delete_session(self, username: str, session_id: str) -> bool:
        with self._lock:
            payload = self._load(username)
            before = len(payload["sessions"])
            payload["sessions"] = [s for s in payload["sessions"] if s.get("id") != session_id]
            if len(payload["sessions"]) == before:
                return False
            self._save(username, payload)
            return True

    def delete_sessions(self, username: str, session_ids: list[str]) -> int:
        """批量删除会话，返回真正删掉的段数（不存在的 id 静默忽略）。"""
        wanted = {str(sid) for sid in (session_ids or []) if sid}
        if not wanted:
            return 0
        with self._lock:
            payload = self._load(username)
            before = len(payload["sessions"])
            payload["sessions"] = [s for s in payload["sessions"] if s.get("id") not in wanted]
            removed = before - len(payload["sessions"])
            if removed:
                self._save(username, payload)
            return removed

    # ---------------- 读取 ----------------
    def list_sessions(self, username: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            sessions = self._load(username)["sessions"]
        result = []
        for session in sessions[: max(1, limit)]:
            messages = session.get("messages") or []
            result.append(
                {
                    "id": session.get("id", ""),
                    "title": session.get("title", ""),
                    "created_at": session.get("created_at", ""),
                    "updated_at": session.get("updated_at", ""),
                    "questions": sum(1 for m in messages if m.get("role") == "user"),
                    "messages": len(messages),
                }
            )
        return result

    def get_session(self, username: str, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            sessions = self._load(username)["sessions"]
        for session in sessions:
            if session.get("id") == session_id:
                return session
        return None

    def recent_questions(self, username: str, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            sessions = self._load(username)["sessions"]
        rows: list[dict[str, Any]] = []
        for session in sessions:
            for message in session.get("messages") or []:
                if message.get("role") != "user":
                    continue
                rows.append(
                    {
                        "question": message.get("text", ""),
                        "ts": message.get("ts", ""),
                        "session_id": session.get("id", ""),
                        "session_title": session.get("title", ""),
                    }
                )
        rows.sort(key=lambda r: r.get("ts", ""), reverse=True)
        return rows[: max(1, limit)]

    def recent_answers(
        self, limit: int = 200, statuses: Optional[tuple[str, ...]] = None
    ) -> list[dict[str, Any]]:
        """跨账号汇总最近的回答（管理端异常统计 / 维护端资料缺口用）。

        只读扫描本目录下的账号文件：单文件损坏按空处理，绝不抛出，
        避免一个坏文件让整个大盘打不开。
        """
        rows: list[dict[str, Any]] = []
        try:
            files = sorted(self._base.glob("*.json"))
        except OSError:
            files = []
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            username = str(payload.get("username") or path.stem)
            for session in payload.get("sessions") or []:
                if not isinstance(session, dict):
                    continue
                question = ""
                for message in session.get("messages") or []:
                    if not isinstance(message, dict):
                        continue
                    role = message.get("role")
                    if role == "user":
                        question = str(message.get("text", ""))
                        continue
                    if role != "assistant":
                        continue
                    status = str(message.get("status", ""))
                    if statuses and status not in statuses:
                        continue
                    rows.append(
                        {
                            "username": username,
                            "session_id": session.get("id", ""),
                            "session_title": session.get("title", ""),
                            "question": question,
                            "status": status,
                            "intents": list(message.get("intents") or []),
                            "ts": message.get("ts", ""),
                        }
                    )
        rows.sort(key=lambda row: row.get("ts", ""), reverse=True)
        return rows[: max(1, limit)]

    def summary(self, username: str) -> dict[str, Any]:
        with self._lock:
            sessions = self._load(username)["sessions"]
        questions = sum(
            1
            for s in sessions
            for m in (s.get("messages") or [])
            if m.get("role") == "user"
        )
        return {
            "sessions": len(sessions),
            "questions": questions,
            "last_active": sessions[0].get("updated_at", "") if sessions else "",
        }


_store: Optional[ActivityStore] = None
_store_lock = threading.Lock()


def get_activity_store() -> ActivityStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = ActivityStore()
    return _store


def reset_activity_store() -> None:
    """测试用：丢弃缓存（下次按 settings 重新定位目录）。"""
    global _store
    with _store_lock:
        _store = None

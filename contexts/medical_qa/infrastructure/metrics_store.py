"""运营指标（访问量 / 提问量 / 赞踩反馈 / 高频问题 / 异常问题）。

为什么要带「演示基线」：
内网演示环境没有历史流量，所有图表都是一根空柱子，看不出这个大盘能看什么。
因此这里按「日期」作种子生成近 7 天基线（同一天刷新数值稳定，不会跳），
返回值里标 ``baseline=True``，页面必须写明「含演示基线数据」；
真实访问/提问/点赞都在基线上**累加**，既不覆盖基线，也不改口径。

存储：``data/metrics/metrics.json``（已 gitignore）；进程内锁 + 临时文件替换，
不会写出半个 JSON。指标是辅助信息，任何写入失败都只降级、不影响问答。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from contexts.shared.config import Settings, get_settings
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

#: 近 7 天趋势长度
TREND_DAYS = 7
#: 计入「异常 / 疑似不准确」的回答状态
ABNORMAL_STATUSES = ("insufficient", "degraded", "failed", "rejected")
MAX_QUESTIONS = 200
MAX_ABNORMAL = 200
MAX_PAGES = 12
#: 已评价指纹上限（超出后清掉最早的一半，够用且不会无限增长）
MAX_VOTED = 1000
#: 「回答有误」上报明细上限
MAX_REPORTS = 200

#: 演示基线：高频问题（问题文本与图谱实体对齐，符合咨询台真实问法）
_BASELINE_QUESTIONS: tuple[tuple[str, int], ...] = (
    ("糖尿病不能吃什么", 34),
    ("百日咳有哪些症状", 28),
    ("高血压需要做哪些检查", 25),
    ("咳嗽可能是什么病", 19),
    ("感冒怎么预防", 16),
    ("发热咳嗽咳痰，考虑什么病", 12),
    ("糖尿病要吃什么药", 11),
    ("头晕对应哪些亚健康状态", 9),
    ("贫血吃什么好", 7),
)

#: 演示基线：意图分布（左栏能力目录的 name）
_BASELINE_INTENTS: tuple[tuple[str, int], ...] = (
    ("亚健康状态—症状", 42),
    ("亚健康状态—忌吃食品", 31),
    ("亚健康状态—检查", 26),
    ("症状—亚健康状态", 19),
    ("亚健康状态—治疗方式", 15),
    ("综合咨询", 12),
    ("亚健康状态—宜吃食品", 9),
)

#: 演示基线：异常 / 疑似不准确的问题（status 与真实口径一致）
_BASELINE_ABNORMAL: tuple[tuple[str, str, str, str], ...] = (
    ("长期熬夜后心悸，需要做哪些检查", "insufficient", "亚健康状态—检查", "文献库无对应片段"),
    ("最近总感觉身体不舒服，应该注意什么", "degraded", "综合咨询", "大模型超时，已降级为模板回答"),
    ("三岁孩子咳嗽两周不好怎么办", "insufficient", "症状—亚健康状态", "症状群候选不足 2 个吻合词"),
    ("尿酸高能吃海鲜吗", "partial", "亚健康状态—忌吃食品", "命中 1 条弱相关片段"),
    ("体检报告里的同型半胱氨酸偏高怎么看", "insufficient", "综合咨询", "图谱与文献均未覆盖"),
)

_BASELINE_VOTES = {"up": 132, "down": 9}
_BASELINE_PAGES = {"consult": 742, "report": 96, "admin": 38, "ops": 54}


def _seed(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _trim(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _vote_key(username: str, session_id: str, question: str) -> str:
    """同一条回答的评价指纹：账号 + 会话 + 问题，摘要后存，避免明文堆积。

    没有 ``session_id`` 就不做去重——脱离会话无法判断是不是同一条回答。
    """
    if not session_id:
        return ""
    raw = f"{(username or '').strip()}|{session_id.strip()}|{(question or '').strip()}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class MetricsStore:
    """指标计数器；单文件持久化，单进程串行写入。"""

    def __init__(self, settings: Optional[Settings] = None, base_dir: Optional[Path] = None) -> None:
        self._settings = settings or get_settings()
        self._base = Path(base_dir) if base_dir else self._settings.metrics_path
        self._lock = threading.RLock()

    @property
    def base_dir(self) -> Path:
        return self._base

    @property
    def _file(self) -> Path:
        return self._base / "metrics.json"

    # ---------------- 读写 ----------------
    def _load(self) -> dict[str, Any]:
        try:
            payload = json.loads(self._file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            payload = {}
        except Exception as exc:  # 坏文件按空处理，绝不影响业务
            logger.warning("指标文件读取失败（按空处理）%s: %s", self._file, exc)
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload.setdefault("version", 1)
        payload.setdefault("days", {})
        payload.setdefault("pages", {})
        payload.setdefault("votes", {"up": 0, "down": 0})
        payload.setdefault("questions", {})
        payload.setdefault("abnormal", [])
        payload.setdefault("voted", {})
        payload.setdefault("reports", [])
        return payload

    def _save(self, payload: dict[str, Any]) -> None:
        try:
            self._base.mkdir(parents=True, exist_ok=True)
            payload["updated_at"] = _now()
            tmp = self._file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self._file)
        except Exception as exc:  # 指标只是辅助，落盘失败不能影响问答
            logger.warning("指标写入失败（忽略）: %s", exc)

    # ---------------- 写入 ----------------
    def record_visit(self, page: str = "consult") -> None:
        """记一次页面访问（只统计内部页面，登录页不计）。"""
        key = _trim(page, 24) or "consult"
        today = date.today().strftime("%Y-%m-%d")
        with self._lock:
            payload = self._load()
            day = payload["days"].setdefault(today, {"visits": 0, "asks": 0})
            day["visits"] = int(day.get("visits", 0)) + 1
            pages = payload["pages"]
            if len(pages) < MAX_PAGES or key in pages:
                pages[key] = int(pages.get(key, 0)) + 1
            payload["days"][today] = day
            self._save(payload)

    def record_ask(
        self,
        question: str,
        *,
        status: str = "",
        intents: Optional[list[str]] = None,
        username: str = "",
    ) -> None:
        """记一次提问；异常状态同时进「异常问题」清单。"""
        question = _trim(question, 500)
        if not question:
            return
        today = date.today().strftime("%Y-%m-%d")
        now = _now()
        with self._lock:
            payload = self._load()
            day = payload["days"].setdefault(today, {"visits": 0, "asks": 0})
            day["asks"] = int(day.get("asks", 0)) + 1
            payload["days"][today] = day

            questions = payload["questions"]
            if len(questions) < MAX_QUESTIONS or question in questions:
                questions[question] = int(questions.get(question, 0)) + 1

            if status in ABNORMAL_STATUSES:
                payload["abnormal"].insert(
                    0,
                    {
                        "time": now,
                        "question": question,
                        "status": status,
                        "intent": (intents or [""])[0],
                        "username": username,
                    },
                )
                payload["abnormal"] = payload["abnormal"][:MAX_ABNORMAL]
            self._save(payload)

    def record_vote(
        self,
        vote: str,
        *,
        question: str = "",
        username: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        """记一次「有用 / 没用」反馈。

        同一条回答（账号 + 会话 + 问题）只计一次：评价只有这两档，投过就不许改判，
        否则大盘的赞踩比会被人来回点击刷出来。返回 ``{"counted": bool, "reason": str}``。
        """
        if vote not in ("up", "down"):
            return {"counted": False, "reason": "invalid"}
        question = _trim(question, 500)
        fingerprint = _vote_key(username, session_id, question)
        with self._lock:
            payload = self._load()
            voted = payload["voted"]
            if fingerprint:
                previous = voted.get(fingerprint)
                if previous:
                    return {"counted": False, "reason": "duplicate", "vote": previous}
                if len(voted) >= MAX_VOTED:
                    for key in list(voted)[: MAX_VOTED // 2]:
                        voted.pop(key, None)
                voted[fingerprint] = vote
            votes = payload["votes"]
            votes[vote] = int(votes.get(vote, 0)) + 1
            payload["votes"] = votes
            if question:
                questions = payload["questions"]
                if len(questions) < MAX_QUESTIONS or question in questions:
                    questions[question] = int(questions.get(question, 0)) + 1
            self._save(payload)
        return {"counted": True, "reason": "", "vote": vote}

    def record_report(self, question: str, detail: str = "", *, username: str = "") -> dict[str, Any]:
        """记一次「回答有误」上报。

        刻意**不**写进资料缺口：缺口是「知识没覆盖、需要补资料」，
        上报是「这条回答说错了、需要改答案或改口径」，两者的处理人、统计口径都不一样。
        """
        question = _trim(question, 500)
        detail = _trim(detail, 200)
        with self._lock:
            payload = self._load()
            reports = payload["reports"]
            reports.insert(
                0,
                {"time": _now(), "question": question, "detail": detail, "username": username or ""},
            )
            payload["reports"] = reports[:MAX_REPORTS]
            self._save(payload)
        return {"ok": True, "total": len(payload["reports"])}

    # ---------------- 读取 ----------------
    def snapshot(self) -> dict[str, Any]:
        """大盘数据：基线 + 真实值，附 ``baseline`` 标记。"""
        with self._lock:
            payload = self._load()

        today = date.today()
        trend: list[dict[str, Any]] = []
        for offset in range(TREND_DAYS - 1, -1, -1):
            day = today - timedelta(days=offset)
            key = day.strftime("%Y-%m-%d")
            h = _seed(key)
            real = payload["days"].get(key) or {}
            trend.append(
                {
                    "date": key[5:],
                    "weekday": "一二三四五六日"[day.weekday()],
                    "visits": 150 + h % 140 + int(real.get("visits", 0)),
                    "asks": 35 + (h >> 8) % 55 + int(real.get("asks", 0)),
                }
            )

        votes = payload["votes"]
        up = int(votes.get("up", 0)) + _BASELINE_VOTES["up"]
        down = int(votes.get("down", 0)) + _BASELINE_VOTES["down"]

        merged_questions: dict[str, int] = {q: c for q, c in _BASELINE_QUESTIONS}
        for question, count in (payload["questions"] or {}).items():
            merged_questions[question] = merged_questions.get(question, 0) + int(count)
        top_questions = sorted(
            ({"question": q, "count": c} for q, c in merged_questions.items()),
            key=lambda row: row["count"],
            reverse=True,
        )[:10]

        merged_intents: dict[str, int] = {name: c for name, c in _BASELINE_INTENTS}
        for item in payload["abnormal"] or []:
            name = (item or {}).get("intent") or ""
            if name:
                merged_intents[name] = merged_intents.get(name, 0) + 1
        intents = sorted(
            ({"label": k, "count": v} for k, v in merged_intents.items()),
            key=lambda row: row["count"],
            reverse=True,
        )[:8]

        abnormal: list[dict[str, Any]] = []
        for item in payload["abnormal"] or []:
            abnormal.append(
                {
                    "time": item.get("time", ""),
                    "question": item.get("question", ""),
                    "status": item.get("status", ""),
                    "intent": item.get("intent", ""),
                    "username": item.get("username", ""),
                    "detail": item.get("detail", ""),
                    "seed": False,
                }
            )
        base_time = datetime.now()
        for index, (question, status, intent, detail) in enumerate(_BASELINE_ABNORMAL):
            abnormal.append(
                {
                    "time": (base_time - timedelta(hours=5 + index * 11)).strftime("%Y-%m-%d %H:%M:%S"),
                    "question": question,
                    "status": status,
                    "intent": intent,
                    "username": "演示基线",
                    "detail": detail,
                    "seed": True,
                }
            )
        abnormal.sort(key=lambda row: row["time"], reverse=True)

        pages: dict[str, int] = {k: v for k, v in _BASELINE_PAGES.items()}
        for key, value in (payload["pages"] or {}).items():
            pages[key] = pages.get(key, 0) + int(value)

        reports = [
            {
                "time": item.get("time", ""),
                "question": item.get("question", ""),
                "detail": item.get("detail", ""),
                "username": item.get("username", ""),
            }
            for item in (payload["reports"] or [])
            if isinstance(item, dict)
        ]

        return {
            "kpi": {
                "visits": sum(row["visits"] for row in trend),
                "asks": sum(row["asks"] for row in trend),
                "up": up,
                "down": down,
                "today_visits": trend[-1]["visits"],
                "today_asks": trend[-1]["asks"],
                "abnormal": len(abnormal),
            },
            "trend": trend,
            "top_questions": top_questions,
            "votes": {
                "up": up,
                "down": down,
                "total": up + down,
                "up_rate": round(up / (up + down) * 100, 1) if (up + down) else 0.0,
            },
            "intents": intents,
            "abnormal": abnormal[:20],
            "reports": reports[:20],
            "reports_total": len(reports),
            "pages": pages,
            "baseline": True,
            "generated_at": _now(),
        }


_store: Optional[MetricsStore] = None
_store_lock = threading.Lock()


def get_metrics_store() -> MetricsStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = MetricsStore()
    return _store


def reset_metrics_store() -> None:
    """测试用：丢弃缓存（下次按 settings 重新定位目录）。"""
    global _store
    with _store_lock:
        _store = None

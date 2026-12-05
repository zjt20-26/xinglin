"""运营统计与资料缺口的聚合（纯函数，便于单测）。

职责边界：
- 指标原始数据（访问/提问/赞踩）来自 ``infrastructure/metrics_store``；
- 未答上的记录来自 ``infrastructure/activity_store.recent_answers``；
- 手工提交的缺口来自 ``infrastructure/gap_store``。

本模块只做**合并与排序**，不碰 IO，也不依赖 Web 框架。
"""
from __future__ import annotations

from typing import Any, Iterable

from contexts.medical_qa.infrastructure.gap_store import gap_id

#: 回答状态 → 中文标签（与咨询台答案卡片口径一致）
STATUS_LABELS: dict[str, str] = {
    "ok": "依据充分",
    "partial": "部分依据",
    "insufficient": "依据不足",
    "degraded": "降级回答",
    "rejected": "已拒绝",
    "failed": "未能完成",
}

#: 视为「没答上来 / 依据不足」的状态，用于自动归集资料缺口
GAP_STATUSES: tuple[str, ...] = ("insufficient", "degraded", "failed", "rejected")

#: 大盘里展示的异常问题上限
ABNORMAL_LIMIT = 12


def status_label(status: str) -> str:
    return STATUS_LABELS.get(status, status or "未知")


def build_gaps(
    unresolved: Iterable[dict[str, Any]], manual: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """把「自动识别」与「手工提交」合并成一张资料缺口清单（同问题去重）。

    自动来源每次出现都记一次 ``auto_count``，手工来源携带备注与归档状态；
    两者用同一个 ``gap_id`` 归一化，所以同一条问题不会出现两行。
    """
    merged: dict[str, dict[str, Any]] = {}

    for row in unresolved or []:
        question = str(row.get("question", "")).strip()
        if not question:
            continue
        sid = gap_id(question)
        item = merged.setdefault(
            sid,
            {
                "id": sid,
                "question": question,
                "count": 0,
                "auto_count": 0,
                "manual_count": 0,
                "sources": [],
                "statuses": [],
                "actors": [],
                "note": "",
                "first_ts": "",
                "last_ts": "",
                "resolved": False,
                "resolved_by": "",
                "resolved_at": "",
            },
        )
        item["count"] += 1
        item["auto_count"] += 1
        status = str(row.get("status", ""))
        if status and status not in item["statuses"]:
            item["statuses"].append(status)
        username = str(row.get("username", ""))
        if username and username not in item["actors"]:
            item["actors"].append(username)
        ts = str(row.get("ts", ""))
        if ts and (not item["last_ts"] or ts > item["last_ts"]):
            item["last_ts"] = ts
        if ts and (not item["first_ts"] or ts < item["first_ts"]):
            item["first_ts"] = ts
        if "auto" not in item["sources"]:
            item["sources"].append("auto")

    for row in manual or []:
        question = str(row.get("question", "")).strip()
        if not question:
            continue
        sid = str(row.get("id") or gap_id(question))
        item = merged.setdefault(
            sid,
            {
                "id": sid,
                "question": question,
                "count": 0,
                "auto_count": 0,
                "manual_count": 0,
                "sources": [],
                "statuses": [],
                "actors": [],
                "note": "",
                "first_ts": "",
                "last_ts": "",
                "resolved": False,
                "resolved_by": "",
                "resolved_at": "",
            },
        )
        item["question"] = item["question"] or question
        item["manual_count"] += int(row.get("count", 1) or 1)
        item["count"] += int(row.get("count", 1) or 1)
        if row.get("note"):
            item["note"] = str(row.get("note"))
        for actor in row.get("actors") or []:
            if actor and actor not in item["actors"]:
                item["actors"].append(actor)
        ts = str(row.get("last_ts", ""))
        if ts and (not item["last_ts"] or ts > item["last_ts"]):
            item["last_ts"] = ts
        first = str(row.get("first_ts", ""))
        if first and (not item["first_ts"] or first < item["first_ts"]):
            item["first_ts"] = first
        if "manual" not in item["sources"]:
            item["sources"].append("manual")
        if row.get("resolved"):
            item["resolved"] = True
            item["resolved_by"] = str(row.get("resolved_by", ""))
            item["resolved_at"] = str(row.get("resolved_at", ""))

    gaps = list(merged.values())
    for item in gaps:
        item["status"] = "resolved" if item["resolved"] else "open"
        item["status_label"] = status_label(item["statuses"][0]) if item["statuses"] else "人工提交"
    # 排序：未归档在前 → 出现次数多在前 → 最近出现在前（stable sort 分两步写更清楚）
    gaps.sort(key=lambda g: g.get("last_ts", ""), reverse=True)
    gaps.sort(key=lambda g: (g["resolved"], -int(g["count"])))
    return gaps


def summarize_gaps(gaps: Iterable[dict[str, Any]]) -> dict[str, Any]:
    gaps = list(gaps or [])
    open_items = [g for g in gaps if not g.get("resolved")]
    return {
        "total": len(gaps),
        "open": len(open_items),
        "resolved": len(gaps) - len(open_items),
        "questions": sum(int(g.get("count", 0)) for g in open_items),
    }


def build_dashboard(
    metrics: dict[str, Any],
    gaps: Iterable[dict[str, Any]],
    *,
    scope: str = "all",
) -> dict[str, Any]:
    """把指标快照与缺口清单拼成前端直接可渲染的大盘结构。"""
    gaps = list(gaps or [])
    summary = summarize_gaps(gaps)
    kpi = dict(metrics.get("kpi") or {})
    kpi["gaps_open"] = summary["open"]
    kpi["gaps_total"] = summary["total"]
    kpi["gaps_resolved"] = summary["resolved"]

    abnormal = []
    for row in (metrics.get("abnormal") or [])[:ABNORMAL_LIMIT]:
        abnormal.append(
            {
                "time": row.get("time", ""),
                "question": row.get("question", ""),
                "status": row.get("status", ""),
                "status_label": status_label(row.get("status", "")),
                "intent": row.get("intent", ""),
                "username": row.get("username", ""),
                "detail": row.get("detail", ""),
                "seed": bool(row.get("seed")),
            }
        )

    top_gaps = [
        {"question": g["question"], "count": int(g.get("count", 0)), "id": g["id"]}
        for g in gaps
        if not g.get("resolved")
    ][:8]

    return {
        "kpi": kpi,
        "trend": metrics.get("trend") or [],
        "top_questions": metrics.get("top_questions") or [],
        "votes": metrics.get("votes") or {"up": 0, "down": 0, "total": 0, "up_rate": 0.0},
        "intents": metrics.get("intents") or [],
        "abnormal": abnormal,
        "gaps": {"summary": summary, "top": top_gaps},
        "pages": metrics.get("pages") or {},
        "baseline": bool(metrics.get("baseline")),
        "generated_at": metrics.get("generated_at", ""),
        "scope": scope,
        "readonly": True,
    }

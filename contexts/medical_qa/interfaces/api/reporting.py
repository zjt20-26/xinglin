"""接口层的统计装配：把「指标 + 活动记录 + 资料缺口」拼成页面结构。

为什么放在 interfaces 层：``application`` 不允许 import ``infrastructure``，
而这里必须同时读三个基础设施存储（指标、活动记录、缺口），
所以只在最外层做拼装，纯计算仍然留在 ``application/services/analytics.py``。
"""
from __future__ import annotations

from typing import Any, Optional

from contexts.medical_qa.application.services.analytics import GAP_STATUSES, build_gaps
from contexts.medical_qa.infrastructure.activity_store import get_activity_store
from contexts.medical_qa.infrastructure.gap_store import get_gap_store


def collect_gaps(username: Optional[str] = None, limit: int = 400) -> list[dict[str, Any]]:
    """资料缺口 = 自动识别的未答问题 + 手工提交；传 username 只取本人的。"""
    rows = get_activity_store().recent_answers(limit=limit, statuses=GAP_STATUSES)
    manual = get_gap_store().items()
    if username:
        rows = [row for row in rows if row.get("username") == username]
        manual = [item for item in manual if username in (item.get("actors") or [])]
    return build_gaps(rows, manual)

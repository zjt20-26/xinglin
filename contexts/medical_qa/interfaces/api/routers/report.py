"""只读报表：运营统计大盘。

权限点 ``report.view``（三个角色都有），但**这里只有 GET**：
没有任何写接口，也不 import 上传/入库/配置的用例——
"咨询人员只能看报表、不能改配置和知识库"是权限表 + 这个模块共同保证的。
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends

from contexts.medical_qa.application.services.analytics import build_dashboard
from contexts.medical_qa.domain.identity import Role, User
from contexts.medical_qa.infrastructure.metrics_store import get_metrics_store
from contexts.medical_qa.interfaces.api.reporting import collect_gaps
from contexts.medical_qa.interfaces.api.security import require_permission
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/report", tags=["report"])


def _self_scope(user: Optional[User]) -> Optional[str]:
    """咨询人员只看自己；管理员/维护人员看全量（他们本来就能看活动记录）。"""
    if user is not None and user.role == Role.CONSULTANT:
        return user.username
    return None


@router.get(
    "/dashboard",
    response_model=dict,
    summary="运营统计大盘（访问/提问/赞踩/高频问题/异常，只读）",
)
def dashboard(user: Optional[User] = Depends(require_permission("report.view"))) -> dict:
    scope_user = _self_scope(user)
    try:
        gaps = collect_gaps(scope_user)
    except Exception as exc:  # 缺口读失败不影响大盘其余部分
        logger.warning("资料缺口聚合失败（按空处理）: %s", exc)
        gaps = []

    metrics = get_metrics_store().snapshot()
    data = build_dashboard(
        metrics,
        gaps,
        scope="self" if scope_user else "all",
    )
    if scope_user:
        # 咨询人员不展示他人的提问内容；演示基线里没有他的记录，自然过滤掉
        data["abnormal"] = [
            row for row in data["abnormal"] if row.get("username") in ("", scope_user)
        ]

    # 「回答有误」上报（与资料缺口分开）：咨询人员只看自己的
    reports = metrics.get("reports") or []
    if scope_user:
        reports = [row for row in reports if row.get("username") in ("", scope_user)]
        total = len(reports)
    else:
        total = int(metrics.get("reports_total", len(reports)))
    data["reports"] = reports
    data["reports_total"] = total
    return data

"""资料缺口（问题归集）：咨询人员提交 → 知识维护员补资料 → 归档。

权限划分：
- ``gaps.view``：咨询人员只能看**自己**提交/产生的缺口；管理员与维护人员看全量；
- ``gaps.submit``：咨询人员（及维护人员）提交，同问题自动合并计数；
- ``gaps.resolve``：只有知识维护员能标记「已补资料」（会重开同一问题后再提交）。
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query

from contexts.medical_qa.application.services.analytics import summarize_gaps
from contexts.medical_qa.domain.identity import Role, User
from contexts.medical_qa.infrastructure.gap_store import get_gap_store
from contexts.medical_qa.interfaces.api.reporting import collect_gaps
from contexts.medical_qa.interfaces.api.schemas import GapCreateRequest
from contexts.medical_qa.interfaces.api.security import require_permission
from contexts.shared.errors import InvalidQueryError, NotFoundError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/gaps", tags=["gaps"])


def _scope_username(user: Optional[User]) -> Optional[str]:
    if user is not None and user.role == Role.CONSULTANT:
        return user.username
    return None


@router.get("", response_model=dict, summary="资料缺口清单（咨询人员只看自己的）")
def list_gaps(
    status: str = Query(default="open", pattern="^(open|resolved|all)$"),
    user: Optional[User] = Depends(require_permission("gaps.view")),
) -> dict:
    scope_user = _scope_username(user)
    gaps = collect_gaps(scope_user)
    summary = summarize_gaps(gaps)
    if status != "all":
        gaps = [item for item in gaps if item.get("status") == status]
    return {"scope": "self" if scope_user else "all", "summary": summary, "gaps": gaps[:50]}


@router.post("", response_model=dict, summary="提交资料缺口（转给知识维护员补资料）")
def create_gap(
    payload: GapCreateRequest,
    user: Optional[User] = Depends(require_permission("gaps.submit")),
) -> dict:
    try:
        item = get_gap_store().submit(
            user.username if user else "api-token", payload.question, payload.note
        )
    except ValueError as exc:
        raise InvalidQueryError(detail=str(exc), user_message=str(exc)) from exc
    logger.info("资料缺口已提交: %s", item.get("id"))
    return {
        "ok": True,
        "message": "已提交给知识维护员；补齐资料并归档后会从这里移除",
        "gap": item,
    }


@router.post("/{gap_id}/resolve", response_model=dict, summary="标记资料缺口已补完（知识维护员）")
def resolve_gap(
    gap_id: str,
    user: Optional[User] = Depends(require_permission("gaps.resolve")),
) -> dict:
    actor = user.username if user else "api-token"
    if not get_gap_store().resolve(gap_id, actor):
        raise NotFoundError(
            detail=f"资料缺口不存在: {gap_id}",
            user_message="这条记录不存在或已被清理，刷新后再试。",
        )
    return {"ok": True, "message": "已归档，同类问题再次出现时会重新打开"}

"""元信息路由：问答能力目录与服务信息（咨询人员只读，不含管理能力）。"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from contexts.medical_qa.application.services.capabilities import build_capabilities
from contexts.medical_qa.interfaces.api.security import require_permission
from contexts.medical_qa.interfaces.api.schemas import CapabilitiesResponse, IntentCapabilityOut
from contexts.medical_qa.interfaces.container import get_container
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["meta"])


def _knowledge_summary() -> dict:
    """知识规模摘要；任一依赖异常都不影响目录本身返回（NFR-AVA-01）。"""
    summary: dict = {}
    try:
        container = get_container()
        counts = container.graph_repository.get_counts()
        summary["graph"] = counts
        summary["graph_total"] = sum(counts.values())
    except Exception as exc:  # pragma: no cover - 依赖故障
        logger.warning("能力目录：图谱统计不可用: %s", exc)
    try:
        summary["literature_chunks"] = get_container().literature_repository.count()
    except Exception as exc:  # pragma: no cover - 依赖故障
        logger.warning("能力目录：文献统计不可用: %s", exc)
    return summary


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    summary="问答能力目录（18 类固定问答 + 示例问法）",
    dependencies=[Depends(require_permission("capabilities"))],
)
def capabilities() -> CapabilitiesResponse:
    payload = build_capabilities(_knowledge_summary())
    return CapabilitiesResponse(
        intents=[IntentCapabilityOut(**item) for item in payload["intents"]],
        categories=payload["categories"],
        entity_labels=payload["entity_labels"],
        examples=payload["examples"],
        knowledge=payload["knowledge"],
        disclaimer=payload["disclaimer"],
    )

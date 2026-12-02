"""健康检查与管理路由。"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from contexts.medical_qa.interfaces.api.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
)
from contexts.medical_qa.interfaces.container import get_container
from contexts.medical_qa.interfaces.deps import require_token

router = APIRouter(tags=["ops"])


@router.get("/health", response_model=HealthResponse, summary="服务健康检查")
def health() -> HealthResponse:
    """始终返回 200，由 body 的 service 字段反映状态（14.14）。"""
    from contexts.medical_qa.interfaces.api.schemas import HealthResponse as HR

    try:
        detail = get_container().health()
        return HR(service=detail["service"], components=detail["components"])
    except Exception as exc:  # 检查本身失败也要给出可读结果
        return HR(service="degraded", components={"self": {"ok": False, "error": type(exc).__name__}})


@router.get("/api/v1/health", response_model=HealthResponse, include_in_schema=False)
def health_v1() -> HealthResponse:
    return health()


@router.post(
    "/api/v1/admin/ingest",
    response_model=IngestResponse,
    summary="文献入库（管理端，需 token）",
    dependencies=[Depends(require_token)],
)
def ingest(payload: IngestRequest) -> IngestResponse:
    container = get_container()
    report = container.ingest_use_case.execute(reset=payload.reset, limit_files=payload.limit)
    return IngestResponse(
        pdf_dir=report.pdf_dir,
        files=report.files,
        chunks=report.chunks,
        written=report.written,
        elapsed_seconds=round(report.elapsed_seconds, 2),
        errors=report.errors,
        total_in_index=container.literature_repository.count(),
    )


@router.get(
    "/api/v1/admin/stats",
    response_model=dict,
    summary="知识库统计（管理端，需 token）",
    dependencies=[Depends(require_token)],
)
def stats() -> dict:
    container = get_container()
    graph_counts = {}
    try:
        graph_counts = container.graph_repository.get_counts()
    except Exception:
        graph_counts = {}
    return {
        "graph_entities": graph_counts,
        "literature_chunks": container.literature_repository.count(),
        "intents": 18,
        "env": container.settings.env,
    }

"""健康检查、知识库管理与服务运维。

权限划分：
- ``admin.data``：文献入库、知识统计（系统管理员）
- ``ops.status`` / ``ops.maintenance`` / ``ops.retrieval`` / ``ops.version``（系统维护人员）
- ``ops.config``：在线调整检索参数；``ops.knowledge``：上传文献、查看知识库文件
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Request

from contexts.medical_qa.application.use_cases.ingest_literature import DEFAULT_PDF_DIR
from contexts.medical_qa.domain.identity import User
from contexts.medical_qa.infrastructure import runtime_config
from contexts.medical_qa.infrastructure.audit_store import get_audit_store
from contexts.medical_qa.interfaces.api.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    ProbeHit,
    RetrievalProbeRequest,
    RetrievalProbeResponse,
)
from contexts.medical_qa.interfaces.api.security import require_permission
from contexts.medical_qa.interfaces.container import get_container
from contexts.shared.errors import DependencyUnavailableError, InvalidQueryError, NotFoundError
from contexts.shared.logging import get_logger
from contexts.shared.version import VERSION

logger = get_logger(__name__)

router = APIRouter(tags=["ops"])

PDF_DIR = DEFAULT_PDF_DIR
#: 单个文献大小上限（流式写入，避免把大文件一次读进内存）
MAX_PDF_BYTES = 50 * 1024 * 1024


def _audit(user: Optional[User], action: str, target: str, detail: str = "", ok: bool = True) -> None:
    """权限审计留痕：谁在什么时候动了知识库。

    审计失败只降级记录日志，绝不能让上传/入库因此失败。
    """
    try:
        get_audit_store().record(
            actor=user.username if user else "api-token",
            role_label=user.role_label if user else "机器凭证",
            action=action,
            target=target,
            detail=detail,
            ok=ok,
        )
    except Exception as exc:  # pragma: no cover - 审计自身故障
        logger.warning("审计留痕失败（忽略）: %s", exc)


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


# ---------------- 管理端：后台数据 ----------------
@router.post(
    "/api/v1/admin/ingest",
    response_model=IngestResponse,
    summary="文献入库（管理端）",
)
def ingest(
    payload: IngestRequest,
    user: Optional[User] = Depends(require_permission("admin.data")),
) -> IngestResponse:
    container = get_container()
    report = container.ingest_use_case.execute(reset=payload.reset, limit_files=payload.limit)
    _audit(
        user,
        "ingest",
        "全部文献",
        detail=f"reset={payload.reset}，写入 {report.written} 条切片",
    )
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
    summary="知识库统计（管理端）",
    dependencies=[Depends(require_permission("admin.data"))],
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


# ---------------- 运维台：总览 ----------------
@router.get(
    "/api/v1/ops/status",
    response_model=dict,
    summary="运维总览（组件状态 / 知识规模 / 检索配置 / 版本）",
    dependencies=[Depends(require_permission("ops.status"))],
)
def ops_status() -> dict:
    container = get_container()
    settings = container.settings

    health_detail = container.health()
    try:
        graph_counts = container.graph_repository.get_counts()
    except Exception:
        graph_counts = {}
    try:
        chunks = container.literature_repository.count()
    except Exception:
        chunks = 0

    return {
        "version": VERSION,
        "env": settings.env,
        "health": health_detail,
        "knowledge": {
            "graph": graph_counts,
            "literature_chunks": chunks,
            "pdf_files": len(list(PDF_DIR.glob("*.pdf"))) if PDF_DIR.is_dir() else 0,
        },
        "retrieval": {
            "top_k": settings.retrieval_top_k,
            "min_score": settings.retrieval_min_score,
            "keyword_enabled": settings.retrieval_keyword_enabled,
            "keyword_min_coverage": settings.retrieval_keyword_min_coverage,
        },
        "models": {
            "llm": settings.llm_model,
            "llm_base_url": settings.llm_base_url,
            "embedding": Path(settings.embedding_model_path).name,
            "embedding_dim": settings.embedding_dim,
        },
        "service": {"host": settings.api_host, "port": settings.api_port, "reload": settings.api_reload},
    }


@router.post(
    "/api/v1/ops/cache/clear",
    response_model=dict,
    summary="清空回答缓存",
    dependencies=[Depends(require_permission("ops.maintenance"))],
)
def clear_cache() -> dict:
    container = get_container()
    started = time.time()
    try:
        before = len(container.answer_cache) if hasattr(container.answer_cache, "__len__") else None
        container.answer_cache.clear()
    except Exception as exc:
        raise DependencyUnavailableError("answer_cache", str(exc)) from exc
    elapsed = round(time.time() - started, 3)
    return {
        "ok": True,
        "message": f"回答缓存已清空（{'清除 %d 条，' % before if before is not None else ''}耗时 {elapsed} 秒）",
        "elapsed_seconds": elapsed,
    }


@router.post(
    "/api/v1/ops/lexical/rebuild",
    response_model=dict,
    summary="重建关键词索引（入库后或检索异常时使用）",
    dependencies=[Depends(require_permission("ops.maintenance"))],
)
def rebuild_lexical() -> dict:
    container = get_container()
    repo = container.literature_repository
    invalidate = getattr(repo, "invalidate_lexical", None)
    if invalidate is None:
        raise DependencyUnavailableError("lexical_index", "当前仓储不支持关键词索引")
    started = time.time()
    invalidate()
    # 立即重建一次，让维护人员马上知道耗时与规模，而不是把成本留给下一个用户
    rebuilt = getattr(repo, "keyword_search", None)
    chunks = 0
    if callable(rebuilt):
        try:
            rebuilt("重建索引", top_k=1, min_coverage=0.0)
            chunks = int(getattr(repo, "lexical_size", lambda: 0)())
        except Exception as exc:
            logger.warning("关键词索引重建失败: %s", exc)
    elapsed = round(time.time() - started, 2)
    return {
        "ok": True,
        "message": f"关键词索引已重建（{chunks} 条切片，耗时 {elapsed} 秒）",
        "chunks": chunks,
        "elapsed_seconds": elapsed,
    }


@router.post(
    "/api/v1/ops/retrieval/probe",
    response_model=RetrievalProbeResponse,
    summary="检索探针：同一问题的向量/关键词/融合结果",
    dependencies=[Depends(require_permission("ops.retrieval"))],
)
def retrieval_probe(payload: RetrievalProbeRequest) -> RetrievalProbeResponse:
    container = get_container()
    repo = container.literature_repository
    query, top_k = payload.query, payload.top_k

    def to_hit(chunk) -> ProbeHit:
        return ProbeHit(
            title=chunk.title,
            page=int(chunk.page),
            score=round(float(chunk.score), 4),
            snippet=chunk.content[:80].replace("\n", " "),
        )

    try:
        vector = [to_hit(c) for c in repo.search(query, top_k=top_k, score_threshold=0.0)]
    except Exception as exc:
        logger.warning("检索探针·向量失败: %s", exc)
        vector = []

    keyword = []
    kw = getattr(repo, "keyword_search", None)
    if callable(kw):
        try:
            keyword = [to_hit(c) for c in kw(query, top_k=top_k, min_coverage=0.0)]
        except Exception as exc:
            logger.warning("检索探针·关键词失败: %s", exc)

    try:
        fused = [
            to_hit(c) for c in container.evidence_builder.search_literature_multi([query], top_k=top_k)
        ]
    except Exception as exc:
        logger.warning("检索探针·融合失败: %s", exc)
        fused = []

    return RetrievalProbeResponse(vector=vector, keyword=keyword, fused=fused)


# ---------------- 运维台：检索参数（在线可改） ----------------
@router.get(
    "/api/v1/ops/config",
    response_model=dict,
    summary="检索参数（当前值 / 默认值 / 可编辑范围）",
    dependencies=[Depends(require_permission("ops.config"))],
)
def get_config() -> dict:
    return runtime_config.describe(get_container().settings)


@router.put(
    "/api/v1/ops/config",
    response_model=dict,
    summary="修改检索参数（立即生效并落盘，重启后保留）",
)
def update_config(
    payload: dict[str, Any],
    user: Optional[User] = Depends(require_permission("ops.config")),
) -> dict:
    settings = get_container().settings
    runtime_config.update(settings, payload)
    _audit(user, "config_update", "检索参数", detail=", ".join(f"{k}={v}" for k, v in payload.items()))
    return {"ok": True, "message": "参数已生效", **runtime_config.describe(settings)}


@router.post(
    "/api/v1/ops/config/reset",
    response_model=dict,
    summary="恢复检索参数默认值",
)
def reset_config(user: Optional[User] = Depends(require_permission("ops.config"))) -> dict:
    settings = get_container().settings
    runtime_config.reset(settings)
    _audit(user, "config_reset", "检索参数", detail="恢复为 .env 默认值")
    return {"ok": True, "message": "已恢复默认参数", **runtime_config.describe(settings)}


# ---------------- 运维台：知识库文件 ----------------
@router.get(
    "/api/v1/ops/knowledge",
    response_model=dict,
    summary="知识库文献列表",
    dependencies=[Depends(require_permission("ops.knowledge"))],
)
def knowledge_files() -> dict:
    if not PDF_DIR.is_dir():
        return {"files": [], "dir": str(PDF_DIR), "max_bytes": MAX_PDF_BYTES}
    files = []
    for path in sorted(PDF_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True):
        stat = path.stat()
        files.append(
            {
                "name": path.name,
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
        )
    return {"files": files, "dir": str(PDF_DIR), "max_bytes": MAX_PDF_BYTES}


@router.post(
    "/api/v1/ops/knowledge/ingest",
    response_model=IngestResponse,
    summary="入库新文献（维护人员）",
)
def ingest_knowledge(
    payload: IngestRequest,
    user: Optional[User] = Depends(require_permission("ops.knowledge")),
) -> IngestResponse:
    """与管理员入库同一用例，只是权限点不同（知识库维护归维护人员）。"""
    container = get_container()
    report = container.ingest_use_case.execute(reset=payload.reset, limit_files=payload.limit)
    _audit(
        user,
        "ingest",
        "全部文献",
        detail=f"reset={payload.reset}，{report.files} 篇 / 写入 {report.written} 条切片",
    )
    return IngestResponse(
        pdf_dir=report.pdf_dir,
        files=report.files,
        chunks=report.chunks,
        written=report.written,
        elapsed_seconds=round(report.elapsed_seconds, 2),
        errors=report.errors,
        total_in_index=container.literature_repository.count(),
    )


@router.post(
    "/api/v1/ops/knowledge/upload",
    response_model=dict,
    summary="上传一篇文献（PDF，最大 50MB）",
)
async def upload_knowledge(
    request: Request,
    filename: str = Query(..., min_length=5, max_length=160),
    user: Optional[User] = Depends(require_permission("ops.knowledge")),
) -> dict:
    """以原始字节流接收文件（不依赖 multipart 解析库）。

    上传只落盘，不自动入库；入库由维护人员确认后触发（重建索引约 1~2 分钟）。
    """
    name = Path(filename).name.strip()
    if not name.lower().endswith(".pdf"):
        raise InvalidQueryError("仅支持 PDF", user_message="只支持上传 PDF 文件")
    if name.startswith(".") or len(name) > 120:
        raise InvalidQueryError("文件名不合法", user_message="文件名不合法，请重命名后再传")

    dest = PDF_DIR / name
    if dest.exists():
        raise InvalidQueryError("文件已存在", user_message=f"《{name}》已存在，请重命名后再传")

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    try:
        with dest.open("wb") as fh:
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_PDF_BYTES:
                    raise InvalidQueryError("文件过大", user_message="文件超过 50MB，请拆分后再传")
                fh.write(chunk)
        if total == 0:
            raise InvalidQueryError("空文件", user_message="文件内容为空")
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    size_text = f"{total / 1024 / 1024:.1f}MB" if total >= 1024 * 1024 else f"{max(1, total // 1024)}KB"
    _audit(user, "upload", name, detail=f"{size_text}，尚未入库")
    return {
        "ok": True,
        "filename": name,
        "size": total,
        "message": f"《{name}》已上传（{size_text}），入库后即可检索",
    }


@router.delete(
    "/api/v1/ops/knowledge/{filename}",
    response_model=dict,
    summary="删除一篇文献（只删文件，索引需重新入库后才消失）",
)
def delete_knowledge(
    filename: str,
    user: Optional[User] = Depends(require_permission("ops.knowledge")),
) -> dict:
    name = Path(filename).name.strip()
    if not name.lower().endswith(".pdf"):
        raise InvalidQueryError("仅支持 PDF", user_message="只支持删除 PDF 文献")
    dest = PDF_DIR / name
    if not dest.is_file():
        raise NotFoundError(detail=f"文献不存在: {name}", user_message=f"《{name}》不存在或已被删除。")
    size = dest.stat().st_size
    try:
        dest.unlink()
    except OSError as exc:
        raise InvalidQueryError(detail=str(exc), user_message="删除失败，文件可能正被占用") from exc
    _audit(user, "delete", name, detail=f"{size} 字节，索引中的切片需重新入库才会消失")
    return {"ok": True, "message": f"《{name}》已删除，重新入库后索引中的片段才会消失"}

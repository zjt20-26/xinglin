"""FastAPI 应用装配。

关键约束：
- 任何异常都转成用户可读的错误体，绝不外泄堆栈/内部模块名（NFR-USE-04、ACC-031）；
- 单个请求失败不影响其他请求（14.15）；
- 三个角色三个入口：`/`（咨询）、`/admin`（管理）、`/ops`（运维），未登录一律跳登录页。
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from contexts.medical_qa.interfaces.api.incidents import get_incident_log
from contexts.medical_qa.interfaces.api.routers import (
    activity,
    admin,
    auth,
    gaps,
    meta,
    ops,
    qa,
    report,
)
from contexts.medical_qa.interfaces.api.schemas import ServiceInfo
from contexts.medical_qa.interfaces.api.security import page_guard, user_from_request
from contexts.medical_qa.interfaces.container import get_container
from contexts.medical_qa.interfaces.deps import rate_limit
from contexts.shared.config import get_settings
from contexts.shared.errors import AppError
from contexts.shared.logging import configure_logging, get_logger
from contexts.shared.version import VERSION

logger = get_logger(__name__)

#: 前端静态资源目录（与包同目录，避免依赖启动时的工作路径）
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"
LOGIN_FILE = STATIC_DIR / "login.html"
ADMIN_FILE = STATIC_DIR / "admin.html"
OPS_FILE = STATIC_DIR / "ops.html"
REPORT_FILE = STATIC_DIR / "report.html"


def _record_visit(page: str) -> None:
    """记一次页面访问（运营大盘的"访问量"口径）；失败一律忽略，绝不挡页面。"""
    try:
        from contexts.medical_qa.infrastructure.metrics_store import get_metrics_store

        get_metrics_store().record_visit(page)
    except Exception as exc:  # pragma: no cover - 指标故障不影响页面
        logger.debug("访问计数失败（忽略）: %s", exc)


def _page(file: Path):
    if file.is_file():
        return FileResponse(file, media_type="text/html; charset=utf-8")
    return JSONResponse(
        status_code=503,
        content={"code": "UI_UNAVAILABLE", "message": "前端静态资源缺失，请联系系统维护人员。"},
    )


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("服务启动，配置摘要: %s", settings.safe_summary())
        # 应用运维台保存的检索参数覆盖（data/config/retrieval.json），失败则按 .env 运行
        try:
            from contexts.medical_qa.infrastructure import runtime_config

            runtime_config.bootstrap(settings)
        except Exception as exc:
            logger.warning("检索参数覆盖加载失败（按默认配置运行）: %s", exc)
        try:
            get_container().literature_repository.ensure_ready()
        except Exception as exc:  # 预初始化失败不阻止启动（容量问题应在 /health 暴露）
            logger.warning("Milvus 预初始化失败（不影响启动）: %s", exc)
        yield
        logger.info("服务关闭")

    app = FastAPI(
        title="杏林大健康 AI 问答系统",
        description="面向大健康咨询场景的智能问答服务（知识图谱 + 文献检索 + Agent 编排）。"
        "本服务提供健康信息参考，不构成诊断或处方建议。",
        version=VERSION,
        docs_url="/docs",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if not settings.is_production else [],
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next):
        """为每个请求分配 trace_id 并记录耗时（不输出敏感内容）。"""
        trace_id = request.headers.get("X-Trace-Id") or uuid.uuid4().hex[:12]
        request.state.trace_id = trace_id
        started = time.time()
        response = await call_next(request)
        elapsed = (time.time() - started) * 1000
        response.headers["X-Trace-Id"] = trace_id
        # 静态文件是实时读盘的：加 no-cache 让浏览器每次带着 ETag 来问一次（没变就是 304），
        # 改了 css/js 刷新即可生效，不用再教用户按 Ctrl+F5。
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        logger.info(
            "%s %s -> %d (%.0fms) trace=%s",
            request.method, request.url.path, response.status_code, elapsed, trace_id,
        )
        return response

    # ---------------- 异常处理 ----------------
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError):
        trace_id = getattr(request.state, "trace_id", "")
        logger.warning("业务异常 %s: %s trace=%s", exc.code, exc.detail, trace_id)
        if exc.http_status >= 400 and exc.http_status != 404:
            get_incident_log().record(
                path=request.url.path,
                status=exc.http_status,
                code=exc.code,
                message=exc.user_message,
                trace_id=trace_id,
            )
        return JSONResponse(
            status_code=exc.http_status,
            content={**exc.to_public_dict(), "trace_id": trace_id},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError):
        trace_id = getattr(request.state, "trace_id", "")
        # 只回传字段名，不回传内部结构
        fields = ",".join(str(e.get("loc", ["?"])[-1]) for e in exc.errors()[:3])
        return JSONResponse(
            status_code=422,
            content={
                "code": "INVALID_REQUEST",
                "message": f"请求参数不合法（{fields}）",
                "trace_id": trace_id,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception):
        trace_id = getattr(request.state, "trace_id", "")
        logger.exception("未预期异常 trace=%s", trace_id)
        get_incident_log().record(
            path=request.url.path,
            status=500,
            code="INTERNAL_ERROR",
            message="服务暂时不可用，请稍后再试。",
            trace_id=trace_id,
        )
        return JSONResponse(
            status_code=500,
            content={
                "code": "INTERNAL_ERROR",
                "message": "服务暂时不可用，请稍后再试。",
                "trace_id": trace_id,
            },
        )

    # ---------------- 路由 ----------------
    app.include_router(auth.router)
    app.include_router(activity.router)
    app.include_router(ops.router)
    app.include_router(admin.router)
    app.include_router(meta.router)
    app.include_router(report.router)
    app.include_router(gaps.router)
    app.include_router(qa.router, dependencies=[Depends(rate_limit)])

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    else:  # pragma: no cover - 静态资源缺失时不影响接口服务
        logger.warning("前端静态资源目录不存在: %s", STATIC_DIR)

    # ---------------- 页面（四个入口） ----------------
    @app.get("/login", include_in_schema=False)
    def login_page(request: Request):
        user = user_from_request(request, raise_on_missing=False)
        if user is not None:
            return RedirectResponse(url=user.home, status_code=303)
        return _page(LOGIN_FILE)

    @app.get("/", include_in_schema=False)
    def index(request: Request):
        """咨询人员入口。"""
        redirect = page_guard(request, "ask")
        if redirect is not None:
            return redirect
        _record_visit("consult")
        if INDEX_FILE.is_file():
            return _page(INDEX_FILE)
        return ServiceInfo(name="杏林大健康 AI 问答系统", version=VERSION)

    @app.get("/report", include_in_schema=False)
    def report_page(request: Request):
        """只读报表入口（三个角色都能看；页面内没有任何写操作）。"""
        redirect = page_guard(request, "report.view")
        if redirect is not None:
            return redirect
        _record_visit("report")
        return _page(REPORT_FILE)

    @app.get("/admin", include_in_schema=False)
    def admin_page(request: Request):
        """系统管理员入口：账号、统计大盘、权限审计、数据、异常。"""
        redirect = page_guard(request, "admin.users")
        if redirect is not None:
            return redirect
        _record_visit("admin")
        return _page(ADMIN_FILE)

    @app.get("/ops", include_in_schema=False)
    def ops_page(request: Request):
        """系统维护人员入口：服务、知识库、检索、版本。"""
        redirect = page_guard(request, "ops.status")
        if redirect is not None:
            return redirect
        _record_visit("ops")
        return _page(OPS_FILE)

    @app.get("/api/v1/info", response_model=ServiceInfo, tags=["meta"], summary="服务基本信息")
    def info() -> ServiceInfo:
        return ServiceInfo(name="杏林大健康 AI 问答系统", version=VERSION)

    return app


app = create_app()

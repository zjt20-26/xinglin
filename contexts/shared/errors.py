"""领域/应用异常体系。

原则（对应 NFR-USE-04、ACC-031）：
- 面向用户只暴露 ``user_message``，绝不带内部堆栈、Cypher、模块名、密钥；
- 内部排查信息放 ``detail``，仅落日志。
"""
from __future__ import annotations

from typing import Optional


class AppError(Exception):
    """所有业务异常的基类。"""

    code: str = "INTERNAL_ERROR"
    user_message: str = "服务暂时不可用，请稍后再试。"
    http_status: int = 500

    def __init__(self, detail: Optional[str] = None, user_message: Optional[str] = None) -> None:
        self.detail = detail or self.user_message
        if user_message:
            self.user_message = user_message
        super().__init__(self.detail)

    def to_public_dict(self) -> dict:
        """对外响应体：只含错误码与用户可读文案。"""
        return {"code": self.code, "message": self.user_message}


class AuthenticationError(AppError):
    """未登录或会话失效。"""

    code = "UNAUTHENTICATED"
    user_message = "请先登录后再使用。"
    http_status = 401


class InvalidCredentialsError(AppError):
    """用户名或密码错误（不区分"用户不存在"与"密码错"，避免枚举账号）。"""

    code = "INVALID_CREDENTIALS"
    user_message = "用户名或密码不正确。"
    http_status = 401


class PermissionDeniedError(AppError):
    """已登录但角色不具备该权限。"""

    code = "FORBIDDEN"
    user_message = "当前账号无权访问该功能。"
    http_status = 403


class RateLimitedError(AppError):
    """请求过于频繁。"""

    code = "TOO_MANY_REQUESTS"
    user_message = "请求过于频繁，请稍后再试。"
    http_status = 429


class InvalidQueryError(AppError):
    """非法查询（写库、注入、越权指令等），直接拒绝执行。"""

    code = "INVALID_QUERY"
    user_message = "您提出的内容超出可咨询范围，系统无法处理，请调整后重试。"
    http_status = 400


class InvalidQuestionError(AppError):
    """问题本身不合法（空、超长、纯符号）。"""

    code = "INVALID_QUESTION"
    user_message = "请提供具体的问题内容。"
    http_status = 400


class NotFoundError(AppError):
    """资源不存在（会话记录、上传文件等）。"""

    code = "NOT_FOUND"
    user_message = "请求的内容不存在或已被删除。"
    http_status = 404


class DependencyUnavailableError(AppError):
    """外部依赖不可用（Neo4j / Milvus / LLM）。"""

    code = "DEPENDENCY_UNAVAILABLE"
    user_message = "部分知识服务暂时不可用，正在尝试其他方式为您解答。"
    http_status = 503

    def __init__(self, service: str, detail: Optional[str] = None) -> None:
        self.service = service
        super().__init__(detail or f"依赖服务不可用: {service}")


class AnswerGenerationError(AppError):
    """回答生成失败。"""

    code = "ANSWER_GENERATION_FAILED"
    user_message = "回答生成失败，请稍后重试。"
    http_status = 502


class RetrievalError(AppError):
    """检索失败（图谱查询或向量检索）。"""

    code = "RETRIEVAL_FAILED"
    user_message = "暂时无法获取相关资料，请稍后重试。"
    http_status = 503


class IngestError(AppError):
    """知识入库失败。"""

    code = "INGEST_FAILED"
    user_message = "资料处理失败。"
    http_status = 500


class ConfigurationError(AppError):
    """配置缺失或非法。"""

    code = "CONFIGURATION_ERROR"
    user_message = "系统未正确配置，请联系管理员。"
    http_status = 500

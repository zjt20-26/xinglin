"""接口层数据模型（对外契约）。"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class SessionIdsRequest(BaseModel):
    """批量删除历史会话。"""

    ids: list[str] = Field(min_length=1, max_length=100, description="要删除的会话号")


class HistoryTurn(BaseModel):
    """一轮上文（只在当前会话内有效，用于消解"它/那还有呢"这类追问）。"""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=300)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, description="自然语言健康问题")
    trace_id: str = Field(default="", description="调用方透传的追踪号（可选）")
    #: 前端生成的会话号；带上它，服务端才能把多轮问答归到同一段会话
    session_id: str = Field(default="", max_length=64, description="会话号（可选）")
    #: 当前会话最近几轮问答（短期记忆）。最多 6 条，只用于理解指代，不作为证据。
    history: list[HistoryTurn] = Field(
        default_factory=list,
        max_length=6,
        description="当前会话最近几轮（最多 6 条，可选）",
    )

    model_config = {
        "json_schema_extra": {"example": {"question": "感冒有哪些症状？"}}
    }


class CitationOut(BaseModel):
    kind: Literal["graph", "literature"]
    label: str
    detail: str = ""


class AskResponse(BaseModel):
    answer: str = Field(description="完整回答文本（含提示与合规声明）")
    body: str = Field(default="", description="回答正文（不含提示与合规声明，便于前端排版）")
    status: Literal["ok", "partial", "insufficient", "degraded", "rejected", "failed"]
    intents: list[str] = Field(default_factory=list)
    citations: list[CitationOut] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    degraded: bool = False
    cached: bool = False
    #: 有上文追问时，服务端实际使用的问题（与请求里的 question 不同则可展示「理解为」）
    resolved_question: str = Field(default="", description="消解指代后实际使用的问题")
    trace_id: str = ""
    elapsed: float = 0.0
    #: 召回轨迹：本次走了哪几路检索、各自命中数/耗时/是否失败（可解释性，非必需字段）
    recall: Optional[dict[str, Any]] = Field(
        default=None, description="召回轨迹（多路检索的可解释信息）"
    )


class FeedbackRequest(BaseModel):
    """回答反馈（点赞 / 踩）。"""

    question: str = Field(default="", max_length=500, description="被评价的问题")
    vote: Literal["up", "down"] = Field(description="up=有用，down=没用")
    session_id: str = Field(default="", max_length=64)
    trace_id: str = Field(default="", max_length=64)


class FeedbackReportRequest(BaseModel):
    """「回答有误」上报：与资料缺口分开记，只用于改进回答质量。"""

    question: str = Field(default="", max_length=500, description="被质疑的问题")
    detail: str = Field(default="", max_length=200, description="哪里不对（可留空）")
    session_id: str = Field(default="", max_length=64)


class GapCreateRequest(BaseModel):
    """资料缺口：把没答上来的问题提交给知识维护员补资料。"""

    question: str = Field(min_length=1, max_length=500, description="没答上来 / 依据不足的问题")
    note: str = Field(default="", max_length=200, description="补充说明（缺什么资料）")


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    """对外用户信息（不含密码材料）。"""

    username: str
    display_name: str
    role: Literal["consultant", "admin", "maintainer"]
    role_label: str = ""
    home: str = "/"
    last_login_at: str = ""
    phone: str = ""
    email: str = ""
    department: str = ""
    avatar: str = ""
    initials: str = ""


class ProfileUpdateRequest(BaseModel):
    """个人资料修改（咨询人员自助；角色/状态不在此处）。"""

    display_name: Optional[str] = Field(default=None, max_length=32)
    phone: Optional[str] = Field(default=None, max_length=20)
    email: Optional[str] = Field(default=None, max_length=64)
    department: Optional[str] = Field(default=None, max_length=32)
    avatar: Optional[str] = Field(default=None, max_length=300_000)


class LoginResponse(BaseModel):
    user: UserOut


class ChangePasswordRequest(BaseModel):
    old_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    display_name: str = Field(default="", max_length=32)
    role: Literal["consultant", "admin", "maintainer"] = "consultant"
    password: str = Field(min_length=8, max_length=128)


class UpdateUserRequest(BaseModel):
    display_name: Optional[str] = Field(default=None, max_length=32)
    role: Optional[Literal["consultant", "admin", "maintainer"]] = None
    disabled: Optional[bool] = None
    password: Optional[str] = Field(default=None, min_length=8, max_length=128)


class IncidentOut(BaseModel):
    time: str
    trace_id: str = ""
    path: str = ""
    status: int = 500
    code: str = ""
    message: str = ""


class RetrievalProbeRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    top_k: int = Field(default=5, ge=1, le=20)


class ProbeHit(BaseModel):
    title: str = ""
    page: int = 0
    score: float = 0.0
    snippet: str = ""


class RetrievalProbeResponse(BaseModel):
    vector: list[ProbeHit] = Field(default_factory=list)
    keyword: list[ProbeHit] = Field(default_factory=list)
    fused: list[ProbeHit] = Field(default_factory=list)


class HealthResponse(BaseModel):
    service: str
    components: dict[str, Any] = Field(default_factory=dict)
    version: str = "1.0"


class IngestRequest(BaseModel):
    reset: bool = False
    limit: Optional[int] = Field(default=None, ge=1, le=200)


class IngestResponse(BaseModel):
    pdf_dir: str
    files: int
    chunks: int
    written: int
    elapsed_seconds: float
    errors: list[str] = Field(default_factory=list)
    total_in_index: int = 0


class ErrorResponse(BaseModel):
    code: str
    message: str
    trace_id: str = ""


class IntentCapabilityOut(BaseModel):
    """单类固定问答的能力说明（第 9 章 18 类）。"""

    code: str = Field(description="需求文档编号 1~18")
    key: str
    name: str
    subject: str = Field(description="查询主体类型（中文）")
    target: str = Field(default="", description="关系目标类型（中文，属性型为空）")
    category: str = Field(default="", description="左栏分组")
    description: str = ""
    is_extension: bool = Field(default=False, description="是否需求外扩展能力")
    examples: list[str] = Field(default_factory=list, description="可直接使用的示例问法")


class CapabilitiesResponse(BaseModel):
    """问答能力目录（咨询人员侧）。"""

    intents: list[IntentCapabilityOut]
    categories: list[str] = Field(default_factory=list)
    entity_labels: dict[str, str] = Field(default_factory=dict)
    examples: list[str] = Field(default_factory=list, description="首页推荐问法")
    knowledge: dict[str, Any] = Field(default_factory=dict, description="知识规模（只读统计）")
    disclaimer: str = ""


class ServiceInfo(BaseModel):
    """服务基本信息（替代原根路径 JSON）。"""

    name: str
    version: str
    ui: str = "/"
    docs: str = "/docs"
    health: str = "/health"
    capabilities: str = "/api/v1/capabilities"

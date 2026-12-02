"""接口层数据模型（对外契约）。"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, description="自然语言健康问题")
    trace_id: str = Field(default="", description="调用方透传的追踪号（可选）")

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
    trace_id: str = ""
    elapsed: float = 0.0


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

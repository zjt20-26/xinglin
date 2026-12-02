"""领域值对象：实体类型、合规边界、问题本身。"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class EntityType(str, Enum):
    """系统中可识别的大健康对象（对应图谱标签）。"""

    DISEASE = "Disease"        # 亚健康症状（业务口径）/ 疾病
    SYMPTOM = "Symptom"        # 症状
    DRUG = "Drug"              # 保健品
    FOOD = "Food"              # 食品
    CHECK = "Check"            # 检查项目
    DEPARTMENT = "Department"  # 科室
    PRODUCER = "Producer"      # 保健品厂商


#: 中文名称，用于回答文案与图谱 date
ENTITY_LABELS: dict[EntityType, str] = {
    EntityType.DISEASE: "亚健康状态",
    EntityType.SYMPTOM: "症状",
    EntityType.DRUG: "保健品",
    EntityType.FOOD: "食品",
    EntityType.CHECK: "检查项目",
    EntityType.DEPARTMENT: "科室",
    EntityType.PRODUCER: "生产厂商",
}


class QuestionCategory(str, Enum):
    """问题分类结果，决定后续处理链路。"""

    FIXED = "fixed"            # 命中 18 类固定问答
    OPEN = "open"              # 开放式咨询
    CHITCHAT = "chitchat"      # 简单寒暄/可直接回答（FR-024 不查资料）
    INVALID = "invalid"        # 非法查询，拒绝执行（FR-030/G-09）


class AnswerStatus(str, Enum):
    """回答状态（接口返回，14.13.2）。"""

    OK = "ok"                              # 正常回答且有依据
    PARTIAL = "partial"                    # 部分依据不足，已提示
    INSUFFICIENT = "insufficient"          # 依据不足，明确告知
    DEGRADED = "degraded"                  # 依赖降级下的回答（如仅图谱/仅文献）
    REJECTED = "rejected"                  # 非法查询被拦截
    FAILED = "failed"                      # 生成失败，返回兜底提示


class HealthQuestion(BaseModel):
    """用户提交的原始问题（不可变值对象）。"""

    text: str = Field(min_length=1, max_length=500)
    trace_id: str = ""

    @property
    def normalized(self) -> str:
        return " ".join(self.text.split())


class RecognizedEntity(BaseModel):
    """问题中识别出的实体。"""

    name: str
    type: EntityType
    confidence: float = 1.0
    matched_text: str = ""

    def label(self) -> str:
        return ENTITY_LABELS.get(self.type, self.type.value)


class QuestionAnalysis(BaseModel):
    """问题理解结果（FR-002 / FR-003 的输出）。"""

    question: str
    category: QuestionCategory = QuestionCategory.OPEN
    intent_code: Optional[str] = None       # 命中固定类型时填 18 类编号
    intent_key: Optional[str] = None        # 对应 Intent.key
    subject: Optional[RecognizedEntity] = None   # 查询主体
    target_type: Optional[EntityType] = None     # 期望得到的对象类型
    needs_literature: bool = False
    needs_graph: bool = False
    reason: str = ""

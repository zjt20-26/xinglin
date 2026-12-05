"""领域实体与结果对象（不含任何框架依赖）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from contexts.medical_qa.domain.recall import RecallTrace
from contexts.medical_qa.domain.value_objects import AnswerStatus, EntityType


@dataclass(frozen=True)
class RelatedItem:
    """图谱关系命中的一条结果。"""

    name: str
    type: EntityType
    relation: str = ""
    relation_label: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def as_text(self) -> str:
        return f"{self.name}"


@dataclass
class EntityProfile:
    """主体实体的属性集合（如亚健康状态的 desc/cause/prevent…）。"""

    name: str
    type: EntityType
    properties: dict[str, str] = field(default_factory=dict)

    def get(self, key: str) -> str:
        value = self.properties.get(key) or ""
        return str(value).strip()


@dataclass(frozen=True)
class LiteratureChunk:
    """医学文献切片（向量检索结果）。"""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    page: int
    content: str
    score: float = 0.0

    def locator(self) -> str:
        """可追溯的定位信息（14.8）。"""
        return f"{self.title} 第{self.page}页"


@dataclass(frozen=True)
class Citation:
    """回答依据（用于向咨询人员展示来源）。"""

    kind: str           # graph / literature
    label: str
    detail: str = ""

    def as_dict(self) -> dict:
        return {"kind": self.kind, "label": self.label, "detail": self.detail}


@dataclass(frozen=True)
class SymptomOverlap:
    """一条「疾病—命中症状」的共现结果（症状群推理的原始输入）。"""

    disease: str
    matched: list[str] = field(default_factory=list)
    total: int = 0


@dataclass
class Evidence:
    """回答所依据的全部材料。"""

    subject: Optional[str] = None
    items: list[RelatedItem] = field(default_factory=list)
    properties: dict[str, str] = field(default_factory=dict)
    literature: list[LiteratureChunk] = field(default_factory=list)
    #: 文献是否只作"补充"（图谱已给出权威事实时为 True）。
    #: 生成侧据此调整措辞：以图谱为主，文献用于解释背景，不得反客为主。
    literature_as_support: bool = False
    #: 本次证据的召回轨迹（走了哪几路、各自命中与耗时）。只用于可观测，不参与判定。
    recall: Optional[RecallTrace] = None

    def is_empty(self) -> bool:
        return not self.items and not any(self.properties.values()) and not self.literature

    def graph_names(self) -> list[str]:
        return [i.name for i in self.items]


@dataclass
class AnswerDraft:
    """编排过程中间态。"""

    text: str = ""
    status: AnswerStatus = AnswerStatus.OK
    grounded: bool = True
    caveats: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    """最终返回给调用方的回答对象。"""

    text: str
    status: AnswerStatus
    intents: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    degraded: bool = False
    cached: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

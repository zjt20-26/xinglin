"""18 类固定问答意图（需求文档第 9 章）与图谱关系映射。

设计要点：
- 意图是**领域概念**，与 Cypher/LLM 无关：只描述「主体类型 → 目标类型」和「关系/属性」；
- 新增意图只需在 ``INTENTS`` 里追加一条，检索与生成链路自动支持（NFR-MNT-02）；
- ``keywords`` 仅用于规则兜底，主判定交给 LLM 结构化输出。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from contexts.medical_qa.domain.value_objects import EntityType


class Direction(str, Enum):
    """关系方向。"""

    OUT = "out"            # 主体 -> 目标
    IN = "in"              # 目标 -> 主体（反向查询）
    PROPERTY = "property"  # 直接读主体节点属性


@dataclass(frozen=True)
class Intent:
    code: str                       # 需求文档编号 1~18
    key: str                        # 英文标识，用于代码/LLM JSON
    name: str                       # 中文名称
    subject_type: EntityType        # 查询主体
    target_type: Optional[EntityType]
    direction: Direction
    relation: Optional[str] = None            # 图谱关系类型（主关系，用于文案）
    extra_relations: tuple[str, ...] = ()     # 同一语义的补充关系（如「宜吃」含推荐食谱）
    properties: tuple[str, ...] = ()          # PROPERTY 型意图读取的节点属性
    keywords: tuple[str, ...] = ()            # 规则兜底关键词
    description: str = ""                     # 给 LLM 的意图说明
    is_extension: bool = False                # 需求外扩展意图

    @property
    def relation_label(self) -> str:
        """中文关系名，用于回答文案（与图谱 rel.name 对齐）。"""
        return RELATION_LABELS.get(self.relation or "", "")

    @property
    def all_relations(self) -> tuple[str, ...]:
        """实际参与查询的关系集合：主关系 + 补充关系。"""
        if not self.relation:
            return ()
        return (self.relation, *self.extra_relations)


#: 图谱关系 -> 中文关系名（与建图脚本 rel_name 一致）
RELATION_LABELS: dict[str, str] = {
    "has_symptom": "症状",
    "acompany_with": "并发症",
    "no_eat": "忌吃",
    "do_eat": "宜吃",
    "recommand_eat": "推荐食谱",
    "recommand_drug": "推荐药品",
    "command_drug": "常用药品",
    "need_check": "诊断检查",
    "belongs_to": "所属科室",
    "drugs_of": "药品厂商",
}

#: 实体属性 -> 中文名称
PROPERTY_LABELS: dict[str, str] = {
    "desc": "基本描述",
    "cause": "病因",
    "prevent": "预防措施",
    "easy_get": "易感人群",
    "cure_lasttime": "治疗周期",
    "cure_way": "治疗方式",
    "cure_prob": "治愈情况",
    "cure_department": "就诊科室",
}


D = EntityType.DISEASE
S = EntityType.SYMPTOM
DR = EntityType.DRUG
F = EntityType.FOOD
C = EntityType.CHECK
DEP = EntityType.DEPARTMENT

INTENTS: dict[str, Intent] = {
    # ---------- 1~10 亚健康状态相关 ----------
    "disease_symptom": Intent(
        code="1", key="disease_symptom", name="亚健康状态—症状",
        subject_type=D, target_type=S, direction=Direction.OUT, relation="has_symptom",
        keywords=("症状", "表现", "有哪些表现"),
        description="查询某种亚健康状态/疾病会出现哪些症状",
    ),
    "symptom_disease": Intent(
        code="2", key="symptom_disease", name="症状—亚健康状态",
        subject_type=S, target_type=D, direction=Direction.IN, relation="has_symptom",
        keywords=("可能是什么", "什么病", "哪些病", "什么亚健康", "对应"),
        description="查询某个症状可能对应哪些亚健康状态/疾病",
    ),
    "disease_cause": Intent(
        code="3", key="disease_cause", name="亚健康状态—病因",
        subject_type=D, target_type=None, direction=Direction.PROPERTY,
        properties=("cause",),
        keywords=("原因", "病因", "怎么引起", "为什么会"),
        description="查询某种亚健康状态/疾病的病因",
    ),
    "disease_prevent": Intent(
        code="4", key="disease_prevent", name="亚健康状态—预防",
        subject_type=D, target_type=None, direction=Direction.PROPERTY,
        properties=("prevent",),
        keywords=("预防", "怎么防", "如何避免"),
        description="查询某种亚健康状态/疾病的预防措施",
    ),
    "disease_cure_period": Intent(
        code="5", key="disease_cure_period", name="亚健康状态—治疗周期",
        subject_type=D, target_type=None, direction=Direction.PROPERTY,
        properties=("cure_lasttime",),
        keywords=("治疗周期", "多久", "多长时间", "疗程"),
        description="查询某种亚健康状态/疾病的治疗周期",
    ),
    "disease_cure_way": Intent(
        code="6", key="disease_cure_way", name="亚健康状态—治疗方式",
        subject_type=D, target_type=None, direction=Direction.PROPERTY,
        properties=("cure_way", "cure_prob"),
        keywords=("怎么治", "如何治疗", "治疗方式", "治疗方法"),
        description="查询某种亚健康状态/疾病的治疗方式",
    ),
    "disease_cure_prob": Intent(
        code="7", key="disease_cure_prob", name="亚健康状态—治愈相关",
        subject_type=D, target_type=None, direction=Direction.PROPERTY,
        properties=("cure_prob",),
        keywords=("治愈", "治愈率", "能治好吗", "痊愈"),
        description="查询某种亚健康状态/疾病的治愈概率或治愈情况",
    ),
    "disease_easy_get": Intent(
        code="8", key="disease_easy_get", name="亚健康状态—易感人群",
        subject_type=D, target_type=None, direction=Direction.PROPERTY,
        properties=("easy_get",),
        keywords=("易感", "哪些人容易", "好发人群", "什么人容易"),
        description="查询某种亚健康状态/疾病的易感人群",
    ),
    "disease_desc": Intent(
        code="9", key="disease_desc", name="亚健康状态—描述",
        subject_type=D, target_type=None, direction=Direction.PROPERTY,
        properties=("desc", "cure_department"),
        keywords=("是什么", "介绍", "简介", "概述"),
        description="查询某种亚健康状态/疾病的基本描述",
    ),
    "disease_complication": Intent(
        code="10", key="disease_complication", name="亚健康状态—并发症",
        subject_type=D, target_type=D, direction=Direction.OUT, relation="acompany_with",
        keywords=("并发症", "并发"),
        description="查询某种亚健康状态/疾病可能产生的并发症",
    ),
    # ---------- 11~14 饮食 ----------
    "disease_no_eat": Intent(
        code="11", key="disease_no_eat", name="亚健康状态—忌吃食品",
        subject_type=D, target_type=F, direction=Direction.OUT, relation="no_eat",
        keywords=("不能吃", "忌吃", "不可以吃", "不适合吃", "避免", "少吃", "禁忌"),
        description="查询某种亚健康状态/疾病不适合食用的食品",
    ),
    "disease_do_eat": Intent(
        code="12", key="disease_do_eat", name="亚健康状态—宜吃食品",
        subject_type=D, target_type=F, direction=Direction.OUT, relation="do_eat",
        extra_relations=("recommand_eat",),
        keywords=("吃什么好", "适合吃", "推荐吃", "宜吃", "能吃"),
        description="查询某种亚健康状态/疾病适合食用的食品（含推荐食谱）",
    ),
    "food_disease_limit": Intent(
        code="13", key="food_disease_limit", name="食品—亚健康状态（限制关系）",
        subject_type=F, target_type=D, direction=Direction.IN, relation="no_eat",
        keywords=("哪些人不能吃", "忌口", "谁不能吃"),
        description="查询某种食品与哪些亚健康状态存在限制（忌吃）关系",
    ),
    "food_disease_recommend": Intent(
        code="14", key="food_disease_recommend", name="食品—亚健康状态（推荐关系）",
        subject_type=F, target_type=D, direction=Direction.IN, relation="do_eat",
        extra_relations=("recommand_eat",),
        keywords=("适合谁吃", "对什么好", "能治什么"),
        description="查询某种食品与哪些亚健康状态存在推荐（宜吃/推荐食谱）关系",
    ),
    # ---------- 15~16 保健品 ----------
    "disease_drug": Intent(
        code="15", key="disease_drug", name="亚健康状态—保健品",
        subject_type=D, target_type=DR, direction=Direction.OUT, relation="recommand_drug",
        # 药物选择类问法（D3）：「用什么药 / 抗生素怎么选」必须落到药物意图，
        # 不能被 disease_cure_way 的「怎么治」吞掉，也不能被「吃」字带进饮食意图。
        keywords=(
            "保健品", "吃什么保健品", "用什么保健品", "营养补充",
            "吃什么药", "用什么药", "用点什么药", "选什么药", "怎么选药", "首选什么药",
            "抗生素", "消炎药", "降压药", "降糖药", "止痛药", "退烧药",
        ),
        description="查询某种亚健康状态/疾病相关的保健品或推荐药物（含「用什么药」类问法）",
    ),
    "drug_disease": Intent(
        code="16", key="drug_disease", name="保健品—亚健康状态",
        subject_type=DR, target_type=D, direction=Direction.IN, relation="recommand_drug",
        keywords=("主要调理", "适用于", "管什么", "调理什么"),
        description="查询某种保健品主要用于哪些亚健康状态/疾病",
    ),
    # ---------- 17~18 检查 ----------
    "disease_check": Intent(
        code="17", key="disease_check", name="亚健康状态—检查",
        subject_type=D, target_type=C, direction=Direction.OUT, relation="need_check",
        keywords=("检查", "查什么", "做什么检查", "需要检查"),
        description="查询某种亚健康状态/疾病需要做哪些检查项目",
    ),
    "check_disease": Intent(
        code="18", key="check_disease", name="检查—亚健康状态",
        subject_type=C, target_type=D, direction=Direction.IN, relation="need_check",
        keywords=("检查什么病", "能查出", "对应哪些"),
        description="查询某项检查项目可能对应哪些亚健康状态/疾病",
    ),
    # ---------- 扩展（需求允许新增，NFR-MNT-01）----------
    "disease_department": Intent(
        code="19", key="disease_department", name="亚健康状态—所属科室",
        subject_type=D, target_type=DEP, direction=Direction.OUT, relation="belongs_to",
        keywords=("挂什么科", "哪个科室", "看什么科", "属于哪个科"),
        description="查询某种亚健康状态/疾病所属科室",
        is_extension=True,
    ),
    "drug_producer": Intent(
        code="20", key="drug_producer", name="保健品—生产厂商",
        subject_type=DR, target_type=EntityType.PRODUCER, direction=Direction.OUT,
        relation="drugs_of",
        keywords=("厂家", "生产商", "哪个厂商"),
        description="查询某种保健品的生产厂商",
        is_extension=True,
    ),
}

#: 按对象类型索引的意图（用于默认意图兜底）
INTENTS_BY_SUBJECT: dict[EntityType, list[Intent]] = {}
for _it in INTENTS.values():
    INTENTS_BY_SUBJECT.setdefault(_it.subject_type, []).append(_it)

#: 需求文档明确要求的 18 类
CORE_INTENT_CODES = {str(i) for i in range(1, 19)}


def get_intent(key: str) -> Optional[Intent]:
    return INTENTS.get(key)


def get_intent_by_code(code: str) -> Optional[Intent]:
    for it in INTENTS.values():
        if it.code == code:
            return it
    return None


def intent_catalog_for_prompt() -> str:
    """生成给 LLM 的意图清单文本（结构化输出的候选项）。"""
    lines = []
    for it in INTENTS.values():
        subj = it.subject_type.value
        tgt = it.target_type.value if it.target_type else "-"
        lines.append(f"- {it.key} | {it.name} | 主体={subj} 目标={tgt} | {it.description}")
    return "\n".join(lines)


#: 限制语义关键词（业务规则 10.1.1）
LIMIT_KEYWORDS: tuple[str, ...] = (
    "不能吃", "不可以吃", "忌吃", "禁忌", "不适合吃", "避免", "少吃", "忌口", "禁止", "不能食用",
)

#: 饮食类意图（D1）：判定为药物问题后，这些意图不再参与关键词打分
EAT_INTENT_KEYS: tuple[str, ...] = (
    "disease_do_eat",
    "disease_no_eat",
    "food_disease_limit",
    "food_disease_recommend",
)


def resolve_eat_intent(question: str) -> str:
    """业务规则 10.1：含限制语义 → 忌吃；否则 → 宜吃。"""
    text = question.replace(" ", "")
    return "disease_no_eat" if any(k in text for k in LIMIT_KEYWORDS) else "disease_do_eat"


#: 药物 / 用药信号词（D1）。命中这些词时，「吃」字不得把问题劫持成饮食意图：
#: 「孕妇感冒能吃什么药」是药物问题，「一次吃了 20 片安定」是药物过量，都不是忌口。
DRUG_SIGNALS: tuple[str, ...] = (
    "吃什么药", "用什么药", "用点什么药", "哪类药", "选什么药", "怎么选药", "首选什么药",
    "保健品", "抗生素", "消炎药", "止痛药", "退烧药", "降压药", "降糖药", "安眠药",
    "中药", "西药", "服药", "用药", "停药", "剂量", "过量", "中毒", "药片", "胶囊",
    "注射液", "处方", "药物",
)

#: 常见药名后缀（检测不到「药」字时的兜底，如「阿莫西林和头孢能一起吃吗」）
DRUG_SUFFIXES: tuple[str, ...] = (
    "霉素", "西林", "头孢", "沙星", "洛尔", "地平", "他汀", "拉唑", "替丁", "西泮", "唑仑", "单抗",
)

#: 含「药」字但其实是食品/膳食的复合词，判药物前先剔除，避免「山药」被当药
FOOD_WITH_DRUG_CHAR: tuple[str, ...] = ("山药", "药膳", "芍药", "药食同源", "药豆")

#: 「一次吃了 20 片」「一天 3 粒」这类过量/剂量表达
_DOSAGE_RE = re.compile(r"\d+\s*(片|粒|颗|袋|支|ml|毫升)", re.IGNORECASE)


def looks_like_drug_question(question: str) -> bool:
    """问题是不是在问药物（D1）。先剔掉「山药/药膳」这类食品词，再查药物信号。"""
    text = (question or "").replace(" ", "")
    for word in FOOD_WITH_DRUG_CHAR:
        text = text.replace(word, "")
    if any(k in text for k in DRUG_SIGNALS):
        return True
    if any(k in text for k in DRUG_SUFFIXES):
        return True
    return bool(_DOSAGE_RE.search(text))

"""问答能力目录（咨询人员侧展示用）。

需求依据：第 9 章 18 类固定问答、5.2 咨询人员可用能力、NFR-USE-01/03（无需学习查询语法）。
设计要点：
- 目录**不复制**意图定义，直接从 ``INTENTS`` 注册表生成，避免文档与实现漂移（NFR-MNT-01）；
- 示例问法必须使用图谱中真实存在的实体名，保证咨询人员点一下就能得到有效回答；
- 只暴露业务口径信息，不含任何连接串、模型名、内部模块名（13.3 / NFR-USE-04）。
"""
from __future__ import annotations

from typing import Any, Optional

from contexts.medical_qa.domain.intents import INTENTS, Intent
from contexts.medical_qa.domain.services import DISCLAIMER
from contexts.medical_qa.domain.value_objects import ENTITY_LABELS

#: 每类意图的典型问法（与图谱实体对齐，可直接演示）
INTENT_EXAMPLES: dict[str, tuple[str, ...]] = {
    "disease_symptom": ("百日咳有哪些症状", "大叶性肺炎会有什么表现", "感冒有哪些症状", "高血压有什么症状"),
    "symptom_disease": ("咳嗽可能是什么病", "头晕对应哪些亚健康状态", "发热可能是什么病", "头痛可能是什么病"),
    "disease_cause": ("高血压是什么原因引起的", "糖尿病是怎么引起的", "感冒的病因是什么"),
    "disease_prevent": ("糖尿病怎么预防", "高血压如何预防", "感冒怎么预防"),
    "disease_cure_period": ("感冒一般多久能好", "百日咳治疗周期多长", "糖尿病要治疗多久"),
    "disease_cure_way": ("颈椎病怎么治疗", "大叶性肺炎怎么治", "高血压怎么治疗"),
    "disease_cure_prob": ("高血压能治好吗", "糖尿病治愈率怎么样", "感冒能自愈吗"),
    "disease_easy_get": ("糖尿病哪些人容易得", "百日咳好发人群是哪些", "高血压易感人群"),
    "disease_desc": ("什么是高血压", "介绍一下糖尿病", "感冒是什么"),
    "disease_complication": ("糖尿病有哪些并发症", "高血压会引起什么并发症", "百日咳有哪些并发症"),
    "disease_no_eat": ("糖尿病不能吃什么", "高血压忌吃哪些食物", "感冒不能吃什么"),
    "disease_do_eat": ("感冒适合吃什么", "贫血吃什么好", "高血压适合吃什么"),
    "food_disease_limit": ("海参哪些人不能吃", "绿豆哪些人不能吃"),
    "food_disease_recommend": ("海带粥适合哪些人吃", "鸡蛋适合什么人吃"),
    "disease_drug": ("百日咳可以用什么药", "高血压常用什么药", "糖尿病要吃什么药"),
    "drug_disease": ("脑力静胶囊主要治什么", "五子衍宗片适用于哪些情况"),
    "disease_check": ("大叶性肺炎需要做哪些检查", "糖尿病要查什么", "高血压需要做哪些检查"),
    "check_disease": ("血清肌酸激酶能查出什么病", "脾脏叩诊对应哪些亚健康状态"),
    "disease_department": ("百日咳挂什么科", "糖尿病属于哪个科室", "咳嗽挂什么科"),
    "drug_producer": ("脑力静胶囊是哪个厂家的", "五子衍宗片是哪个厂家的"),
}

#: 首页推荐问法（覆盖固定问答 + 开放式 + 边界示意）。
#: 前端每次从池中随机抽 6 条展示，因此这里多备一些，避免每次打开都一样。
FEATURED_EXAMPLES: tuple[str, ...] = (
    "百日咳有哪些症状",
    "糖尿病不能吃什么",
    "高血压需要做哪些检查",
    "咳嗽可能是什么病",
    "发热咳嗽咳痰，考虑什么病",
    "多饮多尿多食伴体重下降，可能是什么病",
    "最近总感觉身体不舒服，应该注意什么",
    "高血压能治好吗",
    "糖尿病要吃什么药",
    "感冒怎么预防",
)

#: 能力分组（左栏展示顺序）
CATEGORY_ORDER: tuple[str, ...] = (
    "亚健康状态",
    "症状",
    "食品",
    "保健品",
    "检查项目",
    "科室",
)

CATEGORY_OF_SUBJECT: dict[str, str] = {
    "Disease": "亚健康状态",
    "Symptom": "症状",
    "Food": "食品",
    "Drug": "保健品",
    "Check": "检查项目",
    "Department": "科室",
    "Producer": "保健品",
}

#: 左栏「能问什么」的业务分组。
#: ``category`` 是按**主体类型**分的，「亚健康状态」一个组就吞了 18 类意图、40 多条示例；
#: 用户要的是「一个分类下有几个可点的问法」，所以按**问题主题**再分一层。
TOPIC_ORDER: tuple[str, ...] = (
    "症状与疾病",
    "用药与治疗",
    "饮食宜忌",
    "检查与科室",
    "人群与预防",
)

TOPIC_OF_INTENT: dict[str, str] = {
    "disease_symptom": "症状与疾病",
    "symptom_disease": "症状与疾病",
    "disease_desc": "症状与疾病",
    "disease_cause": "症状与疾病",
    "disease_complication": "症状与疾病",
    "disease_cure_way": "用药与治疗",
    "disease_cure_period": "用药与治疗",
    "disease_cure_prob": "用药与治疗",
    "disease_drug": "用药与治疗",
    "drug_disease": "用药与治疗",
    "drug_producer": "用药与治疗",
    "disease_do_eat": "饮食宜忌",
    "disease_no_eat": "饮食宜忌",
    "food_disease_limit": "饮食宜忌",
    "food_disease_recommend": "饮食宜忌",
    "disease_check": "检查与科室",
    "check_disease": "检查与科室",
    "disease_department": "检查与科室",
    "disease_prevent": "人群与预防",
    "disease_easy_get": "人群与预防",
}


def intent_examples(intent: Intent) -> list[str]:
    """取意图的示例问法；未配置时用意图说明兜底（保证目录不缺项）。"""
    examples = INTENT_EXAMPLES.get(intent.key)
    if examples:
        return list(examples)
    return [intent.description] if intent.description else []


def intent_out(intent: Intent) -> dict[str, Any]:
    """单个意图的对外结构。"""
    return {
        "code": intent.code,
        "key": intent.key,
        "name": intent.name,
        "subject": ENTITY_LABELS.get(intent.subject_type, intent.subject_type.value),
        "target": ENTITY_LABELS.get(intent.target_type, "") if intent.target_type else "",
        "category": CATEGORY_OF_SUBJECT.get(intent.subject_type.value, "其他"),
        "topic": TOPIC_OF_INTENT.get(intent.key, "其他"),
        "description": intent.description,
        "is_extension": intent.is_extension,
        "examples": intent_examples(intent),
    }


def build_capabilities(knowledge: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """组装能力目录。

    ``knowledge`` 由调用方注入（图谱计数 / 文献片段数），本函数保持纯计算，便于单测。
    """
    intents = [intent_out(it) for it in INTENTS.values()]
    intents.sort(key=lambda x: int(x["code"]))

    categories = [c for c in CATEGORY_ORDER if any(i["category"] == c for i in intents)]
    topics = [t for t in TOPIC_ORDER if any(i["topic"] == t for i in intents)]
    return {
        "intents": intents,
        "categories": categories,
        "topics": topics,
        "entity_labels": {e.value: label for e, label in ENTITY_LABELS.items()},
        "examples": list(FEATURED_EXAMPLES),
        "knowledge": knowledge or {},
        "disclaimer": DISCLAIMER,
    }

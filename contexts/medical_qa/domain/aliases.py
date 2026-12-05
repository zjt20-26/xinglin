"""术语归一（D5）：把口语简称映射到图谱里的标准名。

背景：用户说「2 型糖尿病」「慢阻肺」「心梗」，图谱里只有「糖尿病」「慢性阻塞性肺疾病」
「心肌梗死」。图谱查询是 CONTAINS 匹配，简称若不是标准名的子串就查不到，问题会掉进开放式检索
并得到「未涵盖」。

两条策略并用，避免硬写一张无法维护的大表：

1. **别名表**（``ENTITY_ALIASES``）：只收录**已核对存在**的高频映射，错别名不会报错但也无用；
2. **形态变体**（``entity_variants``）：数字型（2 型 ↔ 二型）、剂型（二甲双胍 ↔ 盐酸二甲双胍片）、
   「…病」后缀等，按规则生成候选，逐个尝试。

新增别名前请先用 ``Neo4jGraphRepository.find_entities_by_keyword`` 确认目标名真实存在。
"""
from __future__ import annotations

import re

#: 简称/口语 → 图谱标准名（标签：已核对图谱中存在）
ENTITY_ALIASES: dict[str, str] = {
    # ---- 糖尿病相关（图谱只有「糖尿病」一个节点）----
    "2型糖尿病": "糖尿病",
    "二型糖尿病": "糖尿病",
    "Ⅱ型糖尿病": "糖尿病",
    "ii型糖尿病": "糖尿病",
    "1型糖尿病": "糖尿病",
    "一型糖尿病": "糖尿病",
    # ---- 心血管 ----
    "心梗": "心肌梗死",
    "急性心梗": "心肌梗死",
    "高血压病": "高血压",
    "原发性高血压": "高血压",
    "冠心病": "冠心病",
    "脑梗": "脑梗死",
    "脑梗塞": "脑梗死",
    # ---- 呼吸 ----
    "慢阻肺": "慢性阻塞性肺疾病",
    "copd": "慢性阻塞性肺疾病",
    "肺气肿病": "肺气肿",
    # ---- 内分泌 ----
    "甲状腺功能亢进": "甲亢",
    "甲状腺功能亢进症": "甲亢",
    "甲减": "甲状腺功能减退",
    # ---- 常见药物（图谱用完整通用名 + 剂型）----
    "二甲双胍": "盐酸二甲双胍片",
    "阿司匹林": "阿司匹林肠溶片",
}

#: 剂型后缀：带剂型的名字要去掉后才能匹配到口语说法
FORM_SUFFIXES: tuple[str, ...] = (
    "缓释片", "肠溶片", "分散片", "咀嚼片", "胶囊", "颗粒", "口服液", "注射液", "软膏", "滴丸", "片",
)

#: 药名常见词根：只有命中这些才补剂型（避免把「感冒」「心梗」变成「感冒片」「心梗片」）
_DRUG_STEMS: tuple[str, ...] = (
    "霉素", "西林", "头孢", "沙星", "洛尔", "地平", "他汀", "拉唑", "替丁", "西泮", "唑仑",
    "单抗", "双胍", "胰岛素", "维生素", "阿司匹林", "布洛芬", "对乙酰氨基酚", "硝苯地平",
)

_CN_DIGITS = {"1": "一", "2": "二", "3": "三", "4": "四", "5": "五"}
_TYPE_RE = re.compile(r"^([1-9])\s*型(.+)$")
_SPACE_RE = re.compile(r"[\s\u3000]+")


def clean_name(name: str) -> str:
    """去掉空白与首尾标点，保留原词。"""
    return _SPACE_RE.sub("", (name or "").strip()).strip("，,。.、；;：:？?！!")


def _strip_form(name: str) -> str:
    for suffix in FORM_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix) + 1:
            return name[: -len(suffix)]
    return ""


def _looks_like_drug(name: str) -> bool:
    """只有含药名词根的才补剂型；「感冒」「心梗」这类不会生成「感冒片」。"""
    return any(stem in name for stem in _DRUG_STEMS)


def entity_variants(name: str, limit: int = 4) -> list[str]:
    """按优先级给出候选名：别名 → 原名 → 去剂型/加剂型 → 数字型写法。

    调用方逐个去图谱里查，命中即停，因此候选数量和顺序都要克制。
    """
    base = clean_name(name)
    if not base:
        return []

    candidates: list[str] = []

    def push(value: str) -> None:
        value = (value or "").strip()
        if value and value not in candidates:
            candidates.append(value)

    alias = ENTITY_ALIASES.get(base) or ENTITY_ALIASES.get(base.lower())
    if alias:
        push(alias)

    push(base)

    # 「2型糖尿病」→「二型糖尿病」（别名没覆盖到的同义写法）
    match = _TYPE_RE.match(base)
    if match:
        cn = _CN_DIGITS.get(match.group(1))
        if cn:
            push(f"{cn}型{match.group(2)}")

    # 药物剂型：带剂型的去掉（盐酸二甲双胍片 → 盐酸二甲双胍），不带剂型的补上（二甲双胍 → 二甲双胍片）
    stripped = _strip_form(base)
    if stripped:
        push(stripped)
        if stripped.startswith("盐酸") and len(stripped) > 2:
            push(stripped[2:])
    elif _looks_like_drug(base) and len(base) <= 10:
        push(base + "片")

    return candidates[:limit]

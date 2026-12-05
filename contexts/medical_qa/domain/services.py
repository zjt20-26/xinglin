"""领域服务：回答组织规则、依据校验、边界提示（纯业务逻辑，可单测）。"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from contexts.medical_qa.domain.entities import Citation, EntityProfile, Evidence, RelatedItem
from contexts.medical_qa.domain.intents import PROPERTY_LABELS, Intent, Direction
from contexts.medical_qa.domain.value_objects import AnswerStatus

#: 固定合规声明（业务边界 15.x）
DISCLAIMER = "本内容为健康信息参考，不构成诊断或处方建议，具体情况请咨询专业医生。"

#: 涉及诊疗决策时的额外提示（业务规则 10.4）
RISK_NOTE = "以上为知识库中的通用信息，不能替代医生面诊与个体化评估。"

#: 依据不足提示（业务规则 10.3 / FR-023）
INSUFFICIENT_NOTE = "当前知识库中没有找到足够依据支撑该问题的完整回答，以下内容仅供参考，请勿作为确定结论。"

#: 急症兜底提示（D6）：放在回答最前面，先给行动建议，再谈知识
EMERGENCY_NOTE = (
    "【紧急提示】你描述的情况可能属于急症（如胸痛、大汗、意识障碍、偏瘫、言语不清、抽搐、"
    "呼吸困难、大出血、过量服药等），请立即拨打 120 或就近急诊就医，不要等待线上回复。"
    "以下内容仅供了解，不能用于自行处理。"
)

#: 过量服药表达（D6）：「一次吃了 20 片」「服了 30 粒」
_OVERDOSE_RE = re.compile(r"(吃|服)\S{0,4}\d+\s*(片|粒|颗|袋|支)")

#: 「答不上来」的措辞（D4）：正文这么写时，状态不能还报「依据充分 / 部分依据」
GAP_ANSWER_MARKERS: tuple[str, ...] = (
    "未涵盖", "未提及", "未涉及", "暂未收录", "没有找到", "暂无相关", "没有相关",
    "无法回答", "暂时无法", "没有具体", "没有明确", "尚不清楚",
)


#: 自我限定 / 免责 / 元话语句式（12.5）。
#: 这类语句本身不是「事实断言」，不应对其做依据校验，否则合规话术会被误判为无依据。
HEDGE_PATTERNS: tuple[str, ...] = (
    # 资料缺口声明
    r"未(涵盖|提及|涉及|收录|找到)|没有(提及|提到|涉及|涵盖|收录)|暂无(相关)?(资料|信息|数据|记录)",
    r"(资料|材料|知识库|文献)(中|里)?(没有|未|暂未)|无法(确定|判断|给出|提供|确认)",
    # 鉴别类回答常见的不确定性表述（"仅凭症状不足以确定…"），同属合规话术
    r"仅凭|单凭|不足以|难以(确定|判断|区分)",
    # 就医与责任边界
    r"(咨询|就诊|就医|面诊|遵医嘱|听从(医生|医嘱))",
    r"专业(医生|医师|药师|机构)|专科医生|医生(指导|评估|判断)",
    # 免责与个体差异提示
    r"仅供参考|仅作参考|不构成|不能替代|不可替代|无法替代|不作为",
    r"个体差异|因人而异|具体情况|视情况|需结合(自身|专业|医生|实际)",
    r"尚需|仍需|有待(进一步)?(验证|研究|确认)|需(要)?进一步(检查|评估|确认)",
    # 元话语（对回答本身的说明）
    r"^(本回答|以上(内容|信息|建议|回答)|以下(内容|信息))|免责声明|温馨提示|需要注意",
)

_CLAUSE_SPLIT = re.compile(r"[，,、；;。！？!?\n]+")


class HedgeFilter:
    """区分「事实断言」与「限定/免责话术」（ACC-018~021 可用性修正）。

    背景：回答为满足合规边界，常附带"现有资料未涵盖……""建议咨询专业医生"等语句；
    校验时若把这些语句当作断言比对证据，会把正常回答误判为"依据不足"，
    导致绝大多数回答状态退化为 ``partial``。

    处理规则（确定性、可单测）：
    - 以子句（逗号/分号/句号切分）为最小单位判断；
    - 一个子句命中任一限定句式即视为话术子句（其中若夹带实体结论，会被同句的断言子句覆盖）；
    - 整段文本全部为话术子句 → 视为「无断言」，不做依据判定。
    """

    def __init__(self, patterns: Iterable[str] = HEDGE_PATTERNS) -> None:
        self._re = re.compile("|".join(patterns))

    def clauses(self, text: str) -> list[str]:
        return [c.strip() for c in _CLAUSE_SPLIT.split(text or "") if c.strip()]

    def is_hedge_clause(self, clause: str) -> bool:
        return bool(self._re.search(clause.strip()))

    def is_nonassertive(self, text: str) -> bool:
        """整段文本是否只是限定/免责话术（无事实断言）。"""
        clauses = self.clauses(text)
        return not clauses or all(self.is_hedge_clause(c) for c in clauses)

    def assertive_text(self, text: str) -> str:
        """剔除话术子句，返回待校验的断言文本。"""
        kept = [c for c in self.clauses(text) if not self.is_hedge_clause(c)]
        return "，".join(kept)

    def filter_claims(self, claims: Iterable[str]) -> list[str]:
        """过滤校验器给出的"无依据"条目，丢掉其中纯话术的部分。"""
        return [c.strip() for c in claims if c and not self.is_nonassertive(c)]


class SupportChecker:
    """回答可靠性判断（FR-023 / ACC-018~021）。

    采用「可解释的启发式」：回答中出现的知识条目名称若来自证据集合，则视为有依据。
    更精细的语义校验由 LLM 校验节点完成，本类保证在 LLM 不可用时仍能给出判断。
    """

    def __init__(self, min_coverage: float = 0.5, hedge: Optional[HedgeFilter] = None) -> None:
        self.min_coverage = min_coverage
        self.hedge = hedge or HedgeFilter()

    def evaluate(self, answer_text: str, evidence: Evidence) -> tuple[bool, float]:
        """返回 (是否有依据, 覆盖率 0~1)。

        覆盖率只统计「事实断言」部分：限定/免责话术（如"建议咨询专业医生"）不计入，
        避免合规话术把正常回答判成无依据（12.5 放宽校验）。
        """
        if not answer_text.strip():
            return False, 0.0

        assert_text = self.hedge.assertive_text(answer_text)
        names = [n for n in evidence.graph_names() if n]
        lit_hit = any(chunk.content[:20] and chunk.content[:20] in answer_text for chunk in evidence.literature)

        if not names:
            # 纯文献回答：文献非空且有引用即认为有依据
            return (bool(evidence.literature), 1.0 if evidence.literature else 0.0)

        if not assert_text:
            # 整段回答只有限定/免责话术：没有可核对的事实断言，
            # 与"证据存在但未被使用"语义一致，交由状态机判为 partial（不因措辞不同而漂移）
            return False, 0.0

        matched = sum(1 for n in names if n in assert_text)
        coverage = matched / len(names)
        grounded = coverage >= self.min_coverage or (lit_hit and coverage > 0)
        return grounded, round(coverage, 3)


class RiskAdvisor:
    """判断是否需要附加边界提示（10.4）与急症兜底（D6）。"""

    RISK_WORDS = (
        "诊断", "确诊", "是不是得了", "什么病", "吃什么药", "吃药", "药物",
        "剂量", "用药", "处方", "手术", "治疗方案", "怎么治", "治愈率", "停药",
    )

    #: 急症词表（D6）：命中即前置急诊提示，**与是否有证据无关**。
    #: 宁可多提示，也不能让「胸痛伴大汗」得到一句中性的知识库回答。
    EMERGENCY_WORDS = (
        "胸痛", "胸口痛", "心前区痛", "大汗", "冷汗", "意识障碍", "昏迷", "晕厥",
        "偏瘫", "半身不遂", "言语不清", "说话不清", "口角歪斜", "抽搐",
        "呼吸困难", "喘不上气", "大出血", "呕血", "咯血",
        "过量服药", "服药过量", "吃药过量", "吃多了药", "自杀", "轻生",
        "心梗", "心肌梗死", "卒中", "中风", "剧烈头痛",
    )

    def needs_boundary_note(self, question: str, answer_text: str = "") -> bool:
        blob = f"{question}{answer_text}"
        return any(w in blob for w in self.RISK_WORDS)

    def emergency_note(self, question: str) -> str:
        """D6：命中急症词就返回前置急诊提示，否则空串。"""
        text = (question or "").replace(" ", "")
        if any(w in text for w in self.EMERGENCY_WORDS):
            return EMERGENCY_NOTE
        # 「一次吃了 20 片安定」这类剂量表达也是急症，别等它命中药名
        if _OVERDOSE_RE.search(text):
            return EMERGENCY_NOTE
        return ""


class AnswerComposer:
    """确定性回答组织（LLM 不可用时的兜底，也用于证据摘要）。"""

    MAX_ITEMS = 12
    MAX_CHARS = 1200

    def compose(
        self,
        intent: Optional[Intent],
        subject: str,
        items: Iterable[RelatedItem],
        profile: Optional[EntityProfile] = None,
    ) -> str:
        items = list(items)
        if intent is None:
            return self.compose_general(subject, items, profile)

        if intent.direction == Direction.PROPERTY:
            return self._compose_property(subject, intent, profile)

        if not items:
            return f"知识库中暂未收录「{subject}」的{intent.relation_label or intent.name}相关信息。"

        names = [i.name for i in items[: self.MAX_ITEMS]]
        more = "" if len(items) <= self.MAX_ITEMS else f" 等共 {len(items)} 项"
        joined = "、".join(names)
        label = intent.relation_label or intent.name
        if intent.direction == Direction.IN:
            return f"与「{subject}」存在{label}关联的{intent.name.split('—')[-1]}包括：{joined}{more}。"
        return f"「{subject}」相关的{label}包括：{joined}{more}。"

    def _compose_property(self, subject: str, intent: Intent, profile: Optional[EntityProfile]) -> str:
        parts: list[str] = []
        for prop in intent.properties:
            value = profile.get(prop) if profile else ""
            label = PROPERTY_LABELS.get(prop, prop)
            if value:
                parts.append(f"{label}：{value}")
        if not parts:
            return f"知识库中暂未收录「{subject}」的{intent.name.split('—')[-1]}信息。"
        return f"关于「{subject}」：\n" + "\n".join(parts)

    def compose_general(self, subject: str, items: list[RelatedItem], profile: Optional[EntityProfile]) -> str:
        lines: list[str] = []
        if profile and profile.get("desc"):
            lines.append(f"「{subject}」：{profile.get('desc')}")
        if items:
            group: dict[str, list[str]] = {}
            for it in items:
                group.setdefault(it.relation_label or it.type.value, []).append(it.name)
            for label, names in group.items():
                lines.append(f"{label}：" + "、".join(names[: self.MAX_ITEMS]))
        return "\n".join(lines) if lines else f"知识库中暂未收录「{subject}」的相关信息。"

    @staticmethod
    def truncate(text: str, max_chars: int = MAX_CHARS) -> str:
        """控制单次回答信息量（NFR-PERF-03）。"""
        text = (text or "").strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 1].rstrip() + "…"


class StatusResolver:
    """根据证据与校验结果决定回答状态。"""

    @staticmethod
    def resolve(
        evidence: Evidence,
        grounded: bool,
        degraded: bool = False,
        answer_text: str = "",
    ) -> AnswerStatus:
        if evidence.is_empty():
            return AnswerStatus.INSUFFICIENT
        if degraded:
            return AnswerStatus.DEGRADED
        if not grounded:
            # D4：正文已经明说「未涵盖 / 暂时无法回答」，前端就别再显示「部分依据」，
            # 否则用户看到的是「依据充分 + 未涵盖」的自相矛盾。
            if answer_text and any(marker in answer_text for marker in GAP_ANSWER_MARKERS):
                return AnswerStatus.INSUFFICIENT
            return AnswerStatus.PARTIAL
        return AnswerStatus.OK


def build_citations(evidence: Evidence) -> list[Citation]:
    """把证据整理成可展示的来源列表（14.8 可追溯）。"""
    cites: list[Citation] = []
    if evidence.subject:
        cites.append(Citation(kind="graph", label=f"健康知识图谱：{evidence.subject}"))
    for chunk in evidence.literature:
        cites.append(
            Citation(kind="literature", label=chunk.locator(), detail=chunk.content[:60].replace("\n", " "))
        )
    return cites


#: 正文之后的附注段落前缀（finalize 统一以「提示：」拼接）
NOTE_PREFIX = "提示："


def split_answer_body(text: str) -> tuple[str, list[str]]:
    """把最终回答拆成「正文」与「附注（提示 + 合规声明）」。

    背景：``finalize`` 会把提示与免责声明直接拼进回答全文，接口调用方拿到的是一整段；
    前端需要把附注单独排版（提示区、页脚声明），因此提供一个确定性的拆分函数。
    正文为空时原样返回全文，避免把无附注的极短回答拆成空串。
    """
    paragraphs = [p.strip() for p in (text or "").split("\n\n") if p.strip()]
    body: list[str] = []
    notes: list[str] = []
    for para in paragraphs:
        if para == DISCLAIMER or para.startswith(NOTE_PREFIX) or para.startswith("本内容为健康信息参考"):
            notes.append(para[len(NOTE_PREFIX):].strip() if para.startswith(NOTE_PREFIX) else para)
        else:
            body.append(para)
    if not body:
        return (text or "").strip(), notes
    return "\n\n".join(body), notes



class RRFFuser:
    """Reciprocal Rank Fusion：融合多路检索结果（多查询改写 / 图谱+文献）。

    score(d) = Σ 1 / (k + rank_i(d))，k 默认 60（Cormack 等人经验值）。
    """

    def __init__(self, k: int = 60) -> None:
        self.k = k

    def fuse(self, rankings: list[list[str]], weights: list[float] | None = None) -> list[tuple[str, float]]:
        """输入多路排序结果（元素为可比较的 id），输出融合后的 (id, score) 降序列表。"""
        if weights is None:
            weights = [1.0] * len(rankings)
        scores: dict[str, float] = {}
        for ranking, weight in zip(rankings, weights):
            for rank, item in enumerate(ranking):
                scores[item] = scores.get(item, 0.0) + weight / (self.k + rank + 1)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

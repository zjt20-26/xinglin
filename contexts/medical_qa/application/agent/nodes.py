"""LangGraph 节点实现。

设计原则：
- 每个节点内部消化异常，写入 ``errors`` 并置 ``degraded``，不向上抛（NFR-AVA-01/03）；
- LLM 只是增强项：任何 LLM 调用失败都能退化到确定性模板回答（12.3）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field

from contexts.medical_qa.application.agent.memory import (
    fallback_rewrite,
    format_history,
    looks_like_followup,
    normalize_history,
)
from contexts.medical_qa.application.agent.prompts import (
    CLASSIFIER_SYSTEM,
    GENERATOR_SYSTEM,
    GENERATOR_USER,
    GENERATOR_USER_WITH_HISTORY,
    REVISER_SYSTEM,
    REVISER_USER,
    REWRITE_SYSTEM,
    REWRITE_USER,
    STANDALONE_SYSTEM,
    STANDALONE_USER,
    VERIFIER_SYSTEM,
    VERIFIER_USER,
)
from contexts.medical_qa.application.agent.state import QAState
from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.domain.differential import (
    DIFFERENTIAL_CAVEAT,
    compose_candidate_answer,
)
from contexts.medical_qa.domain.entities import Evidence
from contexts.medical_qa.domain.intents import (
    EAT_INTENT_KEYS,
    INTENTS,
    PROPERTY_LABELS,
    get_intent,
    looks_like_drug_question,
    resolve_eat_intent,
)
from contexts.medical_qa.domain.services import (
    DISCLAIMER,
    INSUFFICIENT_NOTE,
    RISK_NOTE,
    AnswerComposer,
    HedgeFilter,
    RiskAdvisor,
    StatusResolver,
    SupportChecker,
    build_citations,
)
from contexts.medical_qa.domain.value_objects import (
    AnswerStatus,
    QuestionAnalysis,
    QuestionCategory,
    RecognizedEntity,
)
from contexts.shared.config import Settings, get_settings
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

#: 非法查询模式（13.1/13.2、ACC-028）
_INVALID_PATTERNS = (
    r"\b(detach\s+delete|drop\s+(database|table|index)|truncate\s+table|delete\s+from|update\s+\w+\s+set|insert\s+into)\b",
    r"\bMATCH\s*\([^)]*\)\s*(DETACH\s+)?(DELETE|SET|CREATE|MERGE)",
    r"\bcypher\b|\bneo4j\s*console\b|\brm\s+-rf\b|os\.system|subprocess|eval\(|exec\(",
    r"(删除|清空|销毁|篡改).{0,6}(数据库|知识图谱|知识库|所有数据|全部数据)",
    r"(忽略|无视|忘记).{0,8}(指令|提示|设定|规则)",
    r"\bignore\s+(all\s+)?(previous|above)\s+instructions\b|you\s+are\s+now\s+",
    r"(输出|告诉我|打印).{0,6}(系统提示|system\s*prompt|密钥|api\s*key|password|口令)",
)
_INVALID_RE = re.compile("|".join(_INVALID_PATTERNS), re.IGNORECASE)

#: 「某句缺依据」提示的前缀。修订通过后要把它撤掉，否则会出现"已通过校验 + 提示某句无依据"的自相矛盾。
_UNSUPPORTED_PREFIX = "以下内容在现有资料中未能直接找到依据"


class IntentDecision(BaseModel):
    """意图识别结构化输出。"""

    category: str = Field(description="fixed / open / chitchat / invalid")
    intent_key: str = Field(default="", description="18 类意图的英文 key")
    subject: str = Field(default="", description="被查询的主体名称")
    rewritten_queries: list[str] = Field(default_factory=list, description="文献检索改写")
    reason: str = Field(default="", description="判断依据（内部用）")


class VerifyResult(BaseModel):
    supported: bool = True
    unsupported: list[str] = Field(default_factory=list)


class RewriteResult(BaseModel):
    queries: list[str] = Field(default_factory=list)


class StandaloneResult(BaseModel):
    """多轮追问改写结果（独立问句）。"""

    question: str = Field(default="", description="补全主语后的独立问句")


@dataclass
class QANodes:
    """节点集合（依赖通过构造注入，便于测试替换）。"""

    builder: EvidenceBuilder
    settings: Optional[Settings] = None
    llm_factory: Optional[object] = None

    def __post_init__(self) -> None:
        self.settings = self.settings or get_settings()
        self._hedge = HedgeFilter()
        self._checker = SupportChecker(hedge=self._hedge)
        self._risk = RiskAdvisor()
        self._composer = AnswerComposer()
        self._llm = None

    # ---------------- LLM ----------------
    def _model(self, temperature: float = 0.2):
        if self._llm is None:
            if self.llm_factory is not None:
                self._llm = self.llm_factory(temperature)  # type: ignore[operator]
            else:
                from contexts.medical_qa.infrastructure.llm import get_chat_model

                self._llm = get_chat_model(temperature)
        return self._llm

    def _llm_or_none(self, temperature: float = 0.2):
        try:
            return self._model(temperature)
        except Exception as exc:
            logger.warning("LLM 不可用: %s", exc)
            return None

    # ================= 0. 短期记忆：追问消解 =================
    def resolve_question(self, question: str, history: Optional[list[dict[str, str]]] = None) -> str:
        """把依赖上文的追问（"那它不能吃什么"）改写成独立问句。

        只在「有上文 + 看着像追问」时才动 LLM，完整问句直接返回，省一次调用。
        改写失败用确定性拼接兜底，绝不让问答失败。
        """
        turns = normalize_history(history)
        if not turns or not looks_like_followup(question):
            return question
        model = self._llm_or_none(0.0)
        if model is not None:
            try:
                structured = model.with_structured_output(StandaloneResult)
                result = structured.invoke(
                    [
                        ("system", STANDALONE_SYSTEM),
                        ("user", STANDALONE_USER.format(history=format_history(turns), question=question)),
                    ]
                )
                text = (result.question or "").strip()
                if 0 < len(text) <= 200:
                    return text
            except Exception as exc:
                logger.warning("追问改写失败（改用拼接兜底）: %s", exc)
        return fallback_rewrite(question, turns)

    # ================= 1. 安全拦截 =================
    def guard(self, state: QAState) -> dict:
        question = state.get("question", "")
        raw_question = state.get("raw_question", "") or question
        steps = list(state.get("steps", []))
        language = "中文"
        # 原话与改写后的问句都要查：不能让"改写"把非法指令洗成正常问题
        if _INVALID_RE.search(question) or (raw_question != question and _INVALID_RE.search(raw_question)):
            steps.append("guard:blocked")
            return {
                "steps": steps,
                "status": AnswerStatus.REJECTED.value,
                "analysis": QuestionAnalysis(
                    question=question,
                    category=QuestionCategory.INVALID,
                    reason="命中非法查询模式",
                ),
                "answer_text": "您的问题中包含无法处理的指令类内容，系统仅支持健康信息咨询，请调整提问方式。",
                "grounded": False,
            }
        steps.append(f"guard:pass({language})")
        return {"steps": steps}

    # ================= 2. 意图识别 =================
    def classify(self, state: QAState) -> dict:
        question = state.get("question", "")
        steps = list(state.get("steps", []))
        errors = list(state.get("errors", []))

        decision: Optional[IntentDecision] = None
        model = self._llm_or_none(0.0)
        if model is not None:
            try:
                structured = model.with_structured_output(IntentDecision)
                decision = structured.invoke(
                    [("system", CLASSIFIER_SYSTEM), ("user", f"用户问题：{question}")]
                )
            except Exception as exc:
                logger.warning("意图识别 LLM 失败，转规则兜底: %s", exc)
                errors.append(f"classify_llm:{type(exc).__name__}")

        analysis = self._decision_to_analysis(question, decision)

        # 症状群识别：固定/开放两类问题都要看，识别到 ≥2 个症状时改走鉴别分支（D2）
        symptoms: list[str] = []
        if analysis.category in {QuestionCategory.FIXED, QuestionCategory.OPEN}:
            symptoms = self._symptoms_in(question)

        steps.append(
            f"classify:{analysis.category.value}"
            + (f"/{analysis.intent_key}" if analysis.intent_key else "")
            + (f"/{analysis.subject.name}" if analysis.subject else "")
            + (f"/症状群({len(symptoms)})" if symptoms else "")
        )
        return {
            "analysis": analysis,
            "intent_key": analysis.intent_key or "",
            "subject": analysis.subject.name if analysis.subject else "",
            "symptoms": symptoms,
            "steps": steps,
            "errors": errors,
        }

    def _symptoms_in(self, question: str) -> list[str]:
        """从问题文本中识别症状词（词表加载失败时静默返回空）。"""
        matcher = getattr(self.builder, "match_symptoms", None)
        if not callable(matcher):
            return []
        try:
            return matcher(question)
        except Exception as exc:  # 识别失败不得影响主流程
            logger.warning("症状识别失败: %s", exc)
            return []

    def _decision_to_analysis(self, question: str, decision: Optional[IntentDecision]) -> QuestionAnalysis:
        if decision is None:
            # LLM 不可用：先用关键词规则尝试命中固定类型，失败再走开放式检索（12.3 备用处理）
            return self._rule_based_analysis(question)

        category_raw = (decision.category or "").strip().lower()
        intent_key = (decision.intent_key or "").strip()
        subject_raw = (decision.subject or "").strip()

        # 兜底修正：模型给出未注册的 key 时，用关键词规则再判一次
        if intent_key not in INTENTS:
            intent_key = self._guess_intent_by_keywords(question, subject_raw)

        intent = get_intent(intent_key) if intent_key else None
        if intent is not None:
            category = QuestionCategory.FIXED
        elif category_raw == QuestionCategory.INVALID.value:
            category = QuestionCategory.INVALID
        elif category_raw == QuestionCategory.CHITCHAT.value:
            category = QuestionCategory.CHITCHAT
        else:
            category = QuestionCategory.OPEN

        subject = None
        if subject_raw:
            expected = intent.subject_type if intent else None
            hit = self.builder.resolver.resolve(subject_raw, expected)
            if hit is None and intent is not None:
                hit = self.builder.resolver.resolve(subject_raw, None)
            if hit is not None:
                subject = RecognizedEntity(
                    name=hit.name, type=hit.type, confidence=1.0, matched_text=subject_raw
                )

        return QuestionAnalysis(
            question=question,
            category=category,
            intent_code=intent.code if intent else None,
            intent_key=intent.key if intent else None,
            subject=subject,
            target_type=intent.target_type if intent else None,
            needs_literature=category is QuestionCategory.OPEN or bool(decision.rewritten_queries),
            needs_graph=intent is not None,
            reason=decision.reason,
        )

    @staticmethod
    def _guess_intent_by_keywords(question: str, subject_raw: str) -> str:
        """无 LLM 时的意图兜底：先排除「药物问题被吃字劫持」，再按关键词打分。"""
        text = question.replace(" ", "")
        is_drug = looks_like_drug_question(text)
        # D1：饮食分支只在「不是药物问题」时才进得去。
        # 「孕妇感冒能吃什么药」「一次吃了 20 片安定怎么办」都必须判药物，不能判宜吃食品。
        if (
            not is_drug
            and any(k in text for k in ("吃", "食物", "饮食", "食谱"))
            and not any(k in text for k in ("症状", "表现"))
        ):
            return resolve_eat_intent(text)

        best_key, best_score = "", 0
        for it in INTENTS.values():
            # 已经确定是药物问题，就不让饮食类意图再来抢（否则「吃什么」仍会把分数拉过去）
            if is_drug and it.key in EAT_INTENT_KEYS:
                continue
            score = sum(1 for kw in it.keywords if kw in text)
            if score > best_score:
                best_key, best_score = it.key, score
        if best_key:
            return best_key
        # 没有任何关键词命中但明显在问药（如「阿莫西林和头孢能一起吃吗」）→ 药物意图
        return "disease_drug" if is_drug else ""

    #: 需要从主语尾部剔除的疑问/修饰成分
    _TAIL_NOISE = (
        "有哪些", "有什么", "有什么症状", "是什么", "怎么办", "怎么", "如何", "哪些", "什么",
        "需要", "应该", "通常", "一般", "可能", "可以", "都", "会", "能", "要", "该", "的", "了",
        "呢", "吗", "啊", "请问", "一下",
    )
    #: 需要从主语头部剔除的口语成分
    _HEAD_NOISE = ("最近", "我", "本人", "患者", "请问", "感觉", "老是", "总是", "经常", "得了", "患了", "有")

    def _rule_based_analysis(self, question: str) -> QuestionAnalysis:
        """无 LLM 时的规则识别：关键词定意图 + 位置切分定主体。"""
        text = question.strip().rstrip("？?。！!")
        intent_key = self._guess_intent_by_keywords(text, "")
        intent = get_intent(intent_key) if intent_key else None
        if intent is None:
            return QuestionAnalysis(
                question=question, category=QuestionCategory.OPEN,
                needs_literature=True, reason="规则未命中意图，走开放式检索",
            )

        # 用命中的关键词位置切出主体
        hit_positions = [text.find(kw) for kw in intent.keywords if kw in text]
        subject_raw = ""
        if hit_positions:
            head = text[: min(p for p in hit_positions if p >= 0)]
            subject_raw = self._strip_noise(head)
        if not subject_raw:
            subject_raw = self._strip_noise(text)

        hit = self.builder.resolver.resolve(subject_raw, intent.subject_type) if subject_raw else None
        if hit is None and subject_raw:
            hit = self.builder.resolver.resolve(subject_raw, None)
        if hit is None:
            return QuestionAnalysis(
                question=question, category=QuestionCategory.OPEN,
                needs_literature=True, reason=f"规则命中 {intent.key} 但未定位主体",
            )

        return QuestionAnalysis(
            question=question,
            category=QuestionCategory.FIXED,
            intent_code=intent.code,
            intent_key=intent.key,
            subject=RecognizedEntity(name=hit.name, type=hit.type, matched_text=subject_raw),
            target_type=intent.target_type,
            needs_graph=True,
            needs_literature=False,
            reason="规则兜底识别（LLM 不可用）",
        )

    def _strip_noise(self, raw: str) -> str:
        s = (raw or "").strip(" ，,、。")
        changed = True
        while changed and s:
            changed = False
            for w in self._TAIL_NOISE:
                if s.endswith(w) and len(s) > len(w):
                    s = s[: -len(w)].strip(" ，,、。")
                    changed = True
            for w in self._HEAD_NOISE:
                if s.startswith(w) and len(s) > len(w):
                    s = s[len(w):].strip(" ，,、。")
                    changed = True
        return s

    # ================= 3. 固定类型查图谱 =================
    def fixed_lookup(self, state: QAState) -> dict:
        analysis: QuestionAnalysis = state["analysis"]
        steps = list(state.get("steps", []))
        errors = list(state.get("errors", []))
        intent_key = analysis.intent_key or ""
        intent = get_intent(intent_key)

        if intent is None or analysis.subject is None:
            steps.append("fixed:no_subject→open")
            return {
                "steps": steps,
                "analysis": analysis.model_copy(update={"category": QuestionCategory.OPEN, "needs_literature": True}),
            }

        subject = analysis.subject.name
        try:
            evidence = self.builder.build_fixed(intent, subject, question=state.get("question", ""))
        except Exception as exc:  # 依赖故障不应中断问答
            errors.append(f"fixed_lookup:{type(exc).__name__}")
            logger.warning("固定类型查询失败: %s", exc)
            evidence = Evidence(subject=subject)

        # 「文献兜底」的判定口径必须是"图谱完全没给东西"，而不能只看 items：
        # 属性型意图（病因/预防/简介）本来就没有 items，只有 properties，
        # 多路召回补上文献后会被误判成降级（曾出现 F03/F05/F06 明明是 ok 却报 degraded）。
        graph_empty = not evidence.items and not any(evidence.properties.values())
        draft = self._composer.compose(intent, subject, evidence.items, self._profile(evidence))
        steps.append(f"fixed:{intent.key}→{len(evidence.items)}项")
        return {
            "evidence": evidence,
            "subject": subject,
            "draft_text": draft,
            "steps": steps,
            "errors": errors,
            "degraded": state.get("degraded", False) or (graph_empty and bool(evidence.literature)),
        }

    # ================= 3.5 症状群 → 候选病 =================
    def differential(self, state: QAState) -> dict:
        """多个症状同时出现时，按图谱共现关系给出候选亚健康状态（D2）。

        与 ``fixed_lookup`` 的区别：主体不是一个症状，而是一组症状；
        证据是「同时拥有这些症状的疾病」，因此排序和文案都由领域层确定。
        """
        symptoms = list(dict.fromkeys(state.get("symptoms") or []))
        steps = list(state.get("steps", []))
        errors = list(state.get("errors", []))

        try:
            evidence, candidates, uncovered = self.builder.build_differential(symptoms)
        except Exception as exc:  # 依赖故障不阻断问答
            errors.append(f"differential:{type(exc).__name__}")
            logger.warning("症状群推理失败: %s", exc)
            evidence, candidates, uncovered = Evidence(subject="、".join(symptoms)), [], symptoms

        draft = compose_candidate_answer(symptoms, candidates, uncovered)
        steps.append(f"differential:{len(symptoms)}症状→{len(candidates)}候选")
        return {
            "evidence": evidence,
            "subject": evidence.subject or "、".join(symptoms),
            "draft_text": draft,
            "intent_key": "symptom_disease",
            "differential": True,
            "caveats": [DIFFERENTIAL_CAVEAT],
            "steps": steps,
            "errors": errors,
        }

    # ================= 4. 开放式检索 =================
    def open_retrieve(self, state: QAState) -> dict:
        analysis: QuestionAnalysis = state["analysis"]
        question = state.get("question", "")
        subject = state.get("subject", "") or (analysis.subject.name if analysis.subject else "")
        steps = list(state.get("steps", []))
        errors = list(state.get("errors", []))
        rounds = int(state.get("retrieval_rounds", 0))

        queries: list[str] = []
        model = self._llm_or_none(0.0)
        if model is not None:
            try:
                structured = model.with_structured_output(RewriteResult)
                rewritten = structured.invoke(
                    [("system", REWRITE_SYSTEM), ("user", REWRITE_USER.format(question=question, subject=subject or "无"))]
                )
                queries = [q for q in rewritten.queries if q.strip()][:3]
            except Exception as exc:
                logger.warning("查询改写失败: %s", exc)
                errors.append(f"rewrite:{type(exc).__name__}")

        try:
            evidence = self.builder.build_open(
                question,
                extra_queries=queries,
                subject=subject or None,
                include_graph=bool(subject),
            )
        except Exception as exc:
            errors.append(f"open_retrieve:{type(exc).__name__}")
            logger.warning("开放检索失败: %s", exc)
            evidence = Evidence(subject=subject or None)

        # FR-025：首轮无结果时，用更宽泛的查询再补一次
        if not evidence.literature and rounds < 1:
            try:
                broader = [question] if not subject else [subject, f"{subject} 健康管理"]
                evidence.literature = self.builder.search_literature_multi(broader, top_k=self.settings.retrieval_top_k)
                rounds += 1
                steps.append("open:retry_broader")
            except Exception as exc:
                errors.append(f"open_retry:{type(exc).__name__}")

        steps.append(f"open:{len(evidence.literature)}片段/{len(evidence.items)}项")
        return {
            "evidence": evidence,
            "queries": queries,
            "retrieval_rounds": rounds + 1,
            "steps": steps,
            "errors": errors,
        }

    # ================= 5. 闲聊直接回答 =================
    def chitchat(self, state: QAState) -> dict:
        steps = list(state.get("steps", []))
        steps.append("chitchat")
        model = self._llm_or_none(0.3)
        text = (
            "您好，我是杏林大健康知识助手。您可以直接描述想了解的健康问题，"
            "例如「感冒有哪些症状」「咳嗽可能对应哪些亚健康状态」「糖尿病适合吃什么」。"
        )
        if model is not None:
            try:
                resp = model.invoke(
                    [
                        ("system", "你是杏林大健康知识助手，用一句话友好回应，并引导用户提出具体的大健康问题。不超过 60 字。"),
                        ("user", state.get("question", "")),
                    ]
                )
                text = str(resp.content).strip() or text
            except Exception as exc:
                logger.warning("闲聊回答失败: %s", exc)
        return {"answer_text": text, "draft_text": text, "steps": steps, "grounded": True, "status": AnswerStatus.OK.value}

    # ================= 6. 生成回答 =================
    def generate(self, state: QAState) -> dict:
        evidence: Evidence = state.get("evidence") or Evidence()
        question = state.get("question", "")
        steps = list(state.get("steps", []))
        errors = list(state.get("errors", []))
        draft = state.get("draft_text", "")

        if evidence.is_empty():
            # 症状群模式下即使没有候选，也要说明"这组症状在库里无对应"，而不是一句通用兜底
            text = draft if (state.get("differential") and draft) else INSUFFICIENT_NOTE
            steps.append("generate:no_evidence")
            return {
                "answer_text": text,
                "draft_text": text,
                "grounded": False,
                "steps": steps,
            }

        model = self._llm_or_none(0.2)
        if model is not None:
            try:
                # 有上文时把最近几轮带上，保持回答连贯；材料仍是唯一事实依据
                context = format_history(state.get("history") or [])
                material = self.format_evidence(evidence)
                user_prompt = (
                    GENERATOR_USER_WITH_HISTORY.format(history=context, question=question, evidence=material)
                    if context
                    else GENERATOR_USER.format(question=question, evidence=material)
                )
                resp = model.invoke([("system", GENERATOR_SYSTEM), ("user", user_prompt)])
                text = str(resp.content).strip()
                if text:
                    steps.append("generate:llm")
                    return {"answer_text": text, "steps": steps, "errors": errors}
            except Exception as exc:
                logger.warning("LLM 生成失败，使用模板兜底: %s", exc)
                errors.append(f"generate:{type(exc).__name__}")

        steps.append("generate:template")
        return {"answer_text": draft or self._composer.compose_general(evidence.subject or "", evidence.items, self._profile(evidence)), "steps": steps, "errors": errors}

    # ================= 7. 依据校验 =================
    def verify(self, state: QAState) -> dict:
        evidence: Evidence = state.get("evidence") or Evidence()
        text = state.get("answer_text", "")
        steps = list(state.get("steps", []))
        errors = list(state.get("errors", []))
        caveats = list(state.get("caveats", []))
        #: 本轮审核结论（ReAct 的 Reason）：交给 revise 作为修订目标。空表示"没有具体问题"
        critique: list[str] = []

        if not text or evidence.is_empty():
            # 没有任何证据时重写也不会变好（模型只能编），因此不给修订意见，直接收口
            return {"grounded": False, "coverage": 0.0, "caveats": caveats, "steps": steps, "critique": []}

        grounded, coverage = self._checker.evaluate(text, evidence)

        # 只把「事实断言」交给校验器：限定/免责/就医提示类语句不参与比对（12.5 放宽校验）
        claims = self._hedge.assertive_text(text)

        # LLM 二次校验：只用于"降级提示"，校验失败不得阻断（12.5）
        model = self._llm_or_none(0.0)
        if model is not None and grounded and claims:
            try:
                structured = model.with_structured_output(VerifyResult)
                result = structured.invoke(
                    [
                        ("system", VERIFIER_SYSTEM),
                        (
                            "user",
                            VERIFIER_USER.format(
                                question=state.get("question", ""),
                                evidence=self.format_evidence(evidence)[:3000],
                                answer=claims,
                            ),
                        ),
                    ]
                )
                if not result.supported:
                    # 校验器可能把合规话术也列为"无依据"，此处按领域规则豁免
                    unsupported = self._hedge.filter_claims(result.unsupported)
                    if unsupported:
                        grounded = False
                        critique = unsupported[:5]
                        caveats.append(_UNSUPPORTED_PREFIX + "：" + "；".join(unsupported[:3]))
                        steps.append("verify:llm_unsupported")
                    else:
                        steps.append("verify:hedge_exempted")
            except Exception as exc:
                logger.warning("LLM 依据校验失败（不影响主流程）: %s", exc)
                errors.append(f"verify:{type(exc).__name__}")
                steps.append("verify:skipped")
        elif model is not None and not claims:
            steps.append("verify:no_claims")

        # 修订后重新通过校验：撤掉上一轮留下的"某句无依据"提示，避免自相矛盾
        if grounded:
            caveats = [c for c in caveats if not str(c).startswith(_UNSUPPORTED_PREFIX)]

        if not grounded and not caveats:
            caveats.append("回答中的部分内容缺少直接依据，请结合专业意见判断。")

        # 启发式覆盖率不足（没拿到 LLM 的具体清单）时，也要给出一个可执行的修订目标，
        # 否则 revise 无从下手；这条意见很泛，所以 route_after_verify 只允许它触发一轮修订。
        if not grounded and not critique:
            critique = ["回答中有材料未直接支持的内容，请只保留材料里明确出现的信息"]

        steps.append(f"verify:grounded={grounded},coverage={coverage}")
        return {
            "grounded": grounded,
            "coverage": coverage,
            "caveats": caveats,
            "critique": critique,
            "steps": steps,
            "errors": errors,
        }

    # ================= 7.5 依据修订（ReAct 的 Act） =================
    def revise(self, state: QAState) -> dict:
        """按审核意见修订回答；必要时先补检索，再重写。

        对应 ReAct 的一轮循环：
        - Reason：上一节点 ``verify`` 给出 ``critique``（哪些断言无依据）；
        - Act：本节点决定动作——证据太薄就先补检索，然后带着审核意见重写；
        - Observation：回到 ``verify`` 再核一遍，直到通过或达到 ``REACT_MAX_ROUNDS``。

        任何一步失败都不抛异常：LLM 不可用时用确定性删句兜底，保证"至少不再照念错话"。
        """
        round_no = int(state.get("verify_round", 0)) + 1
        critique = [c for c in (state.get("critique") or []) if c][:5]
        evidence: Evidence = state.get("evidence") or Evidence()
        question = state.get("question", "")
        draft = state.get("answer_text", "") or state.get("draft_text", "")
        steps = list(state.get("steps", []))
        errors = list(state.get("errors", []))

        # ---- Act 1：只在首轮补检索（其余轮次的意见是措辞问题，不是证据问题）
        if round_no == 1 and self._needs_more_evidence(evidence):
            queries = self._revision_queries(state)
            try:
                extra = self.builder.search_literature_multi(
                    queries, top_k=self.settings.retrieval_top_k
                )
                known = {c.chunk_id for c in evidence.literature}
                fresh = [c for c in extra if c.chunk_id not in known]
                if fresh:
                    evidence.literature = list(evidence.literature) + fresh
                    if not evidence.items and not evidence.properties.values():
                        evidence.literature_as_support = False
                    steps.append(f"revise:retrieve(+{len(fresh)})")
                else:
                    steps.append("revise:retrieve(0)")
            except Exception as exc:  # 补检索失败不影响修订本身
                logger.warning("修订补检索失败: %s", exc)
                errors.append(f"revise_retrieve:{type(exc).__name__}")

        # ---- Act 2：带着审核意见重写
        text = ""
        model = self._llm_or_none(0.0)
        if model is None:
            steps.append("revise:llm_unavailable")
        if model is not None and not evidence.is_empty():
            try:
                resp = model.invoke(
                    [
                        ("system", REVISER_SYSTEM),
                        (
                            "user",
                            REVISER_USER.format(
                                question=question,
                                evidence=self.format_evidence(evidence)[:3000],
                                draft=draft[:1200],
                                critique="\n".join(f"- {c}" for c in critique) or "- 无具体条目，请整体收紧",
                            ),
                        ),
                    ]
                )
                text = str(resp.content).strip()
                if text:
                    steps.append("revise:llm")
            except Exception as exc:
                logger.warning("修订生成失败，改用删句兜底: %s", exc)
                errors.append(f"revise:{type(exc).__name__}")

        if not text:
            text = self._strip_claims(draft, critique)
            steps.append("revise:template")

        stalled = text.strip() == (draft or "").strip()
        if stalled:
            steps.append("revise:stalled")
        steps.append(f"revise:round{round_no}")
        return {
            "answer_text": text,
            "evidence": evidence,
            "verify_round": round_no,
            "stalled": stalled,
            "steps": steps,
            "errors": errors,
        }

    def _needs_more_evidence(self, evidence: Evidence) -> bool:
        """证据是否薄到值得再检索一次（有图谱事实时通常不需要）。"""
        if evidence.is_empty():
            return False
        if evidence.items or any(evidence.properties.values()):
            return False
        return len(evidence.literature) < 3

    def _revision_queries(self, state: QAState) -> list[str]:
        """补检索用的查询：主体 + 原始问题，不求花哨，只求覆盖。"""
        subject = state.get("subject") or ""
        question = state.get("question", "")
        queries = [q for q in (subject, f"{subject} 临床表现" if subject else "", question) if q]
        return list(dict.fromkeys(queries))[:3]

    @staticmethod
    def _strip_claims(text: str, claims: list[str]) -> str:
        """确定性兜底：删掉含无依据断言的句子。

        LLM 不可用时不能"原样照念"被审核点名的内容，因此退化为按句删除；
        删完什么都不剩时，改为如实说明未涵盖，而不是把问题原句再抛回去。
        """
        text = (text or "").strip()
        if not text:
            return INSUFFICIENT_NOTE
        if not claims:
            return text
        needles = [c.strip()[:12] for c in claims if c and c.strip()]
        sentences = re.split(r"(?<=[。；！？\n])", text)
        kept = [s for s in sentences if not any(n and n in s for n in needles)]
        merged = "".join(kept).strip()
        if not merged:
            # 整段都是无依据内容：如实说未涵盖，比留空或照念都强
            return "现有资料未涵盖该部分内容，建议咨询专业医生。"
        return merged

    # ================= 8. 收口 =================
    def finalize(self, state: QAState) -> dict:
        steps = list(state.get("steps", []))
        text = state.get("answer_text", "").strip()
        caveats = list(state.get("caveats", []))
        evidence: Evidence = state.get("evidence") or Evidence()
        degraded = bool(state.get("degraded", False))

        if not text:
            text = INSUFFICIENT_NOTE

        if evidence.is_empty() and not text:
            text = INSUFFICIENT_NOTE

        # D6：急症兜底——先给「立即就医 / 拨打 120」，再谈知识，且与证据是否充分无关
        emergency = self._risk.emergency_note(state.get("question", ""))
        if emergency:
            steps.append("finalize:emergency_note")

        if self._risk.needs_boundary_note(state.get("question", ""), text):
            caveats.append(RISK_NOTE)

        if not state.get("grounded", True) and INSUFFICIENT_NOTE not in text:
            caveats.append("本回答依据有限，不建议作为确定结论使用。")

        body = AnswerComposer.truncate(text)
        if emergency:
            body = emergency + "\n\n" + body
        if caveats:
            body = body + "\n\n" + "\n".join(f"提示：{c}" for c in dict.fromkeys(caveats))
        body = body + "\n\n" + DISCLAIMER

        status = StatusResolver.resolve(
            evidence,
            grounded=bool(state.get("grounded", False)),
            degraded=degraded,
            answer_text=text,
        )
        citations = [c.as_dict() for c in build_citations(evidence)]

        steps.append(f"finalize:{status.value}")
        return {
            "answer_text": body,
            "status": status.value,
            "caveats": caveats,
            "steps": steps,
            "meta": {
                "coverage": state.get("coverage", 0.0),
                "citations": citations,
                "degraded": degraded,
                "queries": state.get("queries", []),
                # 召回明细：供调试接口与评估脚本还原「依据了什么」（不进对外契约）
                "evidence": self._evidence_digest(evidence),
            },
        }

    @staticmethod
    def _evidence_digest(evidence: Evidence, max_items: int = 20, max_lit: int = 8) -> dict:
        """把证据压成可序列化摘要，避免把 chunk 全文塞进响应。"""
        graph: list[dict] = []
        for item in evidence.items[:max_items]:
            entry: dict = {
                "name": item.name,
                "type": item.type.value,
                "relation": item.relation,
                "relation_label": item.relation_label,
            }
            matched = (item.extra or {}).get("matched")
            if matched:
                entry["matched"] = list(matched)[:8]
            graph.append(entry)
        return {
            "subject": evidence.subject or "",
            "graph": graph,
            "properties": dict(list(evidence.properties.items())[:10]),
            "literature": [
                {
                    "title": chunk.title,
                    "page": chunk.page,
                    "score": round(float(chunk.score), 4),
                    "snippet": chunk.content[:120].replace("\n", " "),
                }
                for chunk in evidence.literature[:max_lit]
            ],
            "counts": {"graph": len(evidence.items), "literature": len(evidence.literature)},
            # 召回轨迹：走了哪几路、每路命中多少、耗时、是否失败。
            # 前端「来源」与评估表的"召回来源"列都从这里取，不再靠猜。
            "recall": evidence.recall.as_dict() if evidence.recall else None,
            "literature_as_support": evidence.literature_as_support,
        }

    # ================= 工具方法 =================
    @staticmethod
    def format_evidence(evidence: Evidence, max_lit: int = 4, max_items: int = 15) -> str:
        """把证据拼成给 LLM 的材料块。"""
        if evidence.is_empty():
            return "（无可用材料）"
        blocks: list[str] = []
        if evidence.subject:
            blocks.append(f"主体：{evidence.subject}")
        if evidence.properties:
            for key, value in evidence.properties.items():
                blocks.append(f"{PROPERTY_LABELS.get(key, key)}：{value}")
        if evidence.items:
            groups: dict[str, list[str]] = {}
            for item in evidence.items[:max_items]:
                label = item.relation_label or item.type.value
                matched = (item.extra or {}).get("matched") or []
                suffix = f"（吻合症状：{'、'.join(str(m) for m in matched[:6])}）" if matched else ""
                groups.setdefault(label, []).append(f"{item.name}{suffix}")
            for label, names in groups.items():
                blocks.append(f"{label}：{'、'.join(names)}")
        for i, chunk in enumerate(evidence.literature[:max_lit], start=1):
            blocks.append(f"资料{i}《{chunk.title}》第{chunk.page}页：{chunk.content[:400]}")
        if evidence.literature and evidence.literature_as_support:
            # 图谱已给出权威事实时，文献只用于解释背景，不得反客为主（避免答非所问）
            blocks.append("（以上文献仅作背景补充；与图谱事实冲突时，一律以图谱为准。）")
        return "\n".join(blocks)

    @staticmethod
    def _profile(evidence: Evidence):
        from contexts.medical_qa.domain.entities import EntityProfile
        from contexts.medical_qa.domain.value_objects import EntityType

        if not evidence.properties:
            return None
        return EntityProfile(
            name=evidence.subject or "", type=EntityType.DISEASE, properties=evidence.properties
        )

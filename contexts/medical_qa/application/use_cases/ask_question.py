"""用例：处理一次健康咨询问答（编排入口 + 缓存 + 并发合并）。"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from contexts.medical_qa.application.agent.graph import build_qa_graph
from contexts.medical_qa.application.agent.memory import normalize_history
from contexts.medical_qa.application.agent.nodes import QANodes
from contexts.medical_qa.application.agent.state import empty_state
from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.domain.entities import Answer, Citation
from contexts.medical_qa.domain.repositories import AnswerCache, HealthGraphRepository, LiteratureRepository
from contexts.medical_qa.domain.value_objects import AnswerStatus
from contexts.shared.errors import InvalidQuestionError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

MAX_QUESTION_LEN = 500


@dataclass
class AskQuestionUseCase:
    """对外暴露的问答用例。"""

    graph_repo: HealthGraphRepository
    literature_repo: LiteratureRepository
    builder: Optional[EvidenceBuilder] = None
    nodes: Optional[QANodes] = None
    cache: Optional[AnswerCache] = None
    _graph: object = field(default=None, init=False, repr=False)
    _flight: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.builder is None:
            self.builder = EvidenceBuilder(self.graph_repo, self.literature_repo)
        if self.nodes is None:
            self.nodes = QANodes(builder=self.builder)
        self._graph = build_qa_graph(self.nodes)
        if self._flight is None:
            from contexts.medical_qa.infrastructure.memory_cache import SingleFlight

            self._flight = SingleFlight()

    # ---------------- 对外入口 ----------------
    def execute(
        self,
        question: str,
        trace_id: str = "",
        use_cache: bool = True,
        history: Optional[list[dict[str, str]]] = None,
    ) -> Answer:
        """处理一次提问。

        ``history`` 是**当前会话**最近几轮问答（前端随请求带上，不落服务端），
        只用于把追问改写成独立问句；证据仍完全来自本次检索。
        """
        started = time.time()
        question = (question or "").strip()
        if not question:
            raise InvalidQuestionError("问题不能为空")
        if len(question) > MAX_QUESTION_LEN:
            question = question[:MAX_QUESTION_LEN]
        trace_id = trace_id or uuid.uuid4().hex[:12]

        turns = normalize_history(history)
        resolved = self._resolve(question, turns)

        # 缓存键用「消解后的问题」：不同上文可能对应同一独立问句，可复用；
        # 反之同一句追问换个上文（不同主体）不会命中错答案。
        key = self._key(resolved)
        if use_cache:
            hit = self._cache_get(key)
            if hit is not None:
                answer = self._decode(hit)
                answer.cached = True
                answer.meta["trace_id"] = trace_id
                answer.meta["elapsed"] = round(time.time() - started, 3)
                answer.meta["cache"] = "hit"
                answer.meta["resolved_question"] = resolved
                return answer

        # 并发合并：同一问题的并发请求只真正跑一次
        result, leader = (None, True)
        try:
            result, leader = self._flight.run(  # type: ignore[union-attr]
                key, lambda: self._run(resolved, trace_id, started, turns, question)
            )
        except Exception as exc:  # SingleFlight 本身异常不应影响问答
            logger.warning("并发合并失败，回退直接执行: %s", exc)
            result, leader = self._run(resolved, trace_id, started, turns, question), True

        if not leader:
            hit = self._cache_get(key)
            if hit is not None:
                answer = self._decode(hit)
                answer.cached = True
                answer.meta["trace_id"] = trace_id
                answer.meta["cache"] = "merged"
                answer.meta["elapsed"] = round(time.time() - started, 3)
                answer.meta["resolved_question"] = resolved
                return answer
            result = self._run(resolved, trace_id, started, turns, question)

        if use_cache and result.status not in {AnswerStatus.FAILED, AnswerStatus.REJECTED}:
            self._cache_set(key, self._encode(result))
        return result

    def _resolve(self, question: str, history: list[dict[str, str]]) -> str:
        """追问消解；任何异常都退回原问句（短期记忆是增强项，不是必需项）。"""
        if not history:
            return question
        try:
            nodes = self.nodes
            resolver = getattr(nodes, "resolve_question", None)
            if not callable(resolver):
                return question
            resolved = str(resolver(question, history) or "").strip()
            return resolved[:MAX_QUESTION_LEN] if resolved else question
        except Exception as exc:
            logger.warning("追问消解失败（按原问句处理）: %s", exc)
            return question

    # ---------------- 内部流程 ----------------
    def _run(
        self,
        question: str,
        trace_id: str,
        started: float,
        history: Optional[list[dict[str, str]]] = None,
        raw_question: str = "",
    ) -> Answer:
        max_rounds = int(getattr(self.nodes.settings, "react_max_rounds", 5) or 5)
        state = empty_state(
            question, trace_id, history=history, raw_question=raw_question, max_rounds=max_rounds
        )
        try:
            result = self._graph.invoke(state, config={"recursion_limit": 25})  # type: ignore[union-attr]
        except Exception as exc:  # 图执行整体失败 → 兜底（12.3 / ACC-025）
            logger.exception("问答流程异常: %s", exc)
            return Answer(
                text="抱歉，本次回答生成未能完成，请稍后重试。如急需了解相关信息，可换一种问法再试一次。",
                status=AnswerStatus.FAILED,
                caveats=["服务临时异常"],
                meta={"trace_id": trace_id, "elapsed": round(time.time() - started, 2)},
            )

        analysis = result.get("analysis")
        meta = dict(result.get("meta") or {})
        meta.update(
            {
                "trace_id": trace_id,
                "elapsed": round(time.time() - started, 2),
                "steps": result.get("steps", []),
                "errors": result.get("errors", []),
                "category": analysis.category.value if analysis else "",
                "subject": result.get("subject", ""),
                # 实际用于检索/生成的问句（有上文追问时与用户原话不同），前端可展示"理解为"
                "resolved_question": question,
            }
        )

        return Answer(
            text=result.get("answer_text", ""),
            status=AnswerStatus(result.get("status") or AnswerStatus.OK.value),
            intents=[result.get("intent_key")] if result.get("intent_key") else [],
            citations=[Citation(**c) for c in meta.get("citations", [])],
            caveats=result.get("caveats", []),
            degraded=bool(meta.get("degraded", False)),
            meta=meta,
        )

    # ---------------- 缓存辅助（失败即忽略） ----------------
    @staticmethod
    def _key(question: str) -> str:
        from contexts.medical_qa.infrastructure.memory_cache import cache_key

        return cache_key(question)

    def _cache_get(self, key: str):
        if self.cache is None:
            return None
        try:
            return self.cache.get(key)
        except Exception as exc:
            logger.warning("缓存读取失败（忽略）: %s", exc)
            return None

    def _cache_set(self, key: str, payload: dict) -> None:
        if self.cache is None:
            return
        try:
            self.cache.set(key, payload)
        except Exception as exc:
            logger.warning("缓存写入失败（忽略）: %s", exc)

    @staticmethod
    def _encode(answer: Answer) -> dict:
        return {
            "text": answer.text,
            "status": answer.status.value,
            "intents": answer.intents,
            "citations": [c.as_dict() for c in answer.citations],
            "caveats": answer.caveats,
            "degraded": answer.degraded,
            "meta": {k: v for k, v in answer.meta.items() if k != "steps"},
        }

    @staticmethod
    def _decode(payload: dict) -> Answer:
        return Answer(
            text=payload.get("text", ""),
            status=AnswerStatus(payload.get("status", AnswerStatus.OK.value)),
            intents=list(payload.get("intents", [])),
            citations=[Citation(**c) for c in payload.get("citations", [])],
            caveats=list(payload.get("caveats", [])),
            degraded=bool(payload.get("degraded", False)),
            meta=dict(payload.get("meta", {})),
        )

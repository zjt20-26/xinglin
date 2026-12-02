"""证据构建：图谱事实 + 文献检索 + RRF 融合。

对应需求：
- FR-022 多来源信息辅助回答；
- FR-025 多次信息查询（先定位实体，再查资料）；
- 12.1/12.2/12.6 图谱不可用或空结果时改用文献，且不伪造结果。
"""
from __future__ import annotations

from typing import Optional, Sequence

from contexts.medical_qa.domain.differential import (
    DEFAULT_TOP_N,
    MIN_CLUSTER_SIZE,
    Candidate,
    SymptomLexicon,
    compact,
    mask_disease_mentions,
    rank_candidates,
    uncovered_terms,
)
from contexts.medical_qa.domain.entities import Evidence, LiteratureChunk, RelatedItem
from contexts.medical_qa.domain.intents import Direction, Intent
from contexts.medical_qa.domain.repositories import HealthGraphRepository, LiteratureRepository
from contexts.medical_qa.domain.services import RRFFuser
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import DependencyUnavailableError, RetrievalError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)


class EntityResolver:
    """把问题里的词锚定到图谱实体（FR-002）。"""

    def __init__(self, graph: HealthGraphRepository) -> None:
        self._graph = graph

    def resolve(self, raw_name: str, expected: Optional[EntityType] = None) -> Optional[RelatedItem]:
        raw_name = (raw_name or "").strip()
        if not raw_name:
            return None

        try:
            candidates = self._graph.find_entities_by_keyword(raw_name, expected, limit=5)
            if not candidates and expected is not None:
                # 期望类型没命中，放宽到全类型再试一次（用户可能把症状当成了状态名）
                candidates = self._graph.find_entities_by_keyword(raw_name, None, limit=5)
        except (RetrievalError, DependencyUnavailableError) as exc:
            # 图谱不可用时不影响提问流程，后续会走文献/兜底（12.1）
            logger.warning("实体解析失败，跳过图谱锚定: %s", exc)
            return None

        if not candidates:
            return None
        return candidates[0]


class EvidenceBuilder:
    """按问题类型组装证据。"""

    def __init__(
        self,
        graph: HealthGraphRepository,
        literature: LiteratureRepository,
        settings: Optional[Settings] = None,
        fuser: Optional[RRFFuser] = None,
    ) -> None:
        self._graph = graph
        self._literature = literature
        self._settings = settings or get_settings()
        self._fuser = fuser or RRFFuser()
        self.resolver = EntityResolver(graph)
        #: 症状词表缓存（约 6000 条症状名派生），用于从自由文本中识别症状
        self._symptom_lexicon: Optional[SymptomLexicon] = None
        #: 疾病名表缓存（约 8800 条），用于在症状匹配前遮蔽疾病名
        self._disease_names: Optional[list[str]] = None

    # ---------------- 图谱 ----------------
    def build_fixed(self, intent: Intent, subject: str, question: str = "") -> Evidence:
        """固定类型问题：以图谱事实为准，文献兜底。"""
        evidence = Evidence(subject=subject)
        graph_ok = True

        try:
            if intent.direction is Direction.PROPERTY:
                profile = self._graph.get_profile(subject, intent.subject_type)
                if profile:
                    evidence.properties = {
                        k: v for k, v in profile.properties.items() if k in intent.properties
                    }
            else:
                evidence.items = self._graph.get_related(
                    intent, subject, limit=self._settings.graph_max_items
                )
        except (RetrievalError, DependencyUnavailableError) as exc:
            logger.warning("图谱查询失败，转文献兜底: %s", exc)
            graph_ok = False

        if evidence.is_empty():
            # 图谱无结果 / 不可用 → 文献兜底（12.1、12.6）
            queries = [q for q in (question, subject, f"{subject}{intent.relation_label}") if q]
            evidence.literature = self.search_literature_multi(
                queries, top_k=self._settings.retrieval_top_k
            )
            if not graph_ok:
                evidence.literature = evidence.literature  # 保持降级语义，由上层标记
        return evidence

    # ---------------- 症状群 → 候选病 ----------------
    def symptom_lexicon(self) -> Optional[SymptomLexicon]:
        """图谱症状词表（进程内缓存；图谱不可用时返回 None，不影响主流程）。"""
        if self._symptom_lexicon is None:
            loader = getattr(self._graph, "list_entity_names", None)
            if loader is None:
                return None
            try:
                names = loader(EntityType.SYMPTOM)
            except (RetrievalError, DependencyUnavailableError) as exc:
                logger.warning("症状词典加载失败: %s", exc)
                return None
            except Exception as exc:  # 保持节点不抛异常的原则
                logger.warning("症状词典加载异常: %s", exc)
                return None
            if names:
                self._symptom_lexicon = SymptomLexicon(names)
        return self._symptom_lexicon

    def disease_names(self) -> list[str]:
        """疾病名表（用于遮蔽，避免把"糖尿"当成症状）；按长度降序，进程内缓存。"""
        if self._disease_names is None:
            loader = getattr(self._graph, "list_entity_names", None)
            if loader is None:
                return []
            try:
                names = loader(EntityType.DISEASE)
            except Exception as exc:
                logger.warning("疾病名表加载失败: %s", exc)
                return []
            if names:
                self._disease_names = sorted(
                    {n for n in names if len(compact(n)) >= 2}, key=len, reverse=True
                )
        return self._disease_names or []

    def match_symptoms(self, question: str) -> list[str]:
        """从自由文本中识别症状词（症状群识别入口）。

        先按症状词表匹配；只有凑够症状群阀值时，才额外做一次"疾病名遮蔽"再匹配，
        避免「糖尿病合并高血压…」这类问题因为「糖尿」「血压」片段被误判成症状群。
        """
        lexicon = self.symptom_lexicon()
        if lexicon is None:
            return []

        terms = lexicon.match(question)
        if len(terms) < MIN_CLUSTER_SIZE:
            return terms

        # 只遮蔽"不是症状词"的疾病名：图谱里"咳嗽""发热"既是病名也是症状，
        # 病人说这些词时按症状理解更合理。
        mask_names = [n for n in self.disease_names() if not lexicon.knows(n)]
        masked = mask_disease_mentions(question, terms, mask_names)
        if not masked:
            return terms
        return lexicon.match(masked)

    def build_differential(
        self, symptoms: Sequence[str], top_n: int = DEFAULT_TOP_N
    ) -> tuple[Evidence, list[Candidate], list[str]]:
        """症状群 → 候选亚健康状态（图谱共现，不走向量检索）。

        向量库是 26 篇研究论文，不含"症状—疾病"对照，参与排序只会引入噪声，
        因此本路径只用结构化图谱，证据来源也如实标注为图谱。

        返回 ``(证据, 候选, 未被图谱覆盖的症状词)``。
        """
        terms = [s for s in dict.fromkeys(symptoms) if s]
        evidence = Evidence(subject="、".join(terms))
        if len(terms) < MIN_CLUSTER_SIZE:
            return evidence, [], []

        lexicon = self.symptom_lexicon()
        finder = getattr(self._graph, "find_disease_by_symptoms", None)
        if lexicon is None or finder is None:
            return evidence, [], terms

        try:
            overlaps = finder(lexicon.patterns_for(terms))
        except (RetrievalError, DependencyUnavailableError) as exc:
            logger.warning("症状群反查失败: %s", exc)
            return evidence, [], terms
        except Exception as exc:
            logger.warning("症状群反查异常: %s", exc)
            return evidence, [], terms

        candidates = rank_candidates(overlaps, terms, lexicon=lexicon, top_n=top_n)
        uncovered = uncovered_terms(overlaps, terms, lexicon)
        for c in candidates:
            evidence.items.append(
                RelatedItem(
                    name=c.disease,
                    type=EntityType.DISEASE,
                    relation="has_symptom",
                    relation_label="可能相关",
                    extra={
                        "matched": list(c.matched),
                        "confidence": c.confidence,
                        "coverage": c.coverage,
                        "total": c.total_symptoms,
                    },
                )
            )
        return evidence, candidates, uncovered

    # ---------------- 文献 ----------------
    def search_literature_multi(
        self, queries: Sequence[str], top_k: Optional[int] = None, per_query_k: Optional[int] = None
    ) -> list[LiteratureChunk]:
        """多查询检索 + RRF 融合（单查询时退化为直接检索）。"""
        top_k = top_k or self._settings.retrieval_top_k
        per_query_k = per_query_k or max(top_k, 5)

        cleaned = [q.strip() for q in queries if q and q.strip()]
        if not cleaned:
            return []

        rankings: list[list[str]] = []
        store: dict[str, LiteratureChunk] = {}
        threshold = self._settings.retrieval_min_score
        for query in cleaned[:3]:
            try:
                hits = self._literature.search(query, top_k=per_query_k, score_threshold=threshold)
            except (RetrievalError, DependencyUnavailableError) as exc:
                logger.warning("文献检索失败（跳过该查询）: %s", exc)
                continue
            rankings.append([h.chunk_id for h in hits])
            for h in hits:
                store.setdefault(h.chunk_id, h)

        if not rankings or not store:
            # 全部低于相似度阈值 → 视为"没有相关资料"，交由上层如实告知（12.6 / ACC-020）
            return []
        if len(rankings) == 1:
            return list(store.values())[:top_k]

        fused = self._fuser.fuse(rankings)
        return [store[cid] for cid, _ in fused[:top_k] if cid in store]

    # ---------------- 开放式 ----------------
    def build_open(
        self,
        question: str,
        extra_queries: Sequence[str] = (),
        subject: Optional[str] = None,
        include_graph: bool = True,
        top_k: Optional[int] = None,
    ) -> Evidence:
        """开放式问题：文献为主，命中实体时补充图谱结构化事实。"""
        evidence = Evidence(subject=subject)

        queries = [question, *extra_queries]
        if subject:
            queries.append(f"{subject} 注意事项 临床表现")
        evidence.literature = self.search_literature_multi(queries, top_k=top_k)

        if include_graph and subject:
            try:
                profile = self._graph.get_profile(subject, EntityType.DISEASE)
                if profile:
                    evidence.properties = dict(profile.properties)
                    symptoms = self._graph.get_related(
                        self._intent("disease_symptom"), subject, limit=8
                    )
                    evidence.items.extend(symptoms)
            except (RetrievalError, DependencyUnavailableError) as exc:
                logger.warning("开放问答补充图谱失败: %s", exc)

        return evidence

    @staticmethod
    def _intent(key: str) -> Intent:
        from contexts.medical_qa.domain.intents import get_intent

        intent = get_intent(key)
        assert intent is not None, f"未注册意图: {key}"
        return intent

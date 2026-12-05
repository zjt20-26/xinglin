"""证据构建：图谱事实 + 文献检索 + RRF 融合。

对应需求：
- FR-022 多来源信息辅助回答；
- FR-025 多次信息查询（先定位实体，再查资料）；
- 12.1/12.2/12.6 图谱不可用或空结果时改用文献，且不伪造结果。
"""
from __future__ import annotations

import time
from typing import Optional, Sequence

from contexts.medical_qa.application.services.recall import (
    LaneTask,
    execute_lanes,
    trace_of,
)
from contexts.medical_qa.domain.aliases import entity_variants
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
from contexts.medical_qa.domain.recall import RecallRoute, RecallTrace
from contexts.medical_qa.domain.repositories import HealthGraphRepository, LiteratureRepository
from contexts.medical_qa.domain.services import RRFFuser
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import DependencyUnavailableError, RetrievalError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)


class EntityResolver:
    """把问题里的词锚定到图谱实体（FR-002）。

    D5 术语归一：先按别名/形态变体逐个尝试（``2 型糖尿病``→``糖尿病``、``慢阻肺``→
    ``慢性阻塞性肺疾病``、``二甲双胍``↔``盐酸二甲双胍片``），都不中才放弃。
    图谱查询本身是 CONTAINS 匹配，简称不是标准名子串时就会落空，这正是此前的「未涵盖」来源。
    """

    def __init__(self, graph: HealthGraphRepository) -> None:
        self._graph = graph

    def resolve(self, raw_name: str, expected: Optional[EntityType] = None) -> Optional[RelatedItem]:
        for candidate in entity_variants(raw_name):
            hit = self._lookup(candidate, expected)
            if hit is not None:
                if candidate != raw_name.strip():
                    logger.info("术语归一：%s → %s", raw_name, hit.name)
                return hit
        return None

    def _lookup(self, name: str, expected: Optional[EntityType]) -> Optional[RelatedItem]:
        try:
            candidates = self._graph.find_entities_by_keyword(name, expected, limit=5)
            if not candidates and expected is not None:
                # 期望类型没命中，放宽到全类型再试一次（用户可能把症状当成了状态名）
                candidates = self._graph.find_entities_by_keyword(name, None, limit=5)
        except (RetrievalError, DependencyUnavailableError) as exc:
            # 图谱不可用时不影响提问流程，后续会走文献/兜底（12.1）
            logger.warning("实体解析失败，跳过图谱锚定: %s", exc)
            return None

        return candidates[0] if candidates else None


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
        """固定类型问题：**图谱事实 + 文献背景并行召回**。

        改造前是「图谱优先、空了才查文献」的级联，等于固定类问题只有单路召回：
        图谱命中 3 个症状时回答就只有 3 个词，没有任何解释性材料；
        图谱为空才想起文献，又让文献独自撑起整题（此时最容易答不上来）。

        现在两路同时发（见 ``application/services/recall.execute_lanes``）：
        - **图谱路**：权威事实（关系列表 / 节点属性），决定"是什么"；
        - **文献路**：向量 + 词法两路再 RRF 融合，补充机制解释与背景，决定"为什么"。

        合并策略是**分层而非平权**：图谱命中时文献只作 ``literature_as_support``
        （生成侧以图谱为主、文献为辅）；图谱为空时文献自动成为主要依据，
        这正是原有的"文献兜底"语义，只是不再需要等图谱先失败。
        """
        evidence = Evidence(subject=subject)

        # ---- 两路共用的查询词：原问题 > 主体 > 主体+关系名 ----
        # 去重是必要的：问「感冒有哪些症状」时原问题与主体往往高度重叠，
        # 重复查询既浪费一次向量化，又会让同一片段在 RRF 里被重复计票。
        queries: list[str] = []
        for raw in (question, subject, self._relation_query(subject, intent)):
            text = (raw or "").strip()
            if text and text not in queries:
                queries.append(text)

        # ---- 路 1：图谱（关系或属性）----
        if intent.direction is Direction.PROPERTY:
            graph_route = RecallRoute.GRAPH_PROPERTY
            graph_query = f"{subject}·{'+'.join(intent.properties) or intent.key}"

            def graph_call():
                return self._graph.get_profile(subject, intent.subject_type)

            graph_detail = "节点属性"
        else:
            graph_route = RecallRoute.GRAPH_RELATION
            graph_query = f"{subject} -[{intent.relation or intent.key}]->"
            rels = "|".join(intent.all_relations or ((intent.relation,) if intent.relation else ()))

            def graph_call():
                return self._graph.get_related(
                    intent, subject, limit=self._settings.graph_max_items
                )

            graph_detail = f"关系 {rels}" if rels else "关系查询"

        # ---- 路 2：文献（内部自带向量 + 词法两条 lane，故 record=False 避免重复计数）----
        lit_trace = RecallTrace()

        def literature_call():
            return self.search_literature_multi(
                queries,
                top_k=self._settings.retrieval_top_k,
                trace=lit_trace,
                anchors=(subject,) if subject else (),
            )

        results = execute_lanes(
            [
                LaneTask(graph_route, graph_query, graph_call, detail=graph_detail),
                LaneTask(
                    RecallRoute.LITERATURE_VECTOR,
                    " | ".join(queries),
                    literature_call,
                    detail="向量+词法 RRF",
                    record=False,      # 轨迹由 lit_trace 内部逐路记录
                    trace=lit_trace,
                ),
            ]
        )
        graph_result, literature_result = results[0], results[1]

        # ---- 合并：图谱是事实，文献是背景 ----
        if intent.direction is Direction.PROPERTY:
            profiles = [p for p in graph_result.hits if p is not None]
            if profiles:
                profile = profiles[0]
                evidence.properties = {
                    k: v for k, v in profile.properties.items() if k in intent.properties
                }
        else:
            evidence.items = list(graph_result.hits)

        evidence.literature = list(literature_result.hits)[: self._settings.retrieval_top_k]
        evidence.literature_as_support = bool(evidence.items or evidence.properties)
        evidence.recall = trace_of(results)
        # 图谱按"节点条数"记账：属性型算 1 条（一个属性块），关系型算实际项数
        evidence.recall.mark_final(
            "图谱", len(evidence.items) if evidence.items else (1 if evidence.properties else 0)
        )

        if not graph_result.ok:
            # 图谱失败但文献有结果：属于降级，但仍如实给出可用材料（12.1）
            logger.info(
                "图谱路失败，已由文献补位: 主体=%s 文献=%d 条",
                subject,
                len(evidence.literature),
            )
        return evidence

    @staticmethod
    def _relation_query(subject: str, intent: Intent) -> str:
        """构造"主体+关系名"的补充查询（如「感冒 症状」）。"""
        label = intent.relation_label
        return f"{subject}{label}" if subject and label else ""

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
        trace = RecallTrace()
        evidence.recall = trace
        if len(terms) < MIN_CLUSTER_SIZE:
            return evidence, [], []
        lexicon = self.symptom_lexicon()
        finder = getattr(self._graph, "find_disease_by_symptoms", None)
        if lexicon is None or finder is None:
            return evidence, [], terms

        started = time.perf_counter()
        try:
            overlaps = finder(lexicon.patterns_for(terms))
        except (RetrievalError, DependencyUnavailableError) as exc:
            logger.warning("症状群反查失败: %s", exc)
            trace.record(
                RecallRoute.GRAPH_SYMPTOM,
                "、".join(terms),
                0,
                (time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}"[:150],
            )
            return evidence, [], terms
        except Exception as exc:
            logger.warning("症状群反查异常: %s", exc)
            trace.record(
                RecallRoute.GRAPH_SYMPTOM,
                "、".join(terms),
                0,
                (time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}"[:150],
            )
            return evidence, [], terms

        candidates = rank_candidates(overlaps, terms, lexicon=lexicon, top_n=top_n)
        uncovered = uncovered_terms(overlaps, terms, lexicon)
        # 症状共现是结构化反查：命中数是"拥有这些症状的疾病"条数
        trace.record(
            RecallRoute.GRAPH_SYMPTOM,
            "、".join(terms),
            len(overlaps),
            (time.perf_counter() - started) * 1000,
            detail=f"候选 {len(candidates)} · 未覆盖 {len(uncovered)}",
        )
        # 展示口径用"最终候选数"而不是原始共现数（200 条共现对用户没有意义）
        trace.mark_final(RecallRoute.GRAPH_SYMPTOM.group, len(candidates))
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
    def _keyword_searcher(self):
        """取仓储的关键词检索能力（可选能力，缺失时只用向量检索）。"""
        if not getattr(self._settings, "retrieval_keyword_enabled", True):
            return None
        fn = getattr(self._literature, "keyword_search", None)
        return fn if callable(fn) else None

    def search_literature_multi(
        self,
        queries: Sequence[str],
        top_k: Optional[int] = None,
        per_query_k: Optional[int] = None,
        trace: Optional[RecallTrace] = None,
        anchors: Sequence[str] = (),
    ) -> list[LiteratureChunk]:
        """混合检索：向量 + 关键词（BM25），多查询 RRF 融合。

        - 向量路保留原有相似度阈值（`RETRIEVAL_MIN_SCORE`），保证"没有就说没有"；
        - 关键词路按**查询词 IDF 覆盖率**过滤，专有名词（药名、检查名）能补回向量漏召；
        - 两条路各自成为一路 ranking，交给 RRFFuser 融合，不再手工加权；
        - ``anchors``（问题主体/实体名）传入时做**实体一致性校验**（D7）：片段里没出现主体名
          就丢弃——向量相似度挡不住"看起来像"的无关论文，这条规则便宜且有效。

        ``trace`` 传入时，会为"每个查询 × 每条路"各记一条 lane（含耗时与命中数），
        这是"召回可解释"的数据来源；不传则完全是原行为，不影响既有调用方。
        """
        top_k = top_k or self._settings.retrieval_top_k
        per_query_k = per_query_k or max(top_k, 5)

        cleaned = [q.strip() for q in queries if q and q.strip()]
        if not cleaned:
            return []

        rankings: list[list[str]] = []
        store: dict[str, LiteratureChunk] = {}
        threshold = self._settings.retrieval_min_score
        keyword = self._keyword_searcher()
        coverage = getattr(self._settings, "retrieval_keyword_min_coverage", 0.5)
        #: 本函数内部的轨迹。先记在局部，拿到融合后的最终结果再合并给调用方，
        #: 这样才能把"每条路各命中 5 条（多查询累加）"和"去重后共 5 条"区分开。
        local_trace = RecallTrace()

        def record(
            route: RecallRoute,
            query: str,
            hits: list[LiteratureChunk],
            started: float,
            error: str = "",
            detail: str = "",
        ) -> None:
            """记一条召回 lane（不传 trace 时也需要记，因为要算 final）。"""
            local_trace.record(
                route=route,
                query=query,
                hits=len(hits),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=error,
                detail=detail,
            )

        for query in cleaned[:3]:
            # ---- 路 A：向量检索 ----
            started = time.perf_counter()
            vector_error = ""
            try:
                hits = self._literature.search(
                    query, top_k=per_query_k, score_threshold=threshold
                )
            except Exception as exc:
                # 单路失败不放弃：词法路仍可能命中，且上层会如实标注降级。
                # 这里刻意捕获宽泛异常——向量化、Milvus 客户端、lite 文件锁
                # 抛出的异常类型并不统一，任何一种都不该让整次问答失败（12.5）。
                logger.warning("向量检索失败（跳过该查询）: %s", exc)
                hits = []
                vector_error = f"{type(exc).__name__}: {exc}"[:150]
            record(
                RecallRoute.LITERATURE_VECTOR,
                query,
                hits,
                started,
                error=vector_error,
                detail=f"阈值 {threshold}",
            )
            if hits:
                rankings.append([h.chunk_id for h in hits])
                for h in hits:
                    store.setdefault(h.chunk_id, h)

            if keyword is None:
                continue

            # ---- 路 B：BM25 词法检索 ----
            started = time.perf_counter()
            keyword_error = ""
            try:
                lex_hits = keyword(query, top_k=per_query_k, min_coverage=coverage)
            except (RetrievalError, DependencyUnavailableError) as exc:
                logger.warning("关键词检索失败（跳过该查询）: %s", exc)
                lex_hits = []
                keyword_error = f"{type(exc).__name__}: {exc}"[:150]
            except Exception as exc:  # 词法是增强项，任何异常都不应打断问答
                logger.warning("关键词检索异常（跳过该查询）: %s", exc)
                lex_hits = []
                keyword_error = f"{type(exc).__name__}: {exc}"[:150]
            record(
                RecallRoute.LITERATURE_KEYWORD,
                query,
                lex_hits,
                started,
                error=keyword_error,
                detail=f"覆盖率≥{coverage}",
            )
            if lex_hits:
                rankings.append([h.chunk_id for h in lex_hits])
                for h in lex_hits:
                    store.setdefault(h.chunk_id, h)

        if not rankings or not store:
            # 两路都没有命中 → 视为"没有相关资料"，交由上层如实告知（12.6 / ACC-020）
            result: list[LiteratureChunk] = []
        elif len(rankings) == 1:
            # 只有一路有结果时不必融合，但必须按**该路自己的排序**返回。
            # （曾直接返回 store.values()，那是插入顺序，不是相关性顺序。）
            result = [store[cid] for cid in rankings[0][:top_k] if cid in store]
        else:
            fused = self._fuser.fuse(rankings)
            result = [store[cid] for cid, _ in fused[:top_k] if cid in store]

        # D7：实体一致性校验要在"记账"之前，否则召回明细里会留着已被丢弃的片段
        result = self._keep_consistent(result, anchors)

        if trace is not None:
            # 文献按"融合后的去重条数"记账（多查询不该把同一片段算多次）
            local_trace.mark_final(RecallRoute.LITERATURE_VECTOR.group, len(result))
            trace.merge(local_trace)
        return result

    def _keep_consistent(
        self, chunks: Sequence[LiteratureChunk], anchors: Sequence[str]
    ) -> list[LiteratureChunk]:
        """D7 实体一致性校验：片段里必须出现问题主体（或其别名/形态变体）。

        典型的污染是「痛风用药」召回到「迷走神经刺激在脑卒中后上肢运动障碍的研究」——
        向量相似度不低，但和问题毫无关系，生成侧还会照实转述。
        主体名一次都没出现的片段直接丢弃，宁可这一路答不上来，也不给无关论文当依据。
        """
        chunks = list(chunks)
        if not chunks or not anchors:
            return chunks
        if not getattr(self._settings, "retrieval_entity_check", True):
            return chunks

        terms: list[str] = []
        for anchor in anchors:
            for term in entity_variants(anchor, limit=3):
                if len(term) >= 2 and term not in terms:
                    terms.append(term)
        if not terms:
            return chunks

        kept = [c for c in chunks if any(t in (c.content or "") for t in terms)]
        if len(kept) != len(chunks):
            logger.info(
                "实体一致性校验：丢弃 %d/%d 条主体不一致的片段（主体=%s）",
                len(chunks) - len(kept),
                len(chunks),
                "、".join(anchors),
            )
        return kept

    # ---------------- 开放式 ----------------
    def build_open(
        self,
        question: str,
        extra_queries: Sequence[str] = (),
        subject: Optional[str] = None,
        include_graph: bool = True,
        top_k: Optional[int] = None,
    ) -> Evidence:
        """开放式问题：文献为主（向量+词法两路 RRF），命中实体时补充图谱结构化事实。"""
        evidence = Evidence(subject=subject)
        trace = RecallTrace()
        evidence.recall = trace

        queries = [question, *extra_queries]
        if subject:
            queries.append(f"{subject} 注意事项 临床表现")
        evidence.literature = self.search_literature_multi(
            queries,
            top_k=top_k,
            trace=trace,
            anchors=(subject,) if subject else (),
        )

        # 「孤证不定案」：没有实体锚点时，单条弱相关片段不足以支撑回答。
        # 典型场景：问"完全不存在的XX有什么症状"，向量检索因"症状"二字命中一篇论文，
        # 若直接交给生成侧，就会产出一段看似有依据、实则与问题无关的回答。
        # 两条以上视为相互印证，不做限制。
        if not subject and len(evidence.literature) == 1:
            only = evidence.literature[0]
            if only.score < self._settings.retrieval_single_hit_min_score:
                logger.info(
                    "无实体锚点且仅 1 条弱相关文献（score=%.3f < %.2f），按无依据处理",
                    only.score,
                    self._settings.retrieval_single_hit_min_score,
                )
                evidence.literature = []
                trace.mark_final(RecallRoute.LITERATURE_VECTOR.group, 0)

        if include_graph and subject:
            started = time.perf_counter()
            try:
                profile = self._graph.get_profile(subject, EntityType.DISEASE)
                if profile:
                    evidence.properties = dict(profile.properties)
                    symptoms = self._graph.get_related(
                        self._intent("disease_symptom"), subject, limit=8
                    )
                    evidence.items.extend(symptoms)
                trace.record(
                    RecallRoute.GRAPH_PROPERTY,
                    subject,
                    1 if profile else 0,
                    (time.perf_counter() - started) * 1000,
                    detail="开放问答补充实体属性",
                )
                trace.mark_final(
                    RecallRoute.GRAPH_PROPERTY.group,
                    len(evidence.items) if evidence.items else (1 if evidence.properties else 0),
                )
            except (RetrievalError, DependencyUnavailableError) as exc:
                logger.warning("开放问答补充图谱失败: %s", exc)
                trace.record(
                    RecallRoute.GRAPH_PROPERTY,
                    subject,
                    0,
                    (time.perf_counter() - started) * 1000,
                    error=f"{type(exc).__name__}: {exc}"[:150],
                )

        return evidence

    @staticmethod
    def _intent(key: str) -> Intent:
        from contexts.medical_qa.domain.intents import get_intent

        intent = get_intent(key)
        assert intent is not None, f"未注册意图: {key}"
        return intent

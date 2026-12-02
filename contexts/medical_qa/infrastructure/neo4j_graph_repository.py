"""Neo4j 图谱仓储实现。

安全约束（13.1/13.2）：
- 标签、关系类型只能来自 ``Intent`` 白名单（不是用户输入），并做了枚举校验；
- 所有实体名走 Cypher 参数绑定，杜绝注入；
- 只使用 MATCH / RETURN，绝不出现 CREATE/DELETE/SET，保证只读（ACC-029）。
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

from contexts.medical_qa.domain.entities import EntityProfile, RelatedItem, SymptomOverlap
from contexts.medical_qa.domain.intents import RELATION_LABELS, Direction, Intent
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import RetrievalError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

#: 实体标签白名单
_ALLOWED_LABELS = {e.value for e in EntityType}
#: 关系类型白名单
_ALLOWED_RELATIONS = set(RELATION_LABELS.keys())


class Neo4jGraphRepository:
    """结构化健康知识读取端口实现。"""

    def __init__(self, settings: Optional[Settings] = None, driver=None) -> None:
        self._settings = settings or get_settings()
        self._driver = driver or GraphDatabase.driver(
            self._settings.neo4j_uri,
            auth=(self._settings.neo4j_user, self._settings.neo4j_password),
            connection_timeout=5,
            max_connection_lifetime=600,
        )
        #: 实体名称词典缓存（症状名约 6000 条，进程内复用；仅缓存非空结果）
        self._name_cache: dict[str, list[str]] = {}

    # ---------------- 生命周期 ----------------
    def close(self) -> None:
        try:
            self._driver.close()
        except Exception:  # pragma: no cover - 关闭失败不影响主流程
            pass

    def health(self) -> bool:
        try:
            self._driver.verify_connectivity()
            return True
        except Exception as exc:
            logger.warning("Neo4j 健康检查失败: %s", exc)
            return False

    def _session(self):
        return self._driver.session(database=self._settings.neo4j_database)

    # ---------------- 查询 ----------------
    def find_entities_by_keyword(
        self, keyword: str, entity_type: Optional[EntityType] = None, limit: int = 10
    ) -> list[RelatedItem]:
        """名称模糊匹配（精确 > 前缀 > 包含），用于把问题里的词锚定到图谱实体。"""
        keyword = (keyword or "").strip()
        if not keyword:
            return []

        labels = [entity_type.value] if entity_type else sorted(_ALLOWED_LABELS)
        results: list[RelatedItem] = []
        cypher_tpl = (
            "MATCH (n:{label}) WHERE n.name CONTAINS $kw "
            "RETURN n.name AS name, "
            "CASE WHEN n.name = $kw THEN 0 WHEN n.name STARTS WITH $kw THEN 1 ELSE 2 END AS rank "
            "ORDER BY rank, size(n.name) ASC LIMIT $lim"
        )
        try:
            with self._session() as session:
                for label in labels:
                    if label not in _ALLOWED_LABELS:
                        continue
                    rows = session.run(cypher_tpl.format(label=label), kw=keyword, lim=limit)
                    for row in rows:
                        results.append(RelatedItem(name=row["name"], type=EntityType(label)))
        except (ServiceUnavailable, Neo4jError) as exc:
            raise RetrievalError(f"图谱实体查询失败: {exc}") from exc

        # 精确命中优先，其次短名优先
        results.sort(key=lambda r: (0 if r.name == keyword else 1, len(r.name)))
        return results[:limit]

    def get_profile(self, name: str, entity_type: EntityType) -> Optional[EntityProfile]:
        label = self._require_label(entity_type)
        cypher = (
            f"MATCH (n:{label} {{name: $name}}) "
            "RETURN n.desc AS desc, n.cause AS cause, n.prevent AS prevent, "
            "n.easy_get AS easy_get, n.cure_lasttime AS cure_lasttime, "
            "n.cure_way AS cure_way, n.cure_prob AS cure_prob, "
            "n.cure_department AS cure_department"
        )
        try:
            with self._session() as session:
                row = session.run(cypher, name=name).single()
        except (ServiceUnavailable, Neo4jError) as exc:
            raise RetrievalError(f"图谱属性查询失败: {exc}") from exc

        if not row:
            return None
        props: dict[str, str] = {}
        for key in ("desc", "cause", "prevent", "easy_get", "cure_lasttime", "cure_way", "cure_prob", "cure_department"):
            value = row.get(key)
            if isinstance(value, list):
                value = "、".join(str(v) for v in value)
            if value:
                props[key] = str(value).strip()
        return EntityProfile(name=name, type=entity_type, properties=props)

    def get_related(self, intent: Intent, subject: str, limit: int = 20) -> list[RelatedItem]:
        """按意图取关联实体，方向由 Intent 决定。

        支持「一义多关系」：如宜吃/推荐既要 `do_eat`（食材）也要 `recommand_eat`（推荐食谱），
        用 Cypher 的 `[r:A|B]` 做并集，并用 ``type(r)`` 回填每条结果的实际关系名，
        保证回答里的「宜吃/推荐食谱」标注不串味。
        """
        if intent.direction is Direction.PROPERTY or not intent.relation:
            return []

        subj_label = self._require_label(intent.subject_type)
        tgt_label = self._require_label(intent.target_type)
        relations = [self._require_relation(r) for r in intent.all_relations]
        rel_expr = "|".join(relations)

        if intent.direction is Direction.OUT:
            cypher = (
                f"MATCH (s:{subj_label} {{name: $name}})-[r:{rel_expr}]->(t:{tgt_label}) "
                "RETURN DISTINCT t.name AS name, type(r) AS rel LIMIT $lim"
            )
        else:
            cypher = (
                f"MATCH (t:{tgt_label})-[r:{rel_expr}]->(s:{subj_label} {{name: $name}}) "
                "RETURN DISTINCT t.name AS name, type(r) AS rel LIMIT $lim"
            )

        try:
            with self._session() as session:
                rows = list(session.run(cypher, name=subject, lim=int(limit)))
        except (ServiceUnavailable, Neo4jError) as exc:
            raise RetrievalError(f"图谱关系查询失败: {exc}") from exc

        items: list[RelatedItem] = []
        seen: set[str] = set()
        for row in rows:
            name = row["name"]
            if name in seen:  # 同一实体命中多条关系时只保留首条
                continue
            seen.add(name)
            rel = row.get("rel") or relations[0]
            items.append(
                RelatedItem(
                    name=name,
                    type=intent.target_type,
                    relation=rel,
                    relation_label=RELATION_LABELS.get(rel, ""),
                )
            )
        return items

    def get_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        try:
            with self._session() as session:
                for label in sorted(_ALLOWED_LABELS):
                    row = session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()
                    counts[label] = int(row["c"]) if row else 0
        except (ServiceUnavailable, Neo4jError) as exc:
            raise RetrievalError(f"图谱统计失败: {exc}") from exc
        return counts

    def list_entity_names(self, entity_type: EntityType, limit: int = 10000) -> list[str]:
        """列出某类实体名称，进程内缓存（症状词典用于症状群识别）。"""
        label = self._require_label(entity_type)
        cached = self._name_cache.get(label)
        if cached is not None:
            return cached

        cypher = (
            f"MATCH (n:{label}) WHERE n.name IS NOT NULL "
            "RETURN n.name AS name LIMIT $lim"
        )
        try:
            with self._session() as session:
                rows = list(session.run(cypher, lim=int(limit)))
        except (ServiceUnavailable, Neo4jError) as exc:
            raise RetrievalError(f"实体名称查询失败: {exc}") from exc

        names = [str(r["name"]) for r in rows if r.get("name")]
        if names:
            self._name_cache[label] = names
        return names

    def find_disease_by_symptoms(
        self, symptom_names: Sequence[str], limit: int = 200
    ) -> list[SymptomOverlap]:
        """反查同时包含给定症状的亚健康状态（仅 MATCH，参数绑定）。

        ``symptom_names`` 传入的是**匹配串**（症状词及其同义词），用 CONTAINS 匹配节点名，
        因为图谱症状名多为组合式（"发热伴寒战"），"发热"本身没有同名节点。

        先用匹配串筛选并取命中最多的前 ``limit`` 个候选，再回表统计每个候选的症状总数，
        供领域层按吻合率/特异度排序，避免对全库 8808 个疾病展开。
        """
        patterns = [n.strip() for n in dict.fromkeys(symptom_names or []) if (n or "").strip()]
        if not patterns:
            return []
        patterns = patterns[:20]

        cypher = (
            "MATCH (d:Disease)-[:has_symptom]->(s:Symptom) "
            "WHERE ANY(p IN $patterns WHERE s.name CONTAINS p) "
            "WITH d, collect(DISTINCT s.name) AS matched "
            "ORDER BY size(matched) DESC LIMIT $cand "
            "MATCH (d)-[:has_symptom]->(all:Symptom) "
            "WITH d, matched, count(DISTINCT all.name) AS total "
            "RETURN d.name AS name, matched AS matched, total AS total "
            "ORDER BY size(matched) DESC, total ASC"
        )
        try:
            with self._session() as session:
                rows = list(session.run(cypher, patterns=patterns, cand=int(limit)))
        except (ServiceUnavailable, Neo4jError) as exc:
            raise RetrievalError(f"症状群反查失败: {exc}") from exc

        results: list[SymptomOverlap] = []
        seen: set[str] = set()
        for row in rows:
            name = row.get("name")
            if not name or name in seen:
                continue
            seen.add(name)
            results.append(
                SymptomOverlap(
                    disease=str(name),
                    matched=[str(m) for m in (row.get("matched") or [])],
                    total=int(row.get("total") or 0),
                )
            )
        return results

    def entity_exists(self, name: str, entity_type: EntityType) -> bool:
        label = self._require_label(entity_type)
        try:
            with self._session() as session:
                row = session.run(
                    f"MATCH (n:{label} {{name: $name}}) RETURN count(n) AS c", name=name
                ).single()
                return bool(row and row["c"])
        except (ServiceUnavailable, Neo4jError) as exc:
            raise RetrievalError(f"图谱存在性查询失败: {exc}") from exc

    # ---------------- 校验 ----------------
    @staticmethod
    def _require_label(entity_type: Optional[EntityType]) -> str:
        if entity_type is None or entity_type.value not in _ALLOWED_LABELS:
            raise RetrievalError(f"非法的实体类型: {entity_type}")
        return entity_type.value

    @staticmethod
    def _require_relation(relation: str) -> str:
        if relation not in _ALLOWED_RELATIONS:
            raise RetrievalError(f"非法的关系类型: {relation}")
        return relation

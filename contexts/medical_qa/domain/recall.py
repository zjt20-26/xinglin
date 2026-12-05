"""召回轨迹（Recall Trace）：记录"这次回答到底走了哪几路检索、每路命中多少"。

## 为什么需要这个模块

改造前，``Evidence`` 只有 ``items`` / ``properties`` / ``literature`` 三个字段，
回答只体现出"拿到了多少条材料"，看不出材料来自哪一路检索。这带来两个问题：

1. **不可解释**：咨询人员问"依据是什么"，只能看到来源列表，看不到"图谱查了但没命中"
   还是"根本没查图谱"；
2. **不可诊断**：出问题时无法判断是某一路失败（Neo4j 超时 / Milvus 报错 / BM25 索引
   未就绪），还是两路都跑了但都没召回。

因此这里把"检索路径"显式建模成一个领域值对象：它不参与排序、不影响回答，
只负责**如实记账**——哪一路、用什么查询、命中几条、耗时多少、是否失败。

## 为什么放在 domain 层

纯 dataclass + 枚举，不依赖 Neo4j / Milvus / FastAPI，可以被单元测试直接构造。
领域层需要知道"证据来自哪类检索"，这本身是业务概念（可追溯性 FR-022 / 14.8），
而不是基础设施细节。

## 与 RRF 的关系

- 图谱关系 / 属性：结果是**权威事实**，不参与 RRF 排序（不是候选集合）；
- 文献向量 / 文献词法：是**候选集合**，两者用 RRF 融合（见 ``services.RRFFuser``）；
- 症状共现：是**结构化反查**，自身带排序（见 ``differential.rank_candidates``）。

三者的"路"含义不同，所以这里只记录、不统一打分，避免把事实和候选混为一谈。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RecallRoute(str, Enum):
    """一条召回路径的标识。

    继承 ``str`` 是为了能直接 JSON 序列化（前端 / 调试接口都要用），
    同时保留枚举的类型安全。
    """

    #: 图谱关系查询：如 (感冒)-[:has_symptom]->(症状)
    GRAPH_RELATION = "graph_relation"
    #: 图谱节点属性：如 亚健康状态的 desc / cause / prevent
    GRAPH_PROPERTY = "graph_property"
    #: 图谱症状共现反查：多症状 → 同时拥有这些症状的疾病
    GRAPH_SYMPTOM = "graph_symptom"
    #: 文献向量检索（Milvus，COSINE 相似度）
    LITERATURE_VECTOR = "literature_vector"
    #: 文献词法检索（进程内 BM25，精确术语友好）
    LITERATURE_KEYWORD = "literature_keyword"

    @property
    def label(self) -> str:
        """中文名，用于界面与评估报告。"""
        return ROUTE_LABELS.get(self, self.value)

    @property
    def group(self) -> str:
        """所属大类（"图谱" / "文献"）。

        用于汇总展示：多查询会让同一路出现多条 lane，直接累加会得出
        "文献 15 条"这种比实际去重结果大的数（实际融合后只有 5 条）。
        按大类汇总时改用 ``RecallTrace.mark_final`` 记录的去重值。
        """
        return "图谱" if self.value.startswith("graph_") else "文献"


#: 路径中文名（集中维护，避免各层各写一套）
ROUTE_LABELS: dict[RecallRoute, str] = {
    RecallRoute.GRAPH_RELATION: "图谱·关系",
    RecallRoute.GRAPH_PROPERTY: "图谱·属性",
    RecallRoute.GRAPH_SYMPTOM: "图谱·症状共现",
    RecallRoute.LITERATURE_VECTOR: "文献·向量",
    RecallRoute.LITERATURE_KEYWORD: "文献·词法",
}


@dataclass(frozen=True)
class RecallLane:
    """一次具体的召回调用（一条路 + 一个查询）。

    多查询改写会产生多条同路 lane（例如 3 个改写查询 × 向量路 = 3 条），
    这是刻意保留的：能看出"哪条改写查询命中了"，便于调优。
    """

    route: RecallRoute
    #: 这一路实际使用的查询文本（图谱路是主体名）
    query: str
    #: 命中条数（失败时为 0）
    hits: int = 0
    #: 耗时（毫秒）。只用于观测，不参与任何判定
    elapsed_ms: float = 0.0
    #: 失败原因。非空表示这条路异常，但**不影响整体问答**（容错降级）
    error: str = ""
    #: 附加说明，如 "阈值 0.65" / "覆盖率 0.50"
    detail: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def hit(self) -> bool:
        return self.ok and self.hits > 0

    def as_dict(self) -> dict:
        return {
            "route": self.route.value,
            "label": self.route.label,
            "query": self.query,
            "hits": self.hits,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "error": self.error,
            "detail": self.detail,
        }


@dataclass
class RecallTrace:
    """一次问答的完整召回轨迹（按调用顺序累加）。"""

    lanes: list[RecallLane] = field(default_factory=list)
    #: 各大类的**去重后**最终条数（key 为 "图谱"/"文献"）。
    #: 由融合完成的那一层写入；缺省时退回 lane 累加（单路场景两者相同）。
    final: dict[str, int] = field(default_factory=dict)

    def add(self, lane: RecallLane) -> None:
        self.lanes.append(lane)

    def record(
        self,
        route: RecallRoute,
        query: str,
        hits: int,
        elapsed_ms: float = 0.0,
        error: str = "",
        detail: str = "",
    ) -> RecallLane:
        """便捷写法：构造并追加一条 lane。"""
        lane = RecallLane(
            route=route,
            query=query,
            hits=int(hits),
            elapsed_ms=elapsed_ms,
            error=error,
            detail=detail,
        )
        self.add(lane)
        return lane

    def merge(self, other: Optional["RecallTrace"]) -> None:
        """合并另一段轨迹（例如"首轮 + 补检索"两段分别记录后合并）。"""
        if other is None:
            return
        self.lanes.extend(other.lanes)
        for group, count in other.final.items():
            # 同一大类合并时取较大值：两段检索是"补漏"，不是相加
            self.final[group] = max(self.final.get(group, 0), int(count))

    def mark_final(self, group: str, count: int) -> None:
        """记录某个大类的去重后条数（由融合层在拿到最终结果后调用）。"""
        self.final[group] = int(count)

    # ---------------- 只读视图 ----------------
    def routes(self) -> list[RecallRoute]:
        """本次实际参与的路径（去重、保序）。"""
        return list(dict.fromkeys(lane.route for lane in self.lanes))

    def hit_routes(self) -> list[RecallRoute]:
        """真正有命中的路径。"""
        return list(dict.fromkeys(lane.route for lane in self.lanes if lane.hit))

    def failed(self) -> list[RecallLane]:
        """失败的 lane（用于告警，不用于用户提示）。"""
        return [lane for lane in self.lanes if not lane.ok]

    def hits_of(self, route: RecallRoute) -> int:
        """某一路的命中数（多查询会累加，用于 lane 明细调优）。"""
        return sum(lane.hits for lane in self.lanes if lane.route is route)

    def group_hits(self, group: str) -> int:
        """某个大类（图谱/文献）的最终条数：优先用融合后的去重值。"""
        if group in self.final:
            return self.final[group]
        return sum(self.hits_of(r) for r in self.routes() if r.group == group)

    def groups(self) -> dict[str, int]:
        """按大类汇总的结果（只含有参与的类）。"""
        order = list(dict.fromkeys(r.group for r in self.routes()))
        return {group: self.group_hits(group) for group in order}

    def summary(self) -> str:
        """一行摘要，如 ``图谱 10 · 文献 5``。

        只列有命中的大类，且文献按融合后的去重条数显示——
        否则多查询改写会让"文献 15"这种虚高的数字出现在界面上。
        """
        parts: list[str] = []
        for group, count in self.groups().items():
            if count > 0:
                parts.append(f"{group} {count}")
        return " · ".join(parts) or "未命中"

    def as_dict(self) -> dict:
        """给调试接口 / 前端用的结构。

        ``routes`` 是"参与了哪几路"，``hit_routes`` 是"哪几路有结果"——
        两者分开，才能区分"查了没命中"和"没查"。
        """
        return {
            "routes": [r.value for r in self.routes()],
            "hit_routes": [r.value for r in self.hit_routes()],
            "hits": {r.value: self.hits_of(r) for r in self.routes()},
            "groups": self.groups(),
            "summary": self.summary(),
            "lanes": [lane.as_dict() for lane in self.lanes],
            "failed": [lane.as_dict() for lane in self.failed()],
        }

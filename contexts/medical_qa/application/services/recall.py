"""多路召回的并行执行器（应用层）。

## 这一层解决什么问题

领域层只定义了"一条召回路径长什么样"（``domain/recall.py``），
具体怎么把多条路跑起来、某一路挂了怎么办，属于应用编排，放在这里。

## 设计要点（按重要性排序）

1. **并行而不是串行**：图谱（Neo4j 网络往返）与文献（向量化 + Milvus 检索 + BM25 扫描）
   互相不依赖，串行执行是白白叠加延迟。这里用线程池并发发起，
   总耗时 ≈ max(各路耗时) 而不是 sum。注意：这是 **IO 型并发**，
   向量化本身在 ``LocalEmbeddings`` 内部已有锁与批处理，不会被这里的并发打爆。
2. **单路失败不阻断**：任何一路抛异常，只在轨迹里记一条 ``error``，
   该路按"空结果"处理，其余路照常返回。这是 12.1/12.5 的容错要求——
   图谱挂了还能用文献答，反之亦然。
3. **顺序确定**：返回结果严格按任务提交顺序排列（不用 as_completed），
   这样同样的输入得到同样的证据顺序，便于回归测试与缓存命中。
4. **可观测**：每路都记录 query / 命中数 / 耗时 / 错误，
   汇总成 ``RecallTrace`` 随证据一起返回，最终出现在调试接口与评估表里。

## 线程安全说明

- Neo4j Driver 本身是线程安全的（内部连接池）；
- Milvus Lite 客户端**不是**为高并发设计的，所以这里只用"一路文献任务"，
  文献内部的向量检索与 BM25 检索仍是串行（见 ``search_literature_multi``），
  并发度实际不超过 2，不会触发 lite 的并发问题。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from contexts.medical_qa.domain.recall import RecallLane, RecallRoute, RecallTrace
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

#: 并发上限。目前最多 2 路（图谱 + 文献），留出余量但不放大到无意义的值：
#: 每多一个线程就多一份 Neo4j 连接 / Milvus 并发压力，收益却为零。
DEFAULT_MAX_WORKERS = 4


@dataclass(frozen=True)
class LaneTask:
    """一路待执行的召回任务。

    ``run`` 是一个无参可调用对象，返回命中列表（元素类型由各路自己决定：
    图谱路是 ``RelatedItem`` / ``EntityProfile``，文献路是 ``LiteratureChunk``）。
    这样应用层不需要知道各路的返回类型，只负责调度与记账。

    ``record=False`` 用于"复合路"：例如文献检索内部本身会拆成"向量 + 词法"两条 lane
    并自行记账（见 ``search_literature_multi``），外层就不该再用一条 lane 重复计数，
    否则轨迹里会出现"向量路命中 5 条"和"文献路命中 5 条"两条互相矛盾的数据。

    ``trace`` 用于承接复合路内部的轨迹：执行器只负责把它带出来，由调用方合并。
    """

    route: RecallRoute
    query: str
    run: Callable[[], Any]
    detail: str = ""
    record: bool = True
    trace: RecallTrace | None = None


@dataclass
class LaneResult:
    """一路的执行结果：轨迹 + 原始命中。"""

    lane: RecallLane
    hits: list = field(default_factory=list)
    #: 该路是否计入外层轨迹（复合路为 False，内部轨迹见 ``inner``）
    record: bool = True
    #: 复合路内部产生的轨迹（如文献的向量路 + 词法路）
    inner: RecallTrace | None = None

    @property
    def ok(self) -> bool:
        return self.lane.ok


def _as_list(value: Any) -> list:
    """把单值 / None / 列表统一成列表（图谱属性路可能返回单个 profile）。"""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def execute_lanes(
    tasks: Sequence[LaneTask], max_workers: int = DEFAULT_MAX_WORKERS
) -> list[LaneResult]:
    """并行执行多路召回，返回与 ``tasks`` 同序的结果列表。

    这里**不会**向外抛异常：每一路的异常都被收敛成 ``lane.error``。
    调用方拿到的是"能用的证据 + 完整的失败记录"，可以据此决定是否降级，
    而不是整个请求 500。
    """
    if not tasks:
        return []

    def _run_one(task: LaneTask) -> LaneResult:
        started = time.perf_counter()
        try:
            hits = _as_list(task.run())
            elapsed = (time.perf_counter() - started) * 1000
            return LaneResult(
                lane=RecallLane(
                    route=task.route,
                    query=task.query,
                    hits=len(hits),
                    elapsed_ms=elapsed,
                    detail=task.detail,
                ),
                hits=hits,
                record=task.record,
                inner=task.trace,
            )
        except Exception as exc:  # 单路失败必须被吞掉，交由上层降级（12.5）
            elapsed = (time.perf_counter() - started) * 1000
            logger.warning("召回路径 %s 失败（已降级，不影响其它路）: %s", task.route.value, exc)
            return LaneResult(
                lane=RecallLane(
                    route=task.route,
                    query=task.query,
                    hits=0,
                    elapsed_ms=elapsed,
                    error=f"{type(exc).__name__}: {exc}"[:200],
                    detail=task.detail,
                ),
                hits=[],
                record=task.record,
                inner=task.trace,
            )

    workers = max(1, min(int(max_workers), len(tasks)))
    if workers == 1:
        # 单任务不必开线程池（省掉线程创建开销，也让单测里的异常栈更直观）
        return [_run_one(task) for task in tasks]

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="recall") as pool:
        futures = [pool.submit(_run_one, task) for task in tasks]
        # 按提交顺序取结果：保证证据顺序稳定（不随线程完成先后漂移）
        return [future.result() for future in futures]


def trace_of(results: Sequence[LaneResult]) -> RecallTrace:
    """把多路结果汇总成轨迹对象。

    只汇总 ``record=True`` 的路；复合路（如文献）的轨迹在 ``inner`` 里，
    由调用方用 ``trace.merge(result.inner)`` 合并，避免重复计数。
    """
    trace = RecallTrace()
    for result in results:
        # 复合路正常时不重复记账（内部已逐路记录），但它整体失败时必须留痕，
        # 否则"文献路挂了"会和"文献路没命中"混为一谈。
        if result.record or not result.lane.ok:
            trace.add(result.lane)
        if result.inner is not None:
            trace.merge(result.inner)
    return trace

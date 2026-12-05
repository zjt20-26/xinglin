"""检索参数热更新（不改 `.env`、不重启进程）。

为什么单独做一层：
- `.env` 是"部署配置"，改一次要重启，不适合维护人员边调边看；
- 检索阈值（Top-K、相似度、关键词覆盖率）是需要**按上面语料反复微调**的参数，
  放到运维台直接改、立即生效，改坏了还能一键恢复默认。

落盘位置：`data/config/retrieval.json`（已 gitignore）。启动时读回并覆盖 `.env` 同名项。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from contexts.shared.config import PROJECT_ROOT, Settings
from contexts.shared.errors import InvalidQueryError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

CONFIG_PATH = PROJECT_ROOT / "data" / "config" / "retrieval.json"

#: 允许在线修改的字段：类型、范围、单位、说明（前端据此渲染表单）
EDITABLE: dict[str, dict[str, Any]] = {
    "retrieval_top_k": {
        "type": "int", "min": 1, "max": 20, "label": "返回条数 Top-K",
        "help": "一次问答最终采用的文献片段数量。调大召回更全，但更慢、更易混入噪声。",
    },
    "retrieval_min_score": {
        "type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "label": "向量相似度阈值",
        "help": "低于该余弦相似度视为无关。调高更保守（更常回答“没有依据”），调低更激进。",
    },
    "retrieval_keyword_enabled": {
        "type": "bool", "label": "启用关键词检索",
        "help": "BM25 与向量互补，擅长药名、检查名等精确术语。排查时可临时关闭对比效果。",
    },
    "retrieval_keyword_min_coverage": {
        "type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "label": "关键词覆盖率门槛",
        "help": "命中词的 IDF 占查询词的比重。调高更严格，能压掉“只沾一点边”的命中。",
    },
    "retrieval_single_hit_min_score": {
        "type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "label": "孤证阈值",
        "help": "只召回 1 条且相似度低于此值时不作回答，避免“孤证定案”。",
    },
    "graph_max_items": {
        "type": "int", "min": 1, "max": 100, "label": "图谱条目上限",
        "help": "单个意图最多展示的图谱条目数，过大回答会变冗长。",
    },
}


def _defaults(settings: Settings) -> dict[str, Any]:
    return {key: getattr(settings, key) for key in EDITABLE}


def _coerce(key: str, value: Any) -> Any:
    spec = EDITABLE[key]
    kind = spec["type"]
    try:
        if kind == "bool":
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            raise ValueError("需要布尔值")
        if kind == "int":
            number = int(value)
        else:
            number = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidQueryError(f"{spec['label']} 取值不合法", user_message=f"{spec['label']} 需要数字") from exc

    low, high = spec.get("min"), spec.get("max")
    if low is not None and number < low:
        raise InvalidQueryError(f"{key} 小于下限 {low}", user_message=f"{spec['label']} 不能小于 {low}")
    if high is not None and number > high:
        raise InvalidQueryError(f"{key} 大于上限 {high}", user_message=f"{spec['label']} 不能大于 {high}")
    return number


def load_overrides() -> dict[str, Any]:
    """读取落盘覆盖值；文件缺失/损坏都当作"没有覆盖"。"""
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logger.warning("检索配置读取失败，按默认值运行: %s", exc)
        return {}
    if not isinstance(raw, dict):
        return {}

    clean: dict[str, Any] = {}
    for key, value in raw.items():
        if key in EDITABLE:
            try:
                clean[key] = _coerce(key, value)
            except InvalidQueryError:
                logger.warning("忽略非法的检索配置项 %s=%r", key, value)
    return clean


def apply(settings: Settings, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """把覆盖值写到 settings 实例上（EvidenceBuilder 每次调用都读它，因此立即生效）。"""
    values = dict(_defaults(settings))
    for key, value in (overrides if overrides is not None else load_overrides()).items():
        if key in EDITABLE:
            setattr(settings, key, value)
            values[key] = value
    return values


def bootstrap(settings: Settings) -> dict[str, Any]:
    overrides = load_overrides()
    values = apply(settings, overrides)
    if overrides:
        logger.info("已加载检索参数覆盖: %s", ", ".join(f"{k}={v}" for k, v in overrides.items()))
    return values


def update(settings: Settings, payload: dict[str, Any]) -> dict[str, Any]:
    """校验并保存覆盖值，返回生效后的完整参数。"""
    if not isinstance(payload, dict) or not payload:
        raise InvalidQueryError("没有需要修改的参数", user_message="请至少修改一项参数")

    merged = load_overrides()
    for key, value in payload.items():
        if key not in EDITABLE:
            raise InvalidQueryError(f"不支持的参数: {key}", user_message=f"不支持的参数：{key}")
        merged[key] = _coerce(key, value)

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CONFIG_PATH)

    values = apply(settings, merged)
    logger.info("检索参数已更新: %s", payload)
    return values


def reset(settings: Settings) -> dict[str, Any]:
    """删除覆盖文件并恢复 `.env` 默认值。"""
    try:
        CONFIG_PATH.unlink()
    except FileNotFoundError:
        pass
    values = _defaults(settings)
    # TODO 无法从 Settings 取回"被覆盖前的 env 值"，这里退回字段默认值并在 UI 提示
    for key in EDITABLE:
        default = type(settings).model_fields[key].default
        setattr(settings, key, default)
        values[key] = default
    logger.info("检索参数已恢复默认")
    return values


def describe(settings: Settings) -> dict[str, Any]:
    """给运维台用的描述：当前值、默认值、可编辑范围、来源。"""
    overrides = load_overrides()
    defaults = {
        key: type(settings).model_fields[key].default for key in EDITABLE
    }
    return {
        "values": {key: getattr(settings, key) for key in EDITABLE},
        "defaults": defaults,
        "overrides": overrides,
        "fields": EDITABLE,
        "path": str(CONFIG_PATH),
    }

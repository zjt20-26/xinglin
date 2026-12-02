"""大模型客户端（OpenAI 兼容协议，默认 DeepSeek）。"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from contexts.shared.config import Settings, get_settings
from contexts.shared.errors import ConfigurationError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)


def build_chat_model(settings: Optional[Settings] = None, temperature: Optional[float] = None):
    """构建 ChatOpenAI 实例（兼容任何 OpenAI 协议服务）。"""
    from langchain_openai import ChatOpenAI

    s = settings or get_settings()
    if not s.llm_api_key:
        raise ConfigurationError("未配置 LLM_API_KEY")

    return ChatOpenAI(
        model=s.llm_model,
        api_key=s.llm_api_key,
        base_url=s.llm_base_url,
        temperature=s.llm_temperature if temperature is None else temperature,
        timeout=s.llm_timeout,
        max_retries=2,
    )


@lru_cache(maxsize=4)
def get_chat_model(temperature: float = 0.2):
    """进程级缓存，避免每次请求重建连接池。"""
    return build_chat_model(temperature=temperature)


def llm_health() -> bool:
    """轻量连通性检查：发一条极短请求。"""
    try:
        model = get_chat_model(0.0)
        model.invoke("回复两个字：正常")
        return True
    except Exception as exc:  # pragma: no cover - 依赖外部服务
        logger.warning("LLM 健康检查失败: %s", exc)
        return False

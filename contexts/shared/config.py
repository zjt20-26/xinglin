"""全局配置（共享内核）。

所有基础设施的连接参数都通过环境变量注入，代码中不允许出现硬编码密钥（见 NFR / 安全需求 13.3）。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: 项目根目录（contexts/shared/config.py -> 上溯三层）
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """运行期配置。读取顺序：环境变量 > .env > 默认值。"""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------- 运行环境 ----------
    env: str = Field(default="dev", validation_alias=AliasChoices("XL_ENV", "ENV"))
    log_level: str = Field(default="INFO", validation_alias=AliasChoices("XL_LOG_LEVEL", "LOG_LEVEL"))

    # ---------- 大模型（OpenAI 兼容）----------
    llm_api_key: str = Field(default="", validation_alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.deepseek.com", validation_alias="LLM_BASE_URL")
    llm_model: str = Field(default="deepseek-flash", validation_alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, validation_alias="LLM_TEMPERATURE")
    llm_timeout: int = Field(default=60, validation_alias="LLM_TIMEOUT")

    # ---------- 向量化模型 ----------
    embedding_model_path: str = Field(
        default="models/paraphrase-multilingual-MiniLM-L12-v2",
        validation_alias="EMBEDDING_MODEL_PATH",
    )
    embedding_dim: int = Field(default=384, validation_alias="EMBEDDING_DIM")
    embedding_device: str = Field(default="cpu", validation_alias="EMBEDDING_DEVICE")
    embedding_batch_size: int = Field(default=32, validation_alias="EMBEDDING_BATCH_SIZE")

    # ---------- Neo4j ----------
    neo4j_uri: str = Field(default="neo4j://localhost:7687", validation_alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", validation_alias="NEO4J_USER")
    neo4j_password: str = Field(default="", validation_alias="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", validation_alias="NEO4J_DATABASE")

    # ---------- Milvus Lite ----------
    milvus_db_path: str = Field(default="D:/milvus_lite/medical.db", validation_alias="MILVUS_DB_PATH")
    milvus_collection: str = Field(default="medical_literature", validation_alias="MILVUS_COLLECTION")

    # ---------- 检索 ----------
    retrieval_top_k: int = Field(default=5, validation_alias="RETRIEVAL_TOP_K")
    retrieval_min_score: float = Field(default=0.55, validation_alias="RETRIEVAL_MIN_SCORE")
    graph_max_items: int = Field(default=20, validation_alias="GRAPH_MAX_ITEMS")

    # ---------- 缓存 ----------
    cache_ttl_seconds: int = Field(default=3600, validation_alias="CACHE_TTL_SECONDS")
    cache_max_size: int = Field(default=512, validation_alias="CACHE_MAX_SIZE")

    # ---------- 接口安全 ----------
    api_access_token: str = Field(default="", validation_alias="API_ACCESS_TOKEN")
    rate_limit_per_minute: int = Field(default=60, validation_alias="RATE_LIMIT_PER_MINUTE")

    # ---------- 服务监听 ----------
    api_host: str = Field(default="127.0.0.1", validation_alias="API_HOST")
    api_port: int = Field(default=8000, validation_alias="API_PORT")
    #: 开发热重载开关。默认关闭：重载会在请求处理中途重建容器，
    #: 正在进行的问答可能拿到空证据而误报「依据不足」，演示与验收阶段务必保持关闭。
    api_reload: bool = Field(default=False, validation_alias="API_RELOAD")

    # ---------- 派生属性 ----------
    @property
    def is_production(self) -> bool:
        return self.env.lower() in {"prod", "production"}

    @property
    def embedding_model_dir(self) -> Path:
        """向量模型目录（相对路径按项目根解析）。"""
        p = Path(self.embedding_model_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def milvus_uri(self) -> str:
        """milvus-lite 的 uri 为本地 .db 文件路径。"""
        p = Path(self.milvus_db_path)
        return str(p if p.is_absolute() else (PROJECT_ROOT / p).resolve())

    def safe_summary(self) -> dict:
        """用于日志/健康检查，绝不包含密钥（ACC-030）。"""
        return {
            "env": self.env,
            "llm_model": self.llm_model,
            "llm_base_url": self.llm_base_url,
            "embedding_model": str(self.embedding_model_dir),
            "embedding_dim": self.embedding_dim,
            "neo4j_uri": self.neo4j_uri,
            "milvus_uri": self.milvus_uri,
            "milvus_collection": self.milvus_collection,
        }

    # ---------- 校验 ----------
    @field_validator("milvus_db_path")
    @classmethod
    def _milvus_path_must_be_ascii(cls, v: str) -> str:
        """milvus-lite 底层 faiss 在含非 ASCII 字符的路径下无法落盘索引，提前拦截。"""
        if v and not v.isascii():
            raise ValueError(
                "MILVUS_DB_PATH 必须是纯英文路径（faiss 不支持中文路径），"
                "例如 D:/milvus_lite/medical.db"
            )
        return v

    @field_validator("log_level")
    @classmethod
    def _normalize_level(cls, v: str) -> str:
        return (v or "INFO").upper()

    def require_llm(self) -> None:
        if not self.llm_api_key:
            raise RuntimeError("未配置 LLM_API_KEY，无法调用大模型")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程内单例，便于测试时 get_settings.cache_clear() 后重载。"""
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()

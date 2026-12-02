"""S0 冒烟：配置加载、路径解析、密钥不外泄。"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from contexts.shared.config import PROJECT_ROOT, Settings, get_settings
from contexts.shared.errors import AppError, InvalidQueryError


def test_settings_loads_env_file():
    s = get_settings()
    assert s.llm_model
    assert s.neo4j_uri.startswith("neo4j://")
    assert s.embedding_dim > 0


def test_embedding_dir_is_absolute_and_exists():
    s = get_settings()
    assert s.embedding_model_dir.is_absolute()
    # 模型目录应在 S1 阶段就位；此处仅断言解析逻辑
    assert s.embedding_model_dir.parent == PROJECT_ROOT / "models"


def test_milvus_uri_is_ascii():
    s = get_settings()
    assert s.milvus_uri.isascii(), "milvus-lite 要求纯英文路径"


def test_milvus_non_ascii_path_rejected():
    with pytest.raises(ValidationError):
        Settings(milvus_db_path="D:/杏林/milvus_agent.db")


def test_safe_summary_has_no_secret():
    s = get_settings()
    dump = str(s.safe_summary())
    if s.llm_api_key:
        assert s.llm_api_key not in dump
    if s.neo4j_password:
        assert s.neo4j_password not in dump


def test_log_level_normalized():
    assert Settings(log_level="debug").log_level == "DEBUG"


def test_error_public_payload():
    err = InvalidQueryError(detail="cypher MATCH (n) DETACH DELETE n")
    payload = err.to_public_dict()
    assert set(payload) == {"code", "message"}
    assert "cypher" not in payload["message"].lower()
    assert isinstance(err, AppError)


def test_reload_disabled_by_default():
    """热重载默认关闭：重载会在请求中途重建容器，导致偶发「依据不足」。"""
    assert Settings().api_reload is False
    assert Settings(api_reload=True).api_reload is True

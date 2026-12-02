"""S1：本地向量模型可用性验证（首次加载约 5~15s，标记 slow）。"""
from __future__ import annotations

import math

import pytest

from contexts.medical_qa.infrastructure.embeddings import LocalEmbeddings, build_embeddings
from contexts.shared.config import get_settings


@pytest.mark.slow
def test_model_loads_and_dimension_matches_config():
    s = get_settings()
    emb = build_embeddings(s)
    assert emb.dimension == s.embedding_dim == 384


@pytest.mark.slow
def test_embed_query_is_normalized():
    emb = build_embeddings()
    vec = emb.embed_query("感冒有哪些症状")
    assert len(vec) == 384
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 1e-3


@pytest.mark.slow
def test_semantic_similarity_reasonable():
    """相关的医学问句相似度应高于无关句。"""
    emb = build_embeddings()
    q = emb.embed_query("糖尿病人的饮食要注意什么")
    related = emb.embed_query("糖尿病患者忌吃含糖量高的食物")
    unrelated = emb.embed_query("今天股市大涨，科技板块领涨")

    def cos(a, b):
        return sum(x * y for x, y in zip(a, b))

    assert cos(q, related) > cos(q, unrelated)


def test_missing_model_dir_raises():
    from pathlib import Path

    from contexts.shared.errors import ConfigurationError

    emb = LocalEmbeddings(Path("D:/not_exists_model_dir"))
    with pytest.raises(ConfigurationError):
        emb.embed_query("测试")

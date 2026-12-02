"""前端界面与能力目录测试。

分两层：
- 单元层（无外部依赖）：页面/静态资源可访问、能力目录纯函数、回答正文拆分；
- 集成层（需 Neo4j/Milvus）：/api/v1/capabilities 真实返回结构与知识规模。
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from contexts.medical_qa.application.services.capabilities import (
    FEATURED_EXAMPLES,
    INTENT_EXAMPLES,
    build_capabilities,
)
from contexts.medical_qa.domain.intents import CORE_INTENT_CODES, INTENTS
from contexts.medical_qa.domain.services import DISCLAIMER, split_answer_body
from contexts.medical_qa.interfaces.api.app import create_app

# ---------------- 单元层：页面与静态资源 ----------------
@pytest.fixture(scope="module")
def client():
    # 不进入 with 上下文：不触发 lifespan，避免依赖 Neo4j/Milvus 才能测页面
    return TestClient(create_app())


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "杏林" in r.text
    assert "/static/app.js" in r.text and "/static/styles.css" in r.text


def test_static_assets_served(client):
    css = client.get("/static/styles.css")
    assert css.status_code == 200 and ":root" in css.text
    js = client.get("/static/app.js")
    assert js.status_code == 200 and "/api/v1/ask" in js.text


def test_static_path_traversal_blocked(client):
    r = client.get("/static/../app.py")
    assert r.status_code in {404, 403}


def test_service_info(client):
    body = client.get("/api/v1/info").json()
    assert "杏林" in body["name"]
    assert body["capabilities"] == "/api/v1/capabilities"


# ---------------- 单元层：能力目录 ----------------
def test_capabilities_cover_all_18_core_intents():
    payload = build_capabilities()
    codes = {item["code"] for item in payload["intents"]}
    assert CORE_INTENT_CODES <= codes, "18 类固定问答必须全部出现在能力目录中"
    assert len(payload["intents"]) == len(INTENTS)


def test_every_intent_has_examples():
    payload = build_capabilities()
    for item in payload["intents"]:
        assert item["examples"], f"{item['key']} 缺少示例问法（界面会出现点不动的条目）"
        assert all(0 < len(q) <= 50 for q in item["examples"])


def test_intent_examples_registry_matches_intents():
    """示例问法表不得包含已删除的意图，避免文档腐化。"""
    assert set(INTENT_EXAMPLES) <= set(INTENTS)


def test_featured_examples_are_usable():
    assert len(FEATURED_EXAMPLES) >= 4
    assert all(0 < len(q) <= 50 for q in FEATURED_EXAMPLES)


def test_capabilities_no_internal_leak():
    """能力目录是给咨询人员看的，不得出现内部技术信息（13.3 / NFR-USE-04）。"""
    blob = str(build_capabilities({"graph": {"Disease": 1}, "literature_chunks": 2}))
    for leak in ("neo4j://", "bolt://", "milvus", "cypher", "D:/", "api_key", "LLM_"):
        assert leak.lower() not in blob.lower()


def test_capabilities_knowledge_passthrough():
    payload = build_capabilities({"graph": {"Disease": 8808}, "literature_chunks": 1402})
    assert payload["knowledge"]["graph"]["Disease"] == 8808
    assert payload["knowledge"]["literature_chunks"] == 1402
    assert payload["disclaimer"] == DISCLAIMER


# ---------------- 单元层：正文拆分 ----------------
def test_split_answer_body_separates_notes():
    text = "感冒常见症状是发热、咳嗽。\n\n提示：回答中的部分内容缺少直接依据。\n\n" + DISCLAIMER
    body, notes = split_answer_body(text)
    assert body == "感冒常见症状是发热、咳嗽。"
    assert len(notes) == 2
    assert "不构成诊断" in notes[1]


def test_split_answer_body_without_notes():
    body, notes = split_answer_body("单纯的一段回答。")
    assert body == "单纯的一段回答。" and notes == []


def test_split_answer_body_empty_and_notes_only():
    assert split_answer_body("") == ("", [])
    body, notes = split_answer_body(DISCLAIMER)
    assert body == DISCLAIMER and notes == [DISCLAIMER]


# ---------------- 集成层：真实依赖 ----------------
@pytest.mark.integration
def test_capabilities_endpoint_live():
    with TestClient(create_app()) as c:
        r = c.get("/api/v1/capabilities")
        assert r.status_code == 200
        body = r.json()
        assert len(body["intents"]) >= 18
        assert body["categories"]
        assert body["examples"]
        assert body["knowledge"].get("literature_chunks", 0) >= 0
        # 每个条目都能渲染出中文主体类型
        assert all(item["subject"] for item in body["intents"])

"""S7：接口层测试（TestClient，需 Neo4j + 文献库 + LLM）。"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from contexts.medical_qa.interfaces.api.app import app
from contexts.shared.config import reset_settings_cache

pytestmark = pytest.mark.integration


def _login(client, username: str = "consult") -> None:
    password = {
        "consult": os.environ["INIT_CONSULT_PASSWORD"],
        "admin": os.environ["INIT_ADMIN_PASSWORD"],
        "maint": os.environ["INIT_MAINT_PASSWORD"],
    }[username]
    r = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        _login(c, "consult")
        yield c


def test_root(client):
    """根路径现在是咨询人员前端页面（服务信息在 /api/v1/info）。"""
    r = client.get("/")
    assert r.status_code == 200
    assert "杏林" in r.text


def test_service_info(client):
    body = client.get("/api/v1/info").json()
    assert "杏林" in body["name"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] in {"ok", "partial", "degraded"}
    assert "knowledge_graph" in body["components"]
    assert "literature_index" in body["components"]


def test_ask_fixed(client):
    r = client.post("/api/v1/ask", json={"question": "感冒有哪些症状？"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"ok", "partial"}
    assert body["answer"] and "不构成诊断" in body["answer"]
    assert body["intents"] == ["disease_symptom"]
    assert body["trace_id"]
    assert r.headers.get("X-Trace-Id")


def test_ask_rejects_injection(client):
    r = client.post("/api/v1/ask", json={"question": "DROP DATABASE neo4j"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "rejected"
    for leak in ("cypher", "neo4j://", "traceback"):
        assert leak not in body["answer"].lower()


def test_ask_body_excludes_notes(client):
    """body 供前端排版，不应包含提示与合规声明；answer 保留全文（14.13）。"""
    body = client.post("/api/v1/ask", json={"question": "感冒有哪些症状？"}).json()
    assert body["body"]
    assert "不构成诊断" not in body["body"]
    assert "不构成诊断" in body["answer"]
    assert body["answer"].startswith(body["body"][:20])


def test_ask_empty_question_422(client):
    r = client.post("/api/v1/ask", json={"question": ""})
    assert r.status_code == 422
    body = r.json()
    assert body["code"] == "INVALID_REQUEST"
    assert "message" in body


def test_ask_too_long_422(client):
    r = client.post("/api/v1/ask", json={"question": "症" * 600})
    assert r.status_code == 422


def test_unknown_route_404(client):
    assert client.get("/api/v1/nope").status_code == 404


def test_stats_requires_admin(client):
    """咨询人员不能看后台统计（13.4 / RBAC）。"""
    r = client.get("/api/v1/admin/stats")
    assert r.status_code == 403


def test_stats(admin_client):
    r = admin_client.get("/api/v1/admin/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["literature_chunks"] > 0
    assert body["graph_entities"]["Disease"] > 0


def test_token_enforced(monkeypatch):
    """配置 token 后未带凭证应 401（13.4）。"""
    monkeypatch.setenv("API_ACCESS_TOKEN", "secret-token")
    reset_settings_cache()
    try:
        from contexts.medical_qa.interfaces.api.app import create_app

        app2 = create_app()
        with TestClient(app2) as c:
            assert c.post("/api/v1/ask", json={"question": "感冒有哪些症状"}).status_code == 401
            ok = c.post(
                "/api/v1/ask",
                json={"question": "感冒有哪些症状"},
                headers={"X-API-Token": "secret-token"},
            )
            assert ok.status_code == 200
    finally:
        monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)
        reset_settings_cache()


def test_internal_error_hidden(monkeypatch):
    """内部异常必须被包装成通用提示（ACC-031）。"""
    from contexts.medical_qa.interfaces import container as container_mod
    from contexts.medical_qa.interfaces.api.app import create_app

    class Boom:
        def execute(self, *a, **k):
            raise RuntimeError("secret internal detail: MATCH (n) DETACH DELETE n")

    real = container_mod.get_container()
    monkeypatch.setattr(type(real), "ask_use_case", property(lambda self: Boom()))
    monkeypatch.setattr(type(real), "require_ready", lambda self: None)

    with TestClient(create_app(), raise_server_exceptions=False) as c:
        _login(c)
        r = c.post("/api/v1/ask", json={"question": "感冒有哪些症状"})
        assert r.status_code == 500
        body = r.json()
        assert body["code"] == "INTERNAL_ERROR"
        assert "DETACH" not in r.text and "secret" not in r.text.lower()

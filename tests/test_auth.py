"""登录、会话与角色权限（单元层，不依赖 Neo4j/Milvus）。"""
from __future__ import annotations

import os

from fastapi.testclient import TestClient

from contexts.medical_qa.infrastructure.user_store import hash_password, verify_password
from contexts.medical_qa.interfaces.api.app import create_app
from contexts.medical_qa.interfaces.api.security import (
    issue_session,
    read_session,
    reset_secret_cache,
)
from contexts.medical_qa.interfaces.api.incidents import get_incident_log

CONSULT = os.environ["INIT_CONSULT_PASSWORD"]
ADMIN = os.environ["INIT_ADMIN_PASSWORD"]
MAINT = os.environ["INIT_MAINT_PASSWORD"]


# ---------------- 密码与会话 ----------------
def test_password_hash_roundtrip():
    encoded = hash_password("S3cret-pass", iterations=1000)
    assert encoded.startswith("pbkdf2_sha256$")
    assert "S3cret-pass" not in encoded
    assert verify_password("S3cret-pass", encoded)
    assert not verify_password("s3cret-pass", encoded)
    assert not verify_password("S3cret-pass", "broken")


def test_session_token_is_signed():
    from contexts.medical_qa.infrastructure.user_store import get_user_store

    user = get_user_store().get("consult")
    assert user is not None
    token = issue_session(user)
    assert read_session(token)["u"] == "consult"

    body, _, sig = token.partition(".")
    tampered = body[:-1] + ("A" if body[-1] != "A" else "B") + "." + sig
    assert read_session(tampered) is None
    assert read_session("garbage") is None


def test_session_secret_persists(tmp_path, monkeypatch):
    """密钥落盘后，重启（清缓存）仍能校验旧会话。"""
    from contexts.shared.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "auth_secret", "")
    monkeypatch.setattr(settings, "security_dir", str(tmp_path))
    reset_secret_cache()
    try:
        first = issue_session_from_store()
        reset_secret_cache()
        assert read_session(first) is not None
    finally:
        reset_secret_cache()


def issue_session_from_store() -> str:
    from contexts.medical_qa.infrastructure.user_store import get_user_store

    return issue_session(get_user_store().get("consult"))


# ---------------- 登录接口 ----------------
def test_login_logout_flow(anon_client):
    assert anon_client.get("/api/v1/auth/me").status_code == 401

    r = anon_client.post("/api/v1/auth/login", json={"username": "consult", "password": CONSULT})
    assert r.status_code == 200
    user = r.json()["user"]
    assert user["role"] == "consultant"
    assert user["home"] == "/"
    assert "password" not in user

    me = anon_client.get("/api/v1/auth/me").json()
    assert me["user"]["username"] == "consult"

    anon_client.post("/api/v1/auth/logout")
    assert anon_client.get("/api/v1/auth/me").status_code == 401


def test_login_wrong_password(anon_client):
    r = anon_client.post("/api/v1/auth/login", json={"username": "consult", "password": "wrong-pass"})
    assert r.status_code == 401
    assert r.json()["code"] == "INVALID_CREDENTIALS"
    # 不暴露"用户存在与否"
    r2 = anon_client.post("/api/v1/auth/login", json={"username": "nobody", "password": "whatever"})
    assert r2.status_code == 401
    assert r2.json()["message"] == r.json()["message"]


# ---------------- 角色与入口 ----------------
def test_role_home_pages(consult_client, admin_client, maint_client, anon_client):
    assert consult_client.get("/").status_code == 200
    assert admin_client.get("/admin").status_code == 200
    assert maint_client.get("/ops").status_code == 200

    # 越权访问 → 跳回自己的入口
    r = consult_client.get("/admin", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    r = admin_client.get("/ops", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/admin"

    # 未登录 → 登录页，并带 next
    r = anon_client.get("/ops", follow_redirects=False)
    assert r.status_code == 303 and "/login" in r.headers["location"]


def test_login_page_redirects_when_logged_in(consult_client):
    r = consult_client.get("/login", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"


def test_api_role_permissions(consult_client, admin_client, maint_client):
    assert consult_client.get("/api/v1/admin/users").status_code == 403
    assert consult_client.get("/api/v1/ops/status").status_code == 403

    assert admin_client.get("/api/v1/admin/users").status_code == 200
    assert admin_client.get("/api/v1/ops/status").status_code == 403

    assert maint_client.get("/api/v1/ops/status").status_code == 200
    assert maint_client.get("/api/v1/admin/users").status_code == 403


def test_maintainer_status_shape(maint_client):
    body = maint_client.get("/api/v1/ops/status").json()
    assert body["version"]
    assert "health" in body and "components" in body["health"]
    assert "retrieval" in body and "models" in body
    # 不泄露密钥
    assert "api_access_token" not in str(body).lower()


# ---------------- 账号管理 ----------------
def test_user_lifecycle(admin_client):
    username = "temp_user"
    r = admin_client.post(
        "/api/v1/admin/users",
        json={"username": username, "display_name": "临时", "role": "consultant", "password": "Temp@2027"},
    )
    assert r.status_code == 200, r.text

    dup = admin_client.post(
        "/api/v1/admin/users",
        json={"username": username, "display_name": "临时", "role": "consultant", "password": "Temp@2027"},
    )
    assert dup.status_code == 400

    # 新账号可登录
    other = TestClient(create_app())
    assert other.post(
        "/api/v1/auth/login", json={"username": username, "password": "Temp@2027"}
    ).status_code == 200

    # 停用后不能登录，且原会话失效
    admin_client.patch(f"/api/v1/admin/users/{username}", json={"disabled": True})
    assert other.get("/api/v1/auth/me").status_code == 401
    assert other.post(
        "/api/v1/auth/login", json={"username": username, "password": "Temp@2027"}
    ).status_code == 401

    # 启用 + 重置密码
    admin_client.patch(f"/api/v1/admin/users/{username}", json={"disabled": False, "password": "Temp@2028"})
    assert other.post(
        "/api/v1/auth/login", json={"username": username, "password": "Temp@2028"}
    ).status_code == 200

    # 恢复角色/停用清理
    admin_client.patch(f"/api/v1/admin/users/{username}", json={"disabled": True, "display_name": "临时账号"})


def test_cannot_remove_last_admin(admin_client):
    r = admin_client.patch("/api/v1/admin/users/admin", json={"role": "consultant"})
    assert r.status_code == 400
    assert "管理员" in r.json()["message"]

    r = admin_client.patch("/api/v1/admin/users/admin", json={"disabled": True})
    assert r.status_code == 400


def test_change_own_password():
    client = TestClient(create_app())
    assert client.post(
        "/api/v1/auth/login", json={"username": "consult", "password": CONSULT}
    ).status_code == 200

    bad = client.post(
        "/api/v1/auth/password", json={"old_password": "nope", "new_password": "NewPass@2027"}
    )
    assert bad.status_code == 400

    ok = client.post(
        "/api/v1/auth/password", json={"old_password": CONSULT, "new_password": "NewPass@2027"}
    )
    assert ok.status_code == 200
    # 会话仍然有效（已重新签发）
    assert client.get("/api/v1/auth/me").status_code == 200

    # 改回来，避免影响其它用例
    again = client.post(
        "/api/v1/auth/password", json={"old_password": "NewPass@2027", "new_password": CONSULT}
    )
    assert again.status_code == 200


def test_admin_reset_kicks_existing_session(admin_client):
    username = "kick_user"
    admin_client.post(
        "/api/v1/admin/users",
        json={"username": username, "display_name": "被踢", "role": "consultant", "password": "Kick@2027"},
    )
    victim = TestClient(create_app())
    victim.post("/api/v1/auth/login", json={"username": username, "password": "Kick@2027"})
    assert victim.get("/api/v1/auth/me").status_code == 200

    admin_client.patch(f"/api/v1/admin/users/{username}", json={"password": "Kick@2028"})
    assert victim.get("/api/v1/auth/me").status_code == 401


# ---------------- 异常记录 ----------------
def test_forbidden_is_recorded(admin_client, consult_client):
    get_incident_log().clear()
    consult_client.get("/api/v1/admin/users")  # 触发 403
    items = admin_client.get("/api/v1/admin/incidents").json()
    assert items
    assert any(i["status"] == 403 and "/api/v1/admin/users" in i["path"] for i in items)
    # 只保留脱敏字段
    assert set(items[0]) == {"time", "trace_id", "path", "status", "code", "message"}

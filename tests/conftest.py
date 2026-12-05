"""测试公共装置：独立账号库 + 已登录客户端。

注意：`SECURITY_DIR` 必须在导入 `contexts.shared.config` 之前写入环境变量，
否则 `get_settings()` 会缓存真实目录，测试会污染本地账号文件。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

_SECURITY_DIR = Path(tempfile.mkdtemp(prefix="xl-test-security-"))
os.environ["SECURITY_DIR"] = str(_SECURITY_DIR)
# 运行期数据（活动记录 / 指标 / 审计 / 资料缺口）一律写临时目录，避免污染仓库
_RUNTIME_DIR = Path(tempfile.mkdtemp(prefix="xl-test-runtime-"))
os.environ["ACTIVITY_DIR"] = str(_RUNTIME_DIR / "activity")
os.environ["METRICS_DIR"] = str(_RUNTIME_DIR / "metrics")
os.environ["AUDIT_DIR"] = str(_RUNTIME_DIR / "audit")
os.environ["GAP_DIR"] = str(_RUNTIME_DIR / "gaps")
os.environ.pop("AUTH_SECRET", None)
os.environ["LOGIN_RATE_LIMIT"] = "10000"
os.environ.setdefault("INIT_CONSULT_PASSWORD", "Consult@2026")
os.environ.setdefault("INIT_ADMIN_PASSWORD", "Admin@2026")
os.environ.setdefault("INIT_MAINT_PASSWORD", "Maint@2026")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from contexts.medical_qa.interfaces.api.app import create_app  # noqa: E402

PASSWORDS = {
    "consult": os.environ["INIT_CONSULT_PASSWORD"],
    "admin": os.environ["INIT_ADMIN_PASSWORD"],
    "maint": os.environ["INIT_MAINT_PASSWORD"],
}


def login(client: TestClient, username: str = "consult", password: str | None = None) -> dict:
    """登录并返回用户信息；失败直接抛断言，避免后续用例被 401 干扰。"""
    response = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password or PASSWORDS[username]},
    )
    assert response.status_code == 200, response.text
    return response.json()["user"]


@pytest.fixture
def anon_client() -> TestClient:
    """未登录客户端（不进入 with 上下文，避免触发 lifespan）。"""
    return TestClient(create_app())


@pytest.fixture
def consult_client() -> TestClient:
    client = TestClient(create_app())
    login(client, "consult")
    return client


@pytest.fixture
def admin_client() -> TestClient:
    client = TestClient(create_app())
    login(client, "admin")
    return client


@pytest.fixture
def maint_client() -> TestClient:
    client = TestClient(create_app())
    login(client, "maint")
    return client

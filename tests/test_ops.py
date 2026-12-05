"""运维台：检索参数热更新与知识库上传（不依赖 Neo4j/Milvus）。"""
from __future__ import annotations

import json

import pytest

from contexts.medical_qa.infrastructure import runtime_config
from contexts.medical_qa.interfaces.api.routers import ops as ops_router
from contexts.shared.config import get_settings
from contexts.shared.errors import InvalidQueryError


@pytest.fixture
def settings_and_path(tmp_path, monkeypatch):
    """把覆盖文件指到临时目录，并在用例结束后还原全局 settings。"""
    path = tmp_path / "retrieval.json"
    monkeypatch.setattr(runtime_config, "CONFIG_PATH", path)
    settings = get_settings()
    original = {key: getattr(settings, key) for key in runtime_config.EDITABLE}
    yield settings, path
    for key, value in original.items():
        setattr(settings, key, value)


# ---------------- 检索参数 ----------------
def test_update_applies_immediately_and_persists(settings_and_path):
    settings, path = settings_and_path
    values = runtime_config.update(settings, {"retrieval_top_k": 8, "retrieval_min_score": 0.7})

    assert values["retrieval_top_k"] == 8
    assert settings.retrieval_top_k == 8          # EvidenceBuilder 每次调用都读它
    assert settings.retrieval_min_score == 0.7

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == {"retrieval_top_k": 8, "retrieval_min_score": 0.7}

    # 新进程/重启后能读回
    assert runtime_config.load_overrides() == saved


def test_update_rejects_out_of_range(settings_and_path):
    settings, path = settings_and_path
    before = settings.retrieval_top_k
    with pytest.raises(InvalidQueryError):
        runtime_config.update(settings, {"retrieval_top_k": 999})
    assert settings.retrieval_top_k == before
    assert not path.exists()


def test_update_rejects_unknown_key(settings_and_path):
    settings, _ = settings_and_path
    with pytest.raises(InvalidQueryError):
        runtime_config.update(settings, {"llm_api_key": "x"})


def test_reset_restores_defaults(settings_and_path):
    settings, path = settings_and_path
    runtime_config.update(settings, {"retrieval_top_k": 9})
    assert path.exists()

    runtime_config.reset(settings)
    default = type(settings).model_fields["retrieval_top_k"].default
    assert settings.retrieval_top_k == default
    assert not path.exists()


def test_broken_config_file_falls_back_to_defaults(settings_and_path):
    settings, path = settings_and_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not-json", encoding="utf-8")
    assert runtime_config.load_overrides() == {}


# ---------------- 接口层 ----------------
def test_config_requires_maintainer(consult_client, maint_client, settings_and_path):
    assert consult_client.get("/api/v1/ops/config").status_code == 403

    body = maint_client.get("/api/v1/ops/config").json()
    assert body["values"]["retrieval_top_k"] >= 1
    assert "retrieval_min_score" in body["fields"]


def test_config_put_and_reset_via_api(maint_client, settings_and_path):
    settings, _ = settings_and_path
    resp = maint_client.put("/api/v1/ops/config", json={"retrieval_top_k": 7})
    assert resp.status_code == 200, resp.text
    assert resp.json()["values"]["retrieval_top_k"] == 7
    assert settings.retrieval_top_k == 7

    bad = maint_client.put("/api/v1/ops/config", json={"retrieval_min_score": 5})
    assert bad.status_code == 400

    reset = maint_client.post("/api/v1/ops/config/reset")
    assert reset.status_code == 200


def test_maintenance_requires_maintainer(consult_client, admin_client):
    assert consult_client.post("/api/v1/ops/cache/clear").status_code == 403
    assert consult_client.post("/api/v1/ops/lexical/rebuild").status_code == 403
    assert consult_client.post("/api/v1/ops/knowledge/ingest", json={"reset": False}).status_code == 403
    # 管理员也不应越权到运维动作
    assert admin_client.post("/api/v1/ops/cache/clear").status_code == 403
    assert admin_client.post("/api/v1/ops/lexical/rebuild").status_code == 403


# ---------------- 文献上传 ----------------
@pytest.fixture
def pdf_dir(tmp_path, monkeypatch):
    target = tmp_path / "pdfs"
    monkeypatch.setattr(ops_router, "PDF_DIR", target)
    return target


def test_upload_pdf(maint_client, pdf_dir):
    resp = maint_client.post(
        "/api/v1/ops/knowledge/upload?filename=测试文献.pdf",
        content=b"%PDF-1.4\n%test content",
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["filename"] == "测试文献.pdf"
    assert (pdf_dir / "测试文献.pdf").read_bytes().startswith(b"%PDF")

    listed = maint_client.get("/api/v1/ops/knowledge").json()
    assert [f["name"] for f in listed["files"]] == ["测试文献.pdf"]


def test_upload_rejects_non_pdf(maint_client, pdf_dir):
    resp = maint_client.post("/api/v1/ops/knowledge/upload?filename=bad.txt", content=b"hello")
    assert resp.status_code == 400
    assert not (pdf_dir / "bad.txt").exists()


def test_upload_rejects_duplicate(maint_client, pdf_dir):
    first = maint_client.post("/api/v1/ops/knowledge/upload?filename=same.pdf", content=b"%PDF-1.4")
    assert first.status_code == 200
    second = maint_client.post("/api/v1/ops/knowledge/upload?filename=same.pdf", content=b"%PDF-1.4")
    assert second.status_code == 400
    assert "已存在" in second.json()["message"]


def test_upload_strips_path(maint_client, pdf_dir):
    """文件名里的路径不能把文件写到目录外。"""
    resp = maint_client.post(
        "/api/v1/ops/knowledge/upload?filename=..%2Fescape.pdf", content=b"%PDF-1.4"
    )
    assert resp.status_code == 200
    assert (pdf_dir / "escape.pdf").exists()
    assert not (pdf_dir.parent / "escape.pdf").exists()


def test_upload_requires_permission(consult_client, pdf_dir):
    resp = consult_client.post("/api/v1/ops/knowledge/upload?filename=x.pdf", content=b"%PDF")
    assert resp.status_code == 403
    assert not pdf_dir.exists() or not any(pdf_dir.iterdir())


def test_upload_requires_login(anon_client):
    resp = anon_client.post("/api/v1/ops/knowledge/upload?filename=x.pdf", content=b"%PDF")
    assert resp.status_code == 401

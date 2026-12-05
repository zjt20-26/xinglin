"""运营大盘、权限审计、资料缺口与回答反馈。

覆盖两类风险：
- **口径**：缺口按归一化问题合并；大盘把基线标出来（不能假装是真实流量）。
- **权限**：报表只读（咨询人员改不了配置、碰不了知识库）；咨询人员只看自己的缺口；
  审计只在写动作发生后产生，且记录操作人。
"""
from __future__ import annotations

import pytest

from contexts.medical_qa.application.services.analytics import (
    build_dashboard,
    build_gaps,
    summarize_gaps,
)
from contexts.medical_qa.infrastructure.gap_store import gap_id
from contexts.medical_qa.interfaces.api.routers import ops as ops_router


@pytest.fixture
def pdf_dir(tmp_path, monkeypatch):
    target = tmp_path / "pdfs"
    monkeypatch.setattr(ops_router, "PDF_DIR", target)
    return target


# ---------------- 指标存储：基线 + 真实累加 ----------------
def test_metrics_store_accumulates_on_baseline(tmp_path):
    from contexts.medical_qa.infrastructure.metrics_store import MetricsStore

    store = MetricsStore(base_dir=tmp_path)
    store.record_visit("consult")
    store.record_ask("百日咳有哪些症状", status="ok", intents=["亚健康状态—症状"], username="consult")
    store.record_ask("答不上来的问题", status="insufficient", username="consult")
    store.record_vote("down", question="答不上来的问题")

    snap = store.snapshot()
    assert snap["baseline"] is True, "基线必须显式标记，避免被当成真实流量"
    assert len(snap["trend"]) == 7
    assert snap["kpi"]["asks"] >= 2
    assert snap["votes"]["down"] >= 10, "基线 9 条 + 真实 1 条"
    assert any(row["question"] == "答不上来的问题" for row in snap["top_questions"])
    assert any(row["question"] == "答不上来的问题" for row in snap["abnormal"])

    # 换实例（模拟重启）仍能读回真实计数
    again = MetricsStore(base_dir=tmp_path).snapshot()
    assert again["kpi"]["asks"] == snap["kpi"]["asks"]


def test_vote_is_idempotent_per_answer(tmp_path):
    """同一条回答只能评一次：否则赞踩比可以被人来回点击刷出来。"""
    from contexts.medical_qa.infrastructure.metrics_store import MetricsStore

    store = MetricsStore(base_dir=tmp_path)
    before = store.snapshot()["votes"]

    first = store.record_vote("up", question="百日咳有哪些症状", username="consult", session_id="s1")
    second = store.record_vote("down", question="百日咳有哪些症状", username="consult", session_id="s1")

    assert first["counted"] is True
    assert second["counted"] is False and second["reason"] == "duplicate"
    after = store.snapshot()["votes"]
    assert after["up"] == before["up"] + 1
    assert after["down"] == before["down"], "重复投票不能改判，也不能改计数"

    # 没有会话标识时不做去重（无法判断是不是同一条回答）
    store.record_vote("up", question="同一个问题", username="consult")
    store.record_vote("up", question="同一个问题", username="consult")
    assert store.snapshot()["votes"]["up"] == after["up"] + 2


def test_report_is_separate_from_gaps(tmp_path):
    """「回答有误」上报与资料缺口分开记：口径不同，处理人也不同。"""
    from contexts.medical_qa.infrastructure.metrics_store import MetricsStore

    store = MetricsStore(base_dir=tmp_path)
    store.record_report("糖尿病不能吃什么", "把忌口写成了推荐", username="consult")

    snap = store.snapshot()
    assert snap["reports_total"] == 1
    assert snap["reports"][0]["question"] == "糖尿病不能吃什么"
    assert snap["reports"][0]["detail"] == "把忌口写成了推荐"
    assert snap["reports"][0]["username"] == "consult"


def test_metrics_store_survives_broken_file(tmp_path):
    from contexts.medical_qa.infrastructure.metrics_store import MetricsStore

    (tmp_path / "metrics.json").write_text("{not-json", encoding="utf-8")
    snap = MetricsStore(base_dir=tmp_path).snapshot()
    assert snap["kpi"]["visits"] > 0, "坏文件按空处理，仍要能出基线"


# ---------------- 纯函数：缺口合并 ----------------
def test_build_gaps_merges_auto_and_manual():
    question = "糖尿病不能吃什么"
    unresolved = [
        {"username": "consult", "question": "糖尿病不能吃什么？", "status": "insufficient", "ts": "2026-12-04 10:00:00"},
        {"username": "consult", "question": "糖尿病不能吃什么", "status": "insufficient", "ts": "2026-12-04 11:00:00"},
    ]
    manual = [
        {
            "id": gap_id(question),
            "question": question,
            "count": 1,
            "actors": ["consult"],
            "note": "缺忌口清单",
            "first_ts": "2026-12-04 11:30:00",
            "last_ts": "2026-12-04 11:30:00",
            "resolved": False,
        }
    ]
    gaps = build_gaps(unresolved, manual)

    assert len(gaps) == 1, "同一问题（标点不同）必须合并成一条"
    row = gaps[0]
    assert row["count"] == 3
    assert row["sources"] == ["auto", "manual"]
    assert row["note"] == "缺忌口清单"
    assert row["status"] == "open"


def test_build_gaps_resolved_goes_last():
    unresolved = [{"username": "consult", "question": "甲问题", "status": "insufficient", "ts": "2026-12-04 09:00:00"}]
    manual = [
        {
            "id": gap_id("乙问题"),
            "question": "乙问题",
            "count": 5,
            "actors": ["consult"],
            "first_ts": "2026-12-04 08:00:00",
            "last_ts": "2026-12-04 08:00:00",
            "resolved": True,
            "resolved_by": "maint",
            "resolved_at": "2026-12-04 12:00:00",
        }
    ]
    gaps = build_gaps(unresolved, manual)
    assert [g["question"] for g in gaps] == ["甲问题", "乙问题"], "未归档的排在前面"
    assert summarize_gaps(gaps) == {"total": 2, "open": 1, "resolved": 1, "questions": 1}


def test_build_dashboard_flags_baseline():
    metrics = {
        "kpi": {"visits": 100, "asks": 20, "up": 3, "down": 1, "abnormal": 1},
        "trend": [],
        "top_questions": [],
        "votes": {"up": 3, "down": 1, "total": 4, "up_rate": 75.0},
        "intents": [],
        "abnormal": [{"time": "t", "question": "q", "status": "insufficient"}],
        "baseline": True,
        "generated_at": "2026-12-04 10:00:00",
    }
    data = build_dashboard(metrics, [])
    assert data["baseline"] is True
    assert data["readonly"] is True
    assert data["kpi"]["gaps_open"] == 0
    assert data["abnormal"][0]["status_label"] == "依据不足"


# ---------------- 接口：大盘只读 ----------------
def test_dashboard_requires_login(anon_client):
    assert anon_client.get("/api/v1/report/dashboard").status_code == 401


def test_report_page_served_for_consultant(consult_client):
    response = consult_client.get("/report")
    assert response.status_code == 200
    html = response.text
    assert "只读" in html
    assert "/static/report.js" in html
    # 报表页不能出现任何写操作入口（上传 / 入库 / 保存参数）
    for forbidden in ("uploadBtn", "ingestNewBtn", "saveConfig"):
        assert forbidden not in html


def test_admin_page_has_dashboard_and_audit(admin_client):
    html = admin_client.get("/admin").text
    for marker in (
        'id="sec-dashboard"',
        'id="dashKpi"',
        'id="dashTrend"',
        'id="dashAbnormal"',
        'id="sec-audit"',
        'id="auditTable"',
        "/static/charts.js",
    ):
        assert marker in html, f"管理后台缺少 {marker}（导航点不到或图表渲染不出来）"


def test_consult_desk_rail_keeps_history_only(consult_client):
    """左栏只放「历史会话 / 最近提问」；能力目录与资料缺口移到个人后台。"""
    html = consult_client.get("/").text
    assert 'id="sessionList"' in html and 'id="historyList"' in html
    assert 'id="capList"' not in html, "能力目录应移到 /report，不该继续挤在左栏"
    assert 'id="gapList"' not in html, "资料缺口应移到 /report，不该继续挤在左栏"
    assert 'href="/report#' in html, "咨询台缺少个人后台入口"


def test_report_page_has_consultant_backend_sections(consult_client):
    html = consult_client.get("/report").text
    for marker in (
        'data-section="report"',
        'data-section="questions"',
        'data-section="gaps"',
        'data-section="caps"',
        'id="sec-questions"',
        'id="sec-gaps"',
        'id="sec-caps"',
    ):
        assert marker in html, f"个人后台缺少 {marker}"


def test_dashboard_payload_shape(consult_client):
    """前端按这些字段渲染；字段改名会让页面静默空白。"""
    body = consult_client.get("/api/v1/report/dashboard").json()
    assert {"kpi", "trend", "top_questions", "votes", "intents", "abnormal", "gaps", "baseline"} <= set(body)
    assert {"visits", "asks", "up", "down", "abnormal", "gaps_open"} <= set(body["kpi"])
    assert {"up", "down", "up_rate"} <= set(body["votes"])
    assert {"date", "visits", "asks"} <= set(body["trend"][0])
    assert {"question", "count"} <= set(body["top_questions"][0])
    assert {"summary", "top"} <= set(body["gaps"])


def test_dashboard_for_consultant_is_self_scope(consult_client):
    body = consult_client.get("/api/v1/report/dashboard").json()
    assert body["readonly"] is True
    assert body["scope"] == "self"
    assert body["baseline"] is True
    assert len(body["trend"]) == 7
    assert body["kpi"]["visits"] > 0


def test_consultant_cannot_write_config_or_knowledge(consult_client, pdf_dir):
    """报表只读：配置与知识库都改不了（403 由权限表保证）。"""
    assert consult_client.put("/api/v1/ops/config", json={"retrieval_top_k": 9}).status_code == 403
    assert consult_client.post("/api/v1/ops/config/reset").status_code == 403
    assert consult_client.post("/api/v1/ops/knowledge/upload?filename=a.pdf", content=b"%PDF").status_code == 403
    assert consult_client.delete("/api/v1/ops/knowledge/a.pdf").status_code == 403
    assert consult_client.post("/api/v1/ops/knowledge/ingest", json={"reset": False}).status_code == 403
    assert consult_client.get("/api/v1/admin/audit").status_code == 403


def test_admin_dashboard_scope_all(admin_client):
    body = admin_client.get("/api/v1/report/dashboard").json()
    assert body["scope"] == "all"
    assert body["readonly"] is True


# ---------------- 接口：权限审计 ----------------
def test_audit_records_upload_and_delete(maint_client, pdf_dir):
    upload = maint_client.post("/api/v1/ops/knowledge/upload?filename=审计文献.pdf", content=b"%PDF-1.4")
    assert upload.status_code == 200

    # 审计查询归系统管理员；维护人员只有写动作留痕的义务，没有查看权限
    assert maint_client.get("/api/v1/admin/audit").status_code == 403

    items = _audit_items_via_store()
    uploads = [i for i in items if i["action"] == "upload" and i["target"] == "审计文献.pdf"]
    assert uploads and uploads[0]["actor"] == "maint"
    assert uploads[0]["role_label"] == "系统维护人员"

    removed = maint_client.delete("/api/v1/ops/knowledge/审计文献.pdf")
    assert removed.status_code == 200
    items = _audit_items_via_store()
    deletes = [i for i in items if i["action"] == "delete" and i["target"] == "审计文献.pdf"]
    assert deletes and deletes[0]["actor"] == "maint"


def test_audit_endpoint_for_admin(admin_client, maint_client, pdf_dir):
    maint_client.post("/api/v1/ops/knowledge/upload?filename=审计二.pdf", content=b"%PDF-1.4")

    body = admin_client.get("/api/v1/admin/audit?limit=20").json()
    assert body["items"]
    assert any(item["target"] == "审计二.pdf" and item["action"] == "upload" for item in body["items"])
    assert {a["key"] for a in body["actions"]} >= {"upload", "delete", "ingest"}
    # 审计只读：没有删除审计的接口
    assert admin_client.delete("/api/v1/admin/audit").status_code in {404, 405}


def _audit_items_via_store() -> list[dict]:
    from contexts.medical_qa.infrastructure.audit_store import get_audit_store

    return get_audit_store().recent(limit=100)


# ---------------- 接口：回答反馈 ----------------
def test_feedback_increments_votes(consult_client):
    before = consult_client.get("/api/v1/report/dashboard").json()["votes"]["up"]
    ok = consult_client.post("/api/v1/feedback", json={"question": "百日咳有哪些症状", "vote": "up"})
    assert ok.status_code == 200
    after = consult_client.get("/api/v1/report/dashboard").json()["votes"]["up"]
    assert after == before + 1


def test_feedback_rejects_unknown_vote(consult_client):
    assert consult_client.post("/api/v1/feedback", json={"question": "x", "vote": "meh"}).status_code == 422


# ---------------- 接口：资料缺口 ----------------
def test_gap_submit_merge_and_resolve(consult_client, maint_client):
    question = "长期熬夜后心悸，需要做哪些检查"
    first = consult_client.post("/api/v1/gaps", json={"question": question, "note": "缺检查项目清单"})
    assert first.status_code == 200
    second = consult_client.post("/api/v1/gaps", json={"question": question})
    assert second.status_code == 200
    assert second.json()["gap"]["count"] >= 2, "同一问题重复提交只累加次数"

    mine = consult_client.get("/api/v1/gaps?status=open").json()
    assert mine["scope"] == "self"
    rows = [g for g in mine["gaps"] if g["question"] == question]
    assert rows and rows[0]["status"] == "open"

    # 维护人员能看到全部并归档
    all_gaps = maint_client.get("/api/v1/gaps?status=open").json()
    assert all_gaps["scope"] == "all"
    target = next(g for g in all_gaps["gaps"] if g["question"] == question)
    resolved = maint_client.post(f"/api/v1/gaps/{target['id']}/resolve")
    assert resolved.status_code == 200

    after = consult_client.get("/api/v1/gaps?status=open").json()
    assert all(g["question"] != question for g in after["gaps"]), "归档后不再出现在待补清单"


def test_consultant_cannot_resolve_gap(consult_client):
    consult_client.post("/api/v1/gaps", json={"question": "只能提交不能归档的问题"})
    rows = consult_client.get("/api/v1/gaps?status=open").json()["gaps"]
    target = next(g for g in rows if g["question"] == "只能提交不能归档的问题")
    assert consult_client.post(f"/api/v1/gaps/{target['id']}/resolve").status_code == 403


def test_gap_scope_isolated_between_consultants(consult_client, maint_client):
    secret = "维护人员自己提的缺口不该出现在咨询人员清单里"
    assert maint_client.post("/api/v1/gaps", json={"question": secret}).status_code == 200
    mine = consult_client.get("/api/v1/gaps?status=all").json()
    assert all(g["question"] != secret for g in mine["gaps"]), "咨询人员只能看到自己的缺口"


def test_gap_requires_login(anon_client):
    assert anon_client.get("/api/v1/gaps").status_code == 401
    assert anon_client.post("/api/v1/gaps", json={"question": "x"}).status_code == 401

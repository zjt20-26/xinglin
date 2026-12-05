"""历史会话批量删除的权限口径。

- 咨询人员只能删自己的（拿别人的 id 来删，removed=0，数据不动）；
- 管理员能删任意账号的会话，并且要在权限审计里留痕；
- 未登录不能删；空 ids 视为非法请求。

主题相关的资源检查在 ``test_ui.py``。
"""
from __future__ import annotations

from contexts.medical_qa.infrastructure.activity_store import get_activity_store


def _seed(username: str, ids: list[str]) -> None:
    store = get_activity_store()
    for sid in ids:
        store.record_qa(username, sid, f"问题 {sid}", status="ok", body=f"回答 {sid}")


def test_bulk_delete_own_sessions(consult_client):
    ids = ["sessdel00000001", "sessdel00000002"]
    _seed("consult", ids)

    resp = consult_client.post("/api/v1/activity/sessions/delete", json={"ids": ids})
    assert resp.status_code == 200
    assert resp.json()["removed"] == 2

    rest = consult_client.get("/api/v1/activity/sessions").json()
    assert all(row["id"] not in ids for row in rest), "删掉的会话不该再出现在列表里"


def test_consult_cannot_delete_other_account(consult_client):
    _seed("maint", ["sessadmin000001"])

    resp = consult_client.post(
        "/api/v1/activity/sessions/delete", json={"ids": ["sessadmin000001"]}
    )
    assert resp.status_code == 200
    assert resp.json()["removed"] == 0, "别人的会话删不动"
    assert get_activity_store().get_session("maint", "sessadmin000001") is not None


def test_admin_can_delete_any_account_and_leaves_audit(admin_client):
    _seed("maint", ["sessadmin000002"])

    resp = admin_client.post(
        "/api/v1/admin/activity/maint/sessions/delete", json={"ids": ["sessadmin000002"]}
    )
    assert resp.status_code == 200
    assert resp.json()["removed"] == 1
    assert get_activity_store().get_session("maint", "sessadmin000002") is None

    audit = admin_client.get("/api/v1/admin/audit?action=history_delete").json()
    assert any(
        item["action"] == "history_delete" and item["actor"] == "admin" for item in audit["items"]
    ), "管理员删别人的问答记录必须留痕"


def test_consult_cannot_use_admin_delete(consult_client):
    resp = consult_client.post(
        "/api/v1/admin/activity/maint/sessions/delete", json={"ids": ["sessadmin000003"]}
    )
    assert resp.status_code == 403


def test_delete_requires_login(anon_client):
    resp = anon_client.post("/api/v1/activity/sessions/delete", json={"ids": ["sess00000001"]})
    assert resp.status_code == 401


def test_delete_rejects_empty_ids(consult_client):
    assert consult_client.post("/api/v1/activity/sessions/delete", json={"ids": []}).status_code == 422

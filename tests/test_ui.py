"""前端界面与能力目录测试。

分两层：
- 单元层（无外部依赖）：页面/静态资源可访问、能力目录纯函数、回答正文拆分；
- 集成层（需 Neo4j/Milvus）：/api/v1/capabilities 真实返回结构与知识规模。
"""
from __future__ import annotations

import re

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
def test_index_page_served(consult_client):
    r = consult_client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "杏林" in r.text
    assert "/static/app.js" in r.text and "/static/styles.css" in r.text


def test_anonymous_root_redirects_to_login(anon_client):
    r = anon_client.get("/", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"].startswith("/login")
    # 跟随跳转应落到登录页，而不是咨询台
    assert "登录" in anon_client.get("/").text


def test_login_page_served(anon_client):
    r = anon_client.get("/login")
    assert r.status_code == 200
    assert "/static/login.js" in r.text


def test_static_assets_served(anon_client):
    css = anon_client.get("/static/styles.css")
    assert css.status_code == 200 and ":root" in css.text
    js = anon_client.get("/static/app.js")
    assert js.status_code == 200 and "/api/v1/ask" in js.text
    for name in ("login.js", "console.js", "admin.js", "ops.js", "report.js", "charts.js", "theme.js"):
        assert anon_client.get("/static/" + name).status_code == 200, name
    # 改密已改为账号设置页的内联表单，弹窗组件不再存在
    assert anon_client.get("/static/password.js").status_code == 404


@pytest.mark.parametrize(
    ("page", "script"),
    [
        ("index.html", "app.js"),
        ("report.html", "report.js"),
        ("admin.html", "admin.js"),
        ("ops.html", "ops.js"),
    ],
)
def test_script_dom_ids_exist_in_page(anon_client, page, script):
    """脚本里 getElementById 的 id 必须存在于页面，否则启动即抛错、整页假死。"""
    js = anon_client.get("/static/" + script).text
    html = anon_client.get("/static/" + page).text
    needed = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    # 脚本自己 createElement 后赋 id 的情况不存在于本项目，可按静态 id 严格比对
    missing = sorted(i for i in needed if ('id="%s"' % i) not in html)
    assert not missing, f"{script} 引用了 {page} 中不存在的元素: {missing}"


def test_static_path_traversal_blocked(anon_client):
    r = anon_client.get("/static/../app.py")
    assert r.status_code in {404, 403}


def test_service_info(anon_client):
    body = anon_client.get("/api/v1/info").json()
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
        # 左栏点一次随机换一条：至少要有两个候选，否则"随机"没有意义
        assert len(item["examples"]) >= 2, f"{item['key']} 只有一条示例，无法随机"


def test_index_has_session_history_block(consult_client):
    html = consult_client.get("/").text
    assert "历史会话" in html
    assert 'id="sessionList"' in html
    assert 'id="whoami"' in html and 'id="logout"' in html


def test_index_has_collapsible_example_collection(consult_client):
    """「能问什么」在首页就能展开/收起（示例问法与能力清单只保留这一处）。"""
    html = consult_client.get("/").text
    for marker in ('id="caps"', 'id="capsToggle"', 'id="capsBody"', 'id="capsGroups"'):
        assert marker in html, f"首页缺少 {marker}"
    assert "能问什么" in html
    # 两者内容重叠，不允许再出现第二个示例问法模块或能力清单
    assert 'id="examples"' not in html
    assert 'id="capsList"' not in html

    js = consult_client.get("/static/app.js").text
    assert "xl:caps:open" in js, "展开/收起状态要记住"
    assert "groupedExamples" in js and "capsGroups" in js


def test_index_sidebar_entries_are_cards(consult_client):
    """左栏后台入口是带副标题的卡片，不是一列裸链接。"""
    html = consult_client.get("/").text
    assert 'class="rail-nav"' in html
    assert 'class="rail-item"' in html
    assert "rail-item-sub" in html and "rail-arrow" in html
    assert 'href="/report#gaps"' in html and 'href="/report#account"' in html


def test_app_js_persists_conversation(anon_client):
    js = anon_client.get("/static/app.js").text
    # 当前会话草稿落 localStorage（按账号分桶），刷新/重开页面才看得到刚才聊到哪
    assert "xl:thread:" in js
    assert "renderThread" in js
    # 历史会话改由服务端按账号存（换浏览器/换设备仍可见），左栏只负责渲染
    assert "/api/v1/activity/sessions" in js
    # 历史会话条目要显示时间与问数
    assert "sess-meta" in js and "问</span>" in js


def test_consult_sidebar_can_collapse_with_new_chat(consult_client):
    """左栏可收起；「新对话」是左栏的显眼按钮；右上角只剩用户信息与退出。"""
    html = consult_client.get("/").text
    assert 'id="sidebarToggle"' in html, "缺少左栏收起按钮"
    assert 'class="new-chat"' in html and 'id="newSession"' in html, "「新对话」应做成左栏主按钮"

    topbar_right = html.split('<div class="topbar-right">')[1].split("</div>")[0]
    assert 'id="whoami"' in topbar_right and 'id="logout"' in topbar_right
    for moved in ("修改密码", "新对话", "报表", "管理后台"):
        assert moved not in topbar_right, f"{moved} 应移到左栏"


def test_history_batch_delete_ui(consult_client):
    html = consult_client.get("/").text
    for marker in ('id="historyManage"', 'id="historyActions"', 'id="historyAll"', 'id="historyDelete"'):
        assert marker in html, f"历史会话缺少 {marker}"
    js = consult_client.get("/static/app.js").text
    assert "/api/v1/activity/sessions/delete" in js
    assert "xl:sidebar:collapsed" in js, "左栏收起状态要记住"


def test_admin_activity_section(admin_client):
    html = admin_client.get("/admin").text
    for marker in ('data-section="activity"', 'id="sec-activity"', 'id="activityTable"', 'id="activitySessionTable"'):
        assert marker in html, f"管理后台缺少 {marker}"
    js = admin_client.get("/static/admin.js").text
    assert "/api/v1/admin/activity/" in js and "sessions/delete" in js


def test_theme_assets_available_everywhere(anon_client):
    js = anon_client.get("/static/theme.js")
    assert js.status_code == 200 and "xl:theme" in js.text
    for page in ("index.html", "report.html", "admin.html", "ops.html", "login.html"):
        html = anon_client.get("/static/" + page).text
        assert 'src="/static/theme.js"' in html, f"{page} 未引入主题脚本"
        # 首屏脚本必须在样式表之前定好主题，否则暗色会闪白
        assert "prefers-color-scheme: dark" in html, f"{page} 缺少防闪白内联脚本"
        assert html.index("prefers-color-scheme") < html.index("/static/styles.css"), page


def test_dark_theme_variables(anon_client):
    css = anon_client.get("/static/styles.css").text
    assert '[data-theme="dark"]' in css
    assert "color-scheme: dark" in css
    for token in ("--bubble", "--hover", "--brand-ink", "--toast-bg", "--note-text"):
        assert token + ":" in css, f"暗色改造缺少变量 {token}"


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
def test_capabilities_endpoint_live(consult_client):
    r = consult_client.get("/api/v1/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert len(body["intents"]) >= 18
    assert body["categories"]
    assert body["examples"]
    assert body["knowledge"].get("literature_chunks", 0) >= 0
    # 每个条目都能渲染出中文主体类型
    assert all(item["subject"] for item in body["intents"])

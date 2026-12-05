/* 管理后台：服务概览、账号、知识规模、文献入库、异常记录。 */
(() => {
  "use strict";

  const { api, esc, toast, loadMe, bindLogout, fmtTime, initNav, apiErrorHint } = window.XL;
  const XLC = window.XLC;
  const ROLE_LABEL = { consultant: "咨询人员", admin: "系统管理员", maintainer: "系统维护人员" };

  const userBody = document.querySelector("#userTable tbody");
  const incidentBody = document.querySelector("#incidentTable tbody");
  const abnormalBody = document.querySelector("#dashAbnormal tbody");
  const auditBody = document.querySelector("#auditTable tbody");
  let currentUser = null;
  let auditActionsFilled = false;

  // ---------------- 统计大盘 ----------------
  async function loadDashboard() {
    const kpiTarget = document.getElementById("dashKpi");
    const banner = document.getElementById("dashBanner");
    try {
      const data = await api("/api/v1/report/dashboard");
      const kpi = data.kpi || {};
      const votes = data.votes || {};
      const gapSummary = (data.gaps || {}).summary || {};

      XLC.kpi(kpiTarget, [
        {
          label: "近 7 天访问量",
          value: Number(kpi.visits || 0).toLocaleString("zh-CN"),
          sub: "今日 " + Number(kpi.today_visits || 0).toLocaleString("zh-CN"),
        },
        {
          label: "近 7 天提问量",
          value: Number(kpi.asks || 0).toLocaleString("zh-CN"),
          sub: "今日 " + Number(kpi.today_asks || 0).toLocaleString("zh-CN"),
        },
        {
          label: "点赞（有用）",
          value: Number(votes.up || 0).toLocaleString("zh-CN"),
          sub: "好评率 " + Number(votes.up_rate || 0).toFixed(1) + "%",
          tone: "good",
        },
        {
          label: "踩（没用）",
          value: Number(votes.down || 0).toLocaleString("zh-CN"),
          sub: "疑似不准确的直接反馈",
          tone: "bad",
        },
        {
          label: "异常回答",
          value: Number(kpi.abnormal || 0).toLocaleString("zh-CN"),
          sub: "依据不足 / 降级 / 失败",
          tone: "warn",
        },
        {
          label: "未归档资料缺口",
          value: Number(gapSummary.open || 0).toLocaleString("zh-CN"),
          sub: "累计 " + Number(gapSummary.questions || 0) + " 次提问未答上",
          tone: "warn",
        },
      ]);

      XLC.trend(document.getElementById("dashTrend"), data.trend);
      XLC.bars(
        document.getElementById("dashQuestions"),
        (data.top_questions || []).map((q) => ({ label: q.question, value: q.count }))
      );
      XLC.bars(
        document.getElementById("dashIntents"),
        (data.intents || []).map((it) => ({ label: it.label, value: it.count }))
      );
      XLC.stack(document.getElementById("dashVotes"), [
        { label: "有用", value: Number(votes.up || 0), tone: "ok" },
        { label: "没用", value: Number(votes.down || 0), tone: "bad" },
      ]);

      const abnormal = data.abnormal || [];
      abnormalBody.innerHTML = abnormal.length
        ? abnormal
            .map(
              (row) =>
                "<tr><td>" + esc(row.time) + "</td>" +
                '<td title="' + esc(row.question) + '">' + esc(row.question) + "</td>" +
                '<td class="' + (row.status === "insufficient" || row.status === "failed" ? "bad" : "warn") + '">' +
                esc(row.status_label) + "</td>" +
                "<td>" + esc(row.intent || "—") + "</td>" +
                "<td>" + esc(row.username || "—") + "</td>" +
                "<td>" + esc(row.detail || "—") + "</td></tr>"
            )
            .join("")
        : '<tr><td colspan="6" class="muted">暂无异常记录</td></tr>';

      banner.hidden = !data.baseline;
      if (data.baseline) {
        banner.innerHTML =
          "<span><strong>含演示基线数据。</strong>首次部署还没有历史流量，访问 / 提问 / 点赞与 5 条异常样例为预置基线，"
          + "用于把图表形状展示出来；真实数据在其上累加，不做覆盖。</span>";
      }
      document.getElementById("dashGenerated").textContent = data.generated_at
        ? "生成于 " + data.generated_at
        : "";
    } catch (err) {
      kpiTarget.innerHTML = '<p class="bad">' + esc(apiErrorHint(err)) + "</p>";
    }
  }

  // ---------------- 权限审计 ----------------
  async function loadAudit() {
    const filter = document.getElementById("auditFilter");
    const query = filter.value ? "&action=" + encodeURIComponent(filter.value) : "";
    try {
      const data = await api("/api/v1/admin/audit?limit=200" + query);
      if (!auditActionsFilled) {
        (data.actions || []).forEach((item) => {
          const option = document.createElement("option");
          option.value = item.key;
          option.textContent = item.label;
          filter.appendChild(option);
        });
        auditActionsFilled = true;
      }
      const items = data.items || [];
      auditBody.innerHTML = items.length
        ? items
            .map(
              (row) =>
                "<tr><td>" + esc(row.time) + "</td>" +
                "<td><code>" + esc(row.actor) + "</code></td>" +
                "<td>" + esc(row.role_label || "—") + "</td>" +
                "<td>" + esc(row.action_label || row.action) + "</td>" +
                "<td>" + esc(row.target) + "</td>" +
                "<td>" + esc(row.detail || "—") + "</td></tr>"
            )
            .join("")
        : '<tr><td colspan="6" class="muted">暂无审计记录（上传/删除文献、入库、改检索参数后会出现在这里）</td></tr>';
    } catch (err) {
      auditBody.innerHTML = '<tr><td colspan="6" class="bad">' + esc(apiErrorHint(err)) + "</td></tr>";
    }
  }

  // ---------------- 用户动态（管理员可见全部账号，可批量删除会话） ----------------
  const activityBody = document.querySelector("#activityTable tbody");
  const adminSessionBody = document.querySelector("#activitySessionTable tbody");
  const pickedSessions = new Set();
  let activityUser = "";
  let activityDisplay = "";

  function updateActivityPicked() {
    const deleteBtn = document.getElementById("activityDelete");
    const allBtn = document.getElementById("activityAll");
    const hint = document.getElementById("activityHint");
    const boxes = adminSessionBody.querySelectorAll('input[type="checkbox"]');
    if (deleteBtn) deleteBtn.disabled = pickedSessions.size === 0;
    if (allBtn) {
      allBtn.textContent =
        pickedSessions.size > 0 && pickedSessions.size >= boxes.length ? "取消全选" : "全选";
    }
    if (hint) {
      hint.textContent = pickedSessions.size ? "已选 " + pickedSessions.size + " 段，删除后不可恢复" : "";
    }
  }

  function sessionDetailHtml(session) {
    const rows = (session.messages || []).map((msg) =>
      msg.role === "user"
        ? '<p class="d-q">问：' + esc(msg.text || "") + "</p>"
        : '<p class="d-a">答：' + esc(msg.body || "") + "</p>"
    );
    return '<div class="session-detail">' + (rows.join("") || '<p class="muted">无内容</p>') + "</div>";
  }

  async function loadActivityOverview() {
    try {
      const rows = await api("/api/v1/admin/activity");
      activityBody.innerHTML = rows.length
        ? rows
            .map(
              (row) =>
                "<tr><td><code>" + esc(row.username) + "</code></td>" +
                "<td>" + esc(row.display_name || "—") + "</td>" +
                "<td>" + esc(row.role_label || "—") +
                (row.disabled ? ' <span class="badge-soft">已停用</span>' : "") + "</td>" +
                "<td>" + esc(row.sessions ?? 0) + "</td>" +
                "<td>" + esc(row.questions ?? 0) + "</td>" +
                "<td>" + esc(row.last_active || "—") + "</td>" +
                '<td><button class="btn-ghost" type="button" data-activity="' + esc(row.username) +
                '" data-name="' + esc(row.display_name || row.username) + '">查看会话</button></td></tr>'
            )
            .join("")
        : '<tr><td colspan="7" class="muted">暂无账号</td></tr>';
    } catch (err) {
      activityBody.innerHTML = '<tr><td colspan="7" class="bad">' + esc(apiErrorHint(err)) + "</td></tr>";
    }
  }

  async function openActivity(username, display) {
    activityUser = username;
    activityDisplay = display || username;
    pickedSessions.clear();
    document.getElementById("activityDetail").hidden = false;
    document.getElementById("activityWho").textContent = activityDisplay + " 的会话";
    adminSessionBody.innerHTML = '<tr><td colspan="5" class="muted">加载中…</td></tr>';
    try {
      const data = await api("/api/v1/admin/activity/" + encodeURIComponent(username));
      const sessions = data.sessions || [];
      adminSessionBody.innerHTML = sessions.length
        ? sessions
            .map(
              (s) =>
                '<tr><td><input type="checkbox" data-sid="' + esc(s.id) + '" aria-label="选择该会话"></td>' +
                "<td>" + esc(s.title || "未命名会话") + "</td>" +
                "<td>" + esc(fmtTime(s.updated_at)) + "</td>" +
                "<td>" + esc(s.questions || 0) + "</td>" +
                '<td><button class="btn-ghost" type="button" data-open="' + esc(s.id) + '">查看内容</button></td></tr>'
            )
            .join("")
        : '<tr><td colspan="5" class="muted">该账号还没有会话记录</td></tr>';
      updateActivityPicked();
    } catch (err) {
      adminSessionBody.innerHTML = '<tr><td colspan="5" class="bad">' + esc(apiErrorHint(err)) + "</td></tr>";
    }
  }

  async function deleteActivitySessions() {
    if (!activityUser || !pickedSessions.size) return;
    const ids = Array.from(pickedSessions);
    if (!window.confirm("删除 " + activityDisplay + " 选中的 " + ids.length + " 段会话？删除后不可恢复。")) return;
    const btn = document.getElementById("activityDelete");
    if (btn) btn.disabled = true;
    try {
      const res = await api(
        "/api/v1/admin/activity/" + encodeURIComponent(activityUser) + "/sessions/delete",
        { method: "POST", body: { ids } }
      );
      toast(res.message || "已删除");
      await openActivity(activityUser, activityDisplay);
      loadActivityOverview();
    } catch (err) {
      toast(apiErrorHint(err), "error");
      if (btn) btn.disabled = false;
    }
  }

  activityBody.addEventListener("click", (event) => {
    const btn = event.target.closest("button[data-activity]");
    if (!btn) return;
    openActivity(btn.dataset.activity, btn.dataset.name);
  });

  adminSessionBody.addEventListener("change", (event) => {
    const box = event.target.closest('input[type="checkbox"][data-sid]');
    if (!box) return;
    if (box.checked) pickedSessions.add(box.dataset.sid);
    else pickedSessions.delete(box.dataset.sid);
    updateActivityPicked();
  });

  adminSessionBody.addEventListener("click", async (event) => {
    const btn = event.target.closest("button[data-open]");
    if (!btn) return;
    const row = btn.closest("tr");
    const next = row.nextElementSibling;
    if (next && next.classList.contains("detail-row")) {
      next.remove();
      return;
    }
    btn.disabled = true;
    try {
      const session = await api(
        "/api/v1/admin/activity/" + encodeURIComponent(activityUser) + "/sessions/" + encodeURIComponent(btn.dataset.open)
      );
      const detail = document.createElement("tr");
      detail.className = "detail-row";
      detail.innerHTML = '<td colspan="5">' + sessionDetailHtml(session) + "</td>";
      row.parentNode.insertBefore(detail, row.nextSibling);
    } catch (err) {
      toast(apiErrorHint(err), "error");
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("refreshActivity").addEventListener("click", () => {
    loadActivityOverview();
    if (activityUser) openActivity(activityUser, activityDisplay);
    toast("已刷新");
  });
  document.getElementById("activityAll").addEventListener("click", () => {
    const boxes = Array.from(adminSessionBody.querySelectorAll('input[type="checkbox"][data-sid]'));
    const allPicked = boxes.length > 0 && pickedSessions.size >= boxes.length;
    pickedSessions.clear();
    if (!allPicked) boxes.forEach((box) => pickedSessions.add(box.dataset.sid));
    boxes.forEach((box) => {
      box.checked = !allPicked;
    });
    updateActivityPicked();
  });
  document.getElementById("activityDelete").addEventListener("click", () => deleteActivitySessions());

  // ---------------- 概览 ----------------
  async function loadOverview() {
    const target = document.getElementById("overview");
    try {
      const [health, stats, info] = await Promise.all([
        api("/health"),
        api("/api/v1/admin/stats"),
        api("/api/v1/info"),
      ]);
      const graph = stats.graph_entities || {};
      const total = Object.values(graph).reduce((sum, v) => sum + (typeof v === "number" ? v : 0), 0);
      target.innerHTML =
        '<div class="kv"><span>服务状态</span><strong class="' +
        (health.service === "ok" ? "ok" : "bad") +
        '">' + esc(health.service === "ok" ? "正常" : health.service === "partial" ? "部分依赖不可用" : "降级") +
        "</strong></div>" +
        '<div class="kv"><span>亚健康状态</span><strong>' + total.toLocaleString("zh-CN") + "</strong></div>" +
        '<div class="kv"><span>文献片段</span><strong>' + Number(stats.literature_chunks || 0).toLocaleString("zh-CN") + "</strong></div>" +
        '<div class="kv"><span>运行环境</span><strong>' + esc(stats.env || "—") + "</strong></div>" +
        '<div class="kv"><span>版本</span><strong>' + esc(info.version || "—") + "</strong></div>";

      document.getElementById("dataStats").innerHTML =
        '<div class="kv"><span>图谱实体总数</span><strong>' + total.toLocaleString("zh-CN") + "</strong></div>" +
        '<div class="kv"><span>文献向量片段</span><strong>' + Number(stats.literature_chunks || 0).toLocaleString("zh-CN") + "</strong></div>" +
        '<div class="kv"><span>固定问法</span><strong>' + Number(stats.intents || 0) + " 类</strong></div>";
    } catch (err) {
      target.innerHTML = '<p class="bad">' + esc(err.message) + "</p>";
    }
  }

  async function loadStats() {
    const target = document.getElementById("dataStats");
    try {
      const stats = await api("/api/v1/admin/stats");
      const graph = stats.graph_entities || {};
      const rows = Object.keys(graph)
        .filter((k) => typeof graph[k] === "number")
        .map((k) => '<div class="kv"><span>' + esc(k) + "</span><strong>" + graph[k].toLocaleString("zh-CN") + "</strong></div>");
      rows.push('<div class="kv"><span>文献向量片段</span><strong>' + Number(stats.literature_chunks || 0).toLocaleString("zh-CN") + "</strong></div>");
      target.innerHTML = rows.join("");
    } catch (err) {
      target.innerHTML = '<p class="bad">' + esc(err.message) + "</p>";
    }
  }

  // ---------------- 账号 ----------------
  function roleOptions(selected) {
    return Object.keys(ROLE_LABEL)
      .map((key) => '<option value="' + key + '"' + (key === selected ? " selected" : "") + ">" + ROLE_LABEL[key] + "</option>")
      .join("");
  }

  async function loadUsers() {
    try {
      const users = await api("/api/v1/admin/users");
      userBody.innerHTML = users
        .map((u) => {
          const self = currentUser && u.username === currentUser.username;
          return (
            "<tr>" +
            "<td><code>" + esc(u.username) + "</code>" + (self ? '<span class="tag">我</span>' : "") + "</td>" +
            "<td>" + esc(u.display_name) + "</td>" +
            '<td><select data-act="role" data-user="' + esc(u.username) + '"' + (self ? " disabled" : "") + ">" +
            roleOptions(u.role) + "</select></td>" +
            "<td>" + (u.disabled ? '<span class="bad">已停用</span>' : '<span class="ok">启用</span>') + "</td>" +
            "<td>" + esc(fmtTime(u.last_login_at)) + "</td>" +
            '<td class="row-actions">' +
            '<button class="btn-ghost" data-act="toggle" data-user="' + esc(u.username) + '" data-disabled="' + (u.disabled ? "1" : "0") + '">' +
            (u.disabled ? "启用" : "停用") + "</button>" +
            '<button class="btn-ghost" data-act="reset" data-user="' + esc(u.username) + '">重置密码</button>' +
            "</td></tr>"
          );
        })
        .join("");
      if (!users.length) userBody.innerHTML = '<tr><td colspan="6" class="muted">暂无账号</td></tr>';
    } catch (err) {
      userBody.innerHTML = '<tr><td colspan="6" class="bad">' + esc(err.message) + "</td></tr>";
    }
  }

  async function patchUser(username, payload) {
    try {
      await api("/api/v1/admin/users/" + encodeURIComponent(username), { method: "PATCH", body: payload });
      toast("已更新 " + username);
      await loadUsers();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  userBody.addEventListener("click", async (event) => {
    const btn = event.target.closest("button[data-act]");
    if (!btn) return;
    const username = btn.dataset.user;
    if (btn.dataset.act === "toggle") {
      const disabling = btn.dataset.disabled !== "1";
      if (disabling && !window.confirm("停用后 " + username + " 将立即掉线且无法登录，确定？")) return;
      await patchUser(username, { disabled: disabling });
    }
    if (btn.dataset.act === "reset") {
      const password = window.prompt("为 " + username + " 设置新密码（至少 8 位）");
      if (!password) return;
      if (password.length < 8) {
        toast("密码至少 8 位", "error");
        return;
      }
      if (!window.confirm("重置后该账号已登录的设备会立即失效，确定？")) return;
      await patchUser(username, { password });
    }
  });

  userBody.addEventListener("change", async (event) => {
    const select = event.target.closest('select[data-act="role"]');
    if (!select) return;
    await patchUser(select.dataset.user, { role: select.value });
  });

  document.getElementById("createUserForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.target;
    const hint = document.getElementById("userHint");
    const payload = {
      username: form.username.value.trim(),
      display_name: form.display_name.value.trim(),
      role: form.role.value,
      password: form.password.value,
    };
    try {
      await api("/api/v1/admin/users", { method: "POST", body: payload });
      hint.textContent = "已创建账号 " + payload.username;
      hint.className = "hint ok-text";
      form.reset();
      await loadUsers();
    } catch (err) {
      hint.textContent = err.message;
      hint.className = "hint bad";
    }
  });

  // ---------------- 异常 ----------------
  async function loadIncidents() {
    try {
      const items = await api("/api/v1/admin/incidents?limit=100");
      incidentBody.innerHTML = items.length
        ? items
            .map(
              (i) =>
                "<tr><td>" + esc(i.time) + "</td>" +
                '<td class="' + (i.status >= 500 ? "bad" : "warn") + '">' + i.status + "</td>" +
                "<td><code>" + esc(i.code) + "</code></td>" +
                "<td>" + esc(i.path) + "</td>" +
                "<td>" + esc(i.message) + "</td>" +
                "<td><code>" + esc(i.trace_id) + "</code></td></tr>"
            )
            .join("")
        : '<tr><td colspan="6" class="muted">暂无异常记录</td></tr>';
    } catch (err) {
      incidentBody.innerHTML = '<tr><td colspan="6" class="bad">' + esc(err.message) + "</td></tr>";
    }
  }

  document.getElementById("refreshIncidents").addEventListener("click", () => {
    loadIncidents();
    toast("已刷新");
  });
  document.getElementById("clearIncidents").addEventListener("click", async () => {
    if (!window.confirm("确定清空异常记录？清空后无法恢复。")) return;
    try {
      await api("/api/v1/admin/incidents", { method: "DELETE" });
      toast("异常记录已清空");
      await loadIncidents();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // ---------------- 入库 ----------------
  document.getElementById("ingestBtn").addEventListener("click", async () => {
    const reset = document.getElementById("ingestReset").checked;
    const hint = document.getElementById("ingestHint");
    if (!window.confirm(reset ? "将先清空现有文献库再全量入库（约 1~2 分钟），期间检索结果会为空。确定继续？" : "开始增量入库？")) {
      return;
    }
    const btn = document.getElementById("ingestBtn");
    btn.disabled = true;
    hint.textContent = "正在入库，请勿关闭页面…";
    hint.className = "hint";
    try {
      const report = await api("/api/v1/admin/ingest", { method: "POST", body: { reset } });
      hint.textContent =
        "完成：" + report.files + " 个文件 / " + report.chunks + " 个切片，写入 " +
        report.written + "，耗时 " + report.elapsed_seconds + " 秒" +
        (report.errors && report.errors.length ? "；错误 " + report.errors.length + " 条" : "");
      hint.className = "hint ok-text";
      await loadStats();
    } catch (err) {
      hint.textContent = err.message;
      hint.className = "hint bad";
    } finally {
      btn.disabled = false;
    }
  });

  // ---------------- 事件 ----------------
  document.getElementById("refreshOverview").addEventListener("click", () => {
    loadOverview();
    toast("已刷新");
  });
  document.getElementById("refreshUsers").addEventListener("click", () => {
    loadUsers();
    toast("已刷新");
  });
  document.getElementById("refreshStats").addEventListener("click", () => {
    loadStats();
    toast("已刷新");
  });
  document.getElementById("refreshDashboard").addEventListener("click", () => {
    loadDashboard();
    toast("已刷新");
  });
  document.getElementById("refreshAudit").addEventListener("click", () => {
    loadAudit();
    toast("已刷新");
  });
  document.getElementById("auditFilter").addEventListener("change", () => loadAudit());

  // ---------------- 启动 ----------------
  (async () => {
    bindLogout();
    initNav("overview");
    currentUser = await loadMe();
    await Promise.all([
      loadOverview(),
      loadUsers(),
      loadStats(),
      loadIncidents(),
      loadDashboard(),
      loadAudit(),
      loadActivityOverview(),
    ]);
  })();
})();

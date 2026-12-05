/* 咨询人员后台：统计报表 / 最近提问 / 资料缺口 / 能力目录。
   约束：本页除「提交资料缺口」外全部只读；能力目录与最近提问都在这里观察，不再挤在咨询台左栏。 */
(() => {
  "use strict";

  const { api, esc, toast, loadMe, bindLogout, initNav, apiErrorHint } = window.XL;
  const XLC = window.XLC;

  const GAP_SOURCE = { auto: "系统识别", manual: "我提交的" };

  // ---------------- 统计报表 ----------------
  function fillAbnormal(rows) {
    const body = document.querySelector("#abnormalTable tbody");
    if (!rows || !rows.length) {
      body.innerHTML = '<tr><td colspan="5" class="muted">暂无异常记录</td></tr>';
      return;
    }
    body.innerHTML = rows
      .map(
        (row) =>
          "<tr><td>" + esc(row.time) + "</td>" +
          "<td>" + esc(row.question) + "</td>" +
          '<td class="' + (row.status === "insufficient" || row.status === "failed" ? "bad" : "warn") + '">' +
          esc(row.status_label) + "</td>" +
          "<td>" + esc(row.intent || "—") + "</td>" +
          "<td>" + esc(row.detail || "—") + "</td></tr>"
      )
      .join("");
  }

  /** 「回答有误」上报：与资料缺口分开，只看回答质量问题。 */
  function fillReports(rows, total) {
    const body = document.querySelector("#reportTable tbody");
    const count = document.getElementById("reportCount");
    if (count) count.textContent = total ? "（累计 " + total + " 条）" : "";
    if (!body) return;
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="4" class="muted">暂无上报</td></tr>';
      return;
    }
    body.innerHTML = rows
      .map(
        (row) =>
          "<tr><td>" + esc(row.time || "—") + "</td>" +
          "<td>" + esc(row.question || "—") + "</td>" +
          "<td>" + esc(row.detail || "—") + "</td>" +
          "<td>" + esc(row.username || "—") + "</td></tr>"
      )
      .join("");
  }

  async function loadDashboard() {
    const kpiTarget = document.getElementById("kpi");
    try {
      const data = await api("/api/v1/report/dashboard");
      const kpi = data.kpi || {};
      const votes = data.votes || {};
      const gaps = (data.gaps || {}).summary || {};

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
        { label: "点赞（有用）", value: Number(votes.up || 0).toLocaleString("zh-CN"), sub: "好评率 " + Number(votes.up_rate || 0).toFixed(1) + "%", tone: "good" },
        { label: "踩（没用）", value: Number(votes.down || 0).toLocaleString("zh-CN"), sub: "疑似不准确", tone: "bad" },
        { label: "异常回答", value: Number(kpi.abnormal || 0).toLocaleString("zh-CN"), sub: "全站 · 依据不足 / 降级 / 失败", tone: "warn" },
        { label: "待补资料缺口", value: Number(gaps.open || 0).toLocaleString("zh-CN"), sub: "累计 " + Number(gaps.questions || 0) + " 次未答上", tone: "warn" },
      ]);

      XLC.trend(document.getElementById("trend"), data.trend);
      XLC.bars(
        document.getElementById("questions"),
        (data.top_questions || []).map((q) => ({ label: q.question, value: q.count }))
      );
      XLC.bars(
        document.getElementById("intents"),
        (data.intents || []).map((it) => ({ label: it.label, value: it.count }))
      );
      XLC.stack(document.getElementById("votes"), [
        { label: "有用", value: Number(votes.up || 0), tone: "ok" },
        { label: "没用", value: Number(votes.down || 0), tone: "bad" },
      ]);

      fillAbnormal(data.abnormal || []);
      fillReports(data.reports || [], data.reports_total || 0);
      document.getElementById("generated").textContent = data.generated_at
        ? "生成于 " + data.generated_at + (data.baseline ? "（含演示基线数据）" : "")
        : "";
      document.getElementById("scopeHint").textContent =
        data.scope === "self"
          ? "指标为全站聚合；下方「我的异常回答」只显示你本人的记录"
          : "全站统计（含各账号的异常问题）";
    } catch (err) {
      kpiTarget.innerHTML = '<p class="bad">' + esc(apiErrorHint(err)) + "</p>";
    }
  }

  // ---------------- 最近提问 ----------------
  async function loadQuestions() {
    const body = document.querySelector("#questionTable tbody");
    try {
      const rows = await api("/api/v1/activity/questions?limit=50");
      if (!rows.length) {
        body.innerHTML = '<tr><td colspan="3" class="muted">还没有提问记录</td></tr>';
        return;
      }
      body.innerHTML = rows
        .map(
          (row) =>
            '<tr><td>' + esc(row.ts || "—") + "</td>" +
            '<td><a class="link" href="/?q=' + encodeURIComponent(row.question || "") + '">' +
            esc(row.question) + "</a></td>" +
            "<td>" + esc(row.session_title || "—") + "</td></tr>"
        )
        .join("");
    } catch (err) {
      body.innerHTML = '<tr><td colspan="3" class="bad">' + esc(apiErrorHint(err)) + "</td></tr>";
    }
  }

  // ---------------- 资料缺口 ----------------
  async function loadGaps() {
    const body = document.querySelector("#gapTable tbody");
    const hint = document.getElementById("gapHint");
    const showResolved = document.getElementById("gapShowResolved").checked;
    try {
      const data = await api("/api/v1/gaps?status=" + (showResolved ? "all" : "open"));
      const gaps = data.gaps || [];
      const summary = data.summary || {};
      body.innerHTML = gaps.length
        ? gaps
            .map(
              (gap) =>
                "<tr><td>" + esc(gap.last_ts || "—") + "</td>" +
                '<td><a class="link" href="/?q=' + encodeURIComponent(gap.question || "") + '">' +
                esc(gap.question) + "</a></td>" +
                "<td>" + esc(gap.count) + "</td>" +
                "<td>" + esc((gap.sources || []).map((s) => GAP_SOURCE[s] || s).join(" + ")) + "</td>" +
                '<td class="' + (gap.resolved ? "ok" : "warn") + '">' + (gap.resolved ? "已归档" : "待补资料") + "</td>" +
                '<td><a class="link" href="/?q=' + encodeURIComponent(gap.question || "") + '">再问一次</a></td></tr>'
            )
            .join("")
        : '<tr><td colspan="6" class="muted">暂无资料缺口</td></tr>';
      hint.className = "hint";
      hint.textContent =
        "待补 " + Number(summary.open || 0) + " 条（累计 " + Number(summary.questions || 0) +
        " 次未答上）· 已归档 " + Number(summary.resolved || 0) +
        " 条。补完资料由知识维护员在运维台归档。";
    } catch (err) {
      body.innerHTML = '<tr><td colspan="6" class="bad">' + esc(apiErrorHint(err)) + "</td></tr>";
    }
  }

  // ---------------- 能力目录 ----------------
  function shortName(name) {
    return String(name || "").replace(/^[^—]+—/, "");
  }

  async function loadCapabilities() {
    const target = document.getElementById("capGroups");
    try {
      const data = await api("/api/v1/capabilities");
      const intents = data.intents || [];
      const categories = data.categories || [];
      const groups = new Map();
      intents.forEach((it) => {
        const key = categories.includes(it.category) ? it.category : "其他";
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(it);
      });
      target.innerHTML = Array.from(groups.keys())
        .map(
          (group) =>
            '<div class="cap-group-block"><h3>' + esc(group) + "</h3><ul class=\"cap-rows\">" +
            groups
              .get(group)
              .map((it) => {
                const example = (it.examples || [])[0] || "";
                const href = example ? "/?q=" + encodeURIComponent(example) : "/";
                return (
                  '<li><span class="code">' + esc(String(it.code).padStart(2, "0")) + "</span>" +
                  '<span class="cap-name">' + esc(shortName(it.name)) + "</span>" +
                  (example ? '<a class="link" href="' + href + '">' + esc(example) + "</a>" : "") +
                  "</li>"
                );
              })
              .join("") +
            "</ul></div>"
        )
        .join("");
    } catch (err) {
      target.innerHTML = '<p class="bad">' + esc(apiErrorHint(err)) + "</p>";
    }
  }

  // ---------------- 事件 ----------------
  document.getElementById("gapShowResolved").addEventListener("change", () => loadGaps());
  // 刷新按钮贴着各自的面板（左栏不再放全局刷新）
  document.getElementById("refreshReport").addEventListener("click", () => {
    loadDashboard();
    toast("已刷新");
  });
  document.getElementById("refreshQuestions").addEventListener("click", () => {
    loadQuestions();
    toast("已刷新");
  });
  document.getElementById("refreshGaps").addEventListener("click", () => {
    loadGaps();
    toast("已刷新");
  });
  document.getElementById("refreshCaps").addEventListener("click", () => {
    loadCapabilities();
    toast("已刷新");
  });

  (async () => {
    bindLogout();
    initNav("report");
    await loadMe();
    await Promise.all([loadDashboard(), loadQuestions(), loadGaps(), loadCapabilities()]);
  })();
})();

/* 运维台：组件状态、版本、知识库文件与上传、缓存/索引、检索参数、检索探针。 */
(() => {
  "use strict";

  const { api, esc, toast, loadMe, bindLogout, fmtSize, initNav, renderHealth } = window.XL;

  function kv(label, value) {
    return '<div class="kv"><span>' + esc(label) + "</span><strong>" + esc(value) + "</strong></div>";
  }

  // ---------------- 状态 ----------------
  async function loadStatus() {
    try {
      const data = await api("/api/v1/ops/status");
      renderHealth(document.getElementById("health"), data.health);

      const graph = (data.knowledge && data.knowledge.graph) || {};
      const total = Object.values(graph).reduce((sum, v) => sum + (typeof v === "number" ? v : 0), 0);
      document.getElementById("runtime").innerHTML = [
        kv("图谱实体", total.toLocaleString("zh-CN")),
        kv("文献切片", Number((data.knowledge || {}).literature_chunks || 0).toLocaleString("zh-CN")),
        kv("文献文件", Number((data.knowledge || {}).pdf_files || 0) + " 篇"),
        kv("Top-K", data.retrieval.top_k),
        kv("向量阈值", data.retrieval.min_score),
        kv("关键词检索", data.retrieval.keyword_enabled ? "启用" : "停用"),
        kv("关键词覆盖率", data.retrieval.keyword_min_coverage),
      ].join("");

      document.getElementById("meta").innerHTML = [
        kv("版本", data.version),
        kv("环境", data.env),
        kv("大模型", data.models.llm),
        kv("模型地址", data.models.llm_base_url),
        kv("向量模型", data.models.embedding + "（" + data.models.embedding_dim + " 维）"),
        kv("监听", data.service.host + ":" + data.service.port + (data.service.reload ? "（热重载）" : "")),
      ].join("");
    } catch (err) {
      document.getElementById("runtime").innerHTML = '<p class="bad">' + esc(err.message) + "</p>";
    }
  }

  // ---------------- 知识库 ----------------
  async function loadFiles() {
    const body = document.querySelector("#fileTable tbody");
    try {
      const data = await api("/api/v1/ops/knowledge");
      document.getElementById("fileCount").textContent = "（" + data.files.length + " 篇）";
      body.innerHTML = data.files.length
        ? data.files
            .map(
              (f) =>
                "<tr><td>" + esc(f.name) + "</td><td>" + fmtSize(f.size) + "</td><td>" + esc(f.modified) + "</td>" +
                '<td><button class="btn-ghost" type="button" data-act="delete" data-file="' + esc(f.name) + '">删除</button></td></tr>'
            )
            .join("")
        : '<tr><td colspan="4" class="muted">还没有文献，先上传一篇</td></tr>';
    } catch (err) {
      body.innerHTML = '<tr><td colspan="4" class="bad">' + esc(err.message) + "</td></tr>";
    }
  }

  document.querySelector("#fileTable tbody").addEventListener("click", async (event) => {
    const btn = event.target.closest('button[data-act="delete"]');
    if (!btn) return;
    const name = btn.dataset.file;
    if (!window.confirm("删除《" + name + "》？文件会立即移除，索引中的片段要重新入库后才会消失。")) return;
    btn.disabled = true;
    try {
      const res = await api("/api/v1/ops/knowledge/" + encodeURIComponent(name), { method: "DELETE" });
      toast(res.message || "已删除");
      await loadFiles();
    } catch (err) {
      toast(err.message, "error");
      btn.disabled = false;
    }
  });

  // ---------------- 问题归集（咨询人员提交的资料缺口） ----------------
  const GAP_SOURCE = { auto: "系统识别", manual: "人工提交" };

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
                "<td>" + esc(gap.question) + "</td>" +
                "<td>" + esc(gap.count) + "</td>" +
                "<td>" + esc((gap.sources || []).map((s) => GAP_SOURCE[s] || s).join(" + ")) + "</td>" +
                "<td>" + esc((gap.actors || []).join("、") || "—") + "</td>" +
                '<td class="' + (gap.resolved ? "ok" : "warn") + '">' + (gap.resolved ? "已归档" : "待补资料") + "</td>" +
                "<td>" +
                (gap.resolved
                  ? '<span class="muted">—</span>'
                  : '<button class="btn-ghost" type="button" data-act="resolve" data-gap="' + esc(gap.id) + '">已补资料</button>') +
                "</td></tr>"
            )
            .join("")
        : '<tr><td colspan="7" class="muted">暂无资料缺口</td></tr>';
      hint.className = "hint";
      hint.textContent =
        "待补 " + Number(summary.open || 0) + " 条（累计 " + Number(summary.questions || 0) +
        " 次未答上）· 已归档 " + Number(summary.resolved || 0) + " 条";
    } catch (err) {
      body.innerHTML = '<tr><td colspan="7" class="bad">' + esc(err.message) + "</td></tr>";
    }
  }

  /** 「回答有误」上报：和资料缺口同页展示，但数据来自报表接口、口径独立。 */
  async function loadReports() {
    const body = document.querySelector("#reportTable tbody");
    if (!body) return;
    try {
      const data = await api("/api/v1/report/dashboard");
      const rows = data.reports || [];
      const count = document.getElementById("reportCount");
      if (count) count.textContent = data.reports_total ? "（累计 " + data.reports_total + " 条）" : "";
      body.innerHTML = rows.length
        ? rows
            .map(
              (row) =>
                "<tr><td>" + esc(row.time || "—") + "</td>" +
                "<td>" + esc(row.question || "—") + "</td>" +
                "<td>" + esc(row.detail || "—") + "</td>" +
                "<td>" + esc(row.username || "—") + "</td></tr>"
            )
            .join("")
        : '<tr><td colspan="4" class="muted">暂无上报</td></tr>';
    } catch (err) {
      body.innerHTML = '<tr><td colspan="4" class="bad">' + esc(err.message) + "</td></tr>";
    }
  }

  document.querySelector("#gapTable tbody").addEventListener("click", async (event) => {
    const btn = event.target.closest('button[data-act="resolve"]');
    if (!btn) return;
    const id = btn.dataset.gap;
    if (!window.confirm("确认这篇资料已经补齐、并且已经重新入库？归档后同类问题再次出现会重新打开。")) return;
    btn.disabled = true;
    try {
      const res = await api("/api/v1/gaps/" + encodeURIComponent(id) + "/resolve", { method: "POST" });
      toast(res.message || "已归档");
      await loadGaps();
    } catch (err) {
      toast(err.message, "error");
      btn.disabled = false;
    }
  });

  document.getElementById("pdfFile").addEventListener("change", (event) => {
    const file = event.target.files[0];
    const hint = document.getElementById("uploadHint");
    hint.className = "hint";
    hint.textContent = file ? "待上传：" + file.name + "（" + fmtSize(file.size) + "）" : "";
  });

  document.getElementById("uploadBtn").addEventListener("click", async () => {
    const input = document.getElementById("pdfFile");
    const file = input.files[0];
    const hint = document.getElementById("uploadHint");
    if (!file) {
      toast("请先选择 PDF 文件", "error");
      return;
    }
    if (!/\.pdf$/i.test(file.name)) {
      hint.className = "hint bad";
      hint.textContent = "只支持 PDF 文件";
      return;
    }
    const btn = document.getElementById("uploadBtn");
    btn.disabled = true;
    hint.className = "hint";
    hint.textContent = "上传中…";
    try {
      const res = await fetch(
        "/api/v1/ops/knowledge/upload?filename=" + encodeURIComponent(file.name),
        { method: "POST", body: file }
      );
      if (res.status === 401) {
        location.replace("/login?next=" + encodeURIComponent("/ops"));
        return;
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.message || "上传失败");
      hint.className = "hint ok-text";
      hint.textContent = data.message;
      input.value = "";
      await loadFiles();
    } catch (err) {
      hint.className = "hint bad";
      hint.textContent = err.message || "上传失败";
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("ingestNewBtn").addEventListener("click", async () => {
    const hint = document.getElementById("ingestHint");
    if (!window.confirm("将重新解析全部 PDF 并重建向量索引（约 1~2 分钟），期间检索结果可能为空。确定继续？")) {
      return;
    }
    const btn = document.getElementById("ingestNewBtn");
    btn.disabled = true;
    hint.className = "hint";
    hint.textContent = "正在入库，请勿关闭页面…";
    try {
      const report = await api("/api/v1/ops/knowledge/ingest", { method: "POST", body: { reset: true } });
      hint.className = "hint ok-text";
      hint.textContent =
        "完成：" + report.files + " 篇 / " + report.chunks + " 个切片，写入 " +
        report.written + " 条，耗时 " + report.elapsed_seconds + " 秒" +
        (report.errors && report.errors.length ? "；有 " + report.errors.length + " 条错误" : "");
      await Promise.all([loadFiles(), loadStatus()]);
    } catch (err) {
      hint.className = "hint bad";
      hint.textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  });

  // ---------------- 维护动作 ----------------
  document.getElementById("clearCache").addEventListener("click", async (event) => {
    if (!window.confirm("清空后所有问题都要重新检索与大模型生成，前几次会明显变慢。确定清空？")) return;
    const btn = event.currentTarget;
    btn.disabled = true;
    try {
      const res = await api("/api/v1/ops/cache/clear", { method: "POST" });
      toast(res.message || "缓存已清空");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("rebuildLexical").addEventListener("click", async (event) => {
    if (!window.confirm("重建会遍历全部切片（通常 1~3 秒，期间关键词检索短暂不可用）。确定重建？")) return;
    const btn = event.currentTarget;
    btn.disabled = true;
    btn.textContent = "重建中…";
    try {
      const res = await api("/api/v1/ops/lexical/rebuild", { method: "POST" });
      toast(res.message || "关键词索引已重建");
    } catch (err) {
      toast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "重建关键词索引";
    }
  });

  // ---------------- 检索参数 ----------------
  function renderConfig(data) {
    const form = document.getElementById("configForm");
    const fields = data.fields || {};
    form.innerHTML = Object.keys(fields)
      .map((key) => {
        const f = fields[key];
        const value = data.values[key];
        if (f.type === "bool") {
          return (
            '<label class="field check-field"><span>' + esc(f.label) + "</span>" +
            '<input type="checkbox" data-key="' + esc(key) + '"' + (value ? " checked" : "") + ">" +
            "<em>" + esc(f.help || "") + "</em></label>"
          );
        }
        const range = f.min != null ? "（" + f.min + " ~ " + f.max + "）" : "";
        return (
          '<label class="field"><span>' + esc(f.label) + '<small class="muted">' + range + "</small></span>" +
          '<input type="number" data-key="' + esc(key) + '" value="' + esc(value) + '"' +
          (f.min != null ? ' min="' + f.min + '"' : "") +
          (f.max != null ? ' max="' + f.max + '"' : "") +
          ' step="' + (f.step || (f.type === "int" ? 1 : "any")) + '">' +
          "<em>" + esc(f.help || "") + "</em></label>"
        );
      })
      .join("");
    document.getElementById("configHint").textContent = "";
  }

  function collectConfig() {
    const payload = {};
    document.querySelectorAll("#configForm [data-key]").forEach((input) => {
      payload[input.dataset.key] = input.type === "checkbox" ? input.checked : Number(input.value);
    });
    return payload;
  }

  async function loadConfig() {
    try {
      renderConfig(await api("/api/v1/ops/config"));
    } catch (err) {
      document.getElementById("configForm").innerHTML = '<p class="bad">' + esc(err.message) + "</p>";
    }
  }

  document.getElementById("saveConfig").addEventListener("click", async (event) => {
    const hint = document.getElementById("configHint");
    const btn = event.currentTarget;
    btn.disabled = true;
    try {
      const data = await api("/api/v1/ops/config", { method: "PUT", body: collectConfig() });
      renderConfig(data);
      hint.className = "hint ok-text";
      hint.textContent = "已保存并立即生效（重启后仍保留）";
      await loadStatus();
    } catch (err) {
      hint.className = "hint bad";
      hint.textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("resetConfig").addEventListener("click", async () => {
    if (!window.confirm("恢复为配置文件（.env）中的默认值？已保存的在线调整会丢失。")) return;
    const hint = document.getElementById("configHint");
    try {
      const data = await api("/api/v1/ops/config/reset", { method: "POST" });
      renderConfig(data);
      hint.className = "hint ok-text";
      hint.textContent = "已恢复默认参数";
      await loadStatus();
    } catch (err) {
      hint.className = "hint bad";
      hint.textContent = err.message;
    }
  });

  // ---------------- 检索探针 ----------------
  function renderProbe(target, hits) {
    if (!hits || !hits.length) {
      target.innerHTML = '<li class="muted">无命中</li>';
      return;
    }
    target.innerHTML = hits
      .map(
        (h) =>
          "<li><strong>" + esc(h.title) + "</strong>" +
          '<span class="muted"> p.' + h.page + " · " + Number(h.score).toFixed(3) + "</span>" +
          '<p class="muted">' + esc(h.snippet) + "</p></li>"
      )
      .join("");
  }

  document.getElementById("probeForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const query = event.target.query.value.trim();
    if (!query) return;
    const hint = document.getElementById("probeHint");
    hint.textContent = "检索中…";
    hint.className = "hint";
    try {
      const data = await api("/api/v1/ops/retrieval/probe", { method: "POST", body: { query, top_k: 5 } });
      renderProbe(document.getElementById("probeVector"), data.vector);
      renderProbe(document.getElementById("probeKeyword"), data.keyword);
      renderProbe(document.getElementById("probeFused"), data.fused);
      hint.textContent =
        "向量 " + data.vector.length + " 条 / 关键词 " + data.keyword.length +
        " 条 → 融合 " + data.fused.length + " 条";
    } catch (err) {
      hint.textContent = err.message;
      hint.className = "hint bad";
    }
  });

  // ---------------- 事件 ----------------
  document.getElementById("refreshStatus").addEventListener("click", () => {
    loadStatus();
    toast("已刷新");
  });
  document.getElementById("refreshFiles").addEventListener("click", () => {
    loadFiles();
    toast("已刷新");
  });
  document.getElementById("refreshGaps").addEventListener("click", () => {
    loadGaps();
    loadReports();
    toast("已刷新");
  });
  document.getElementById("gapShowResolved").addEventListener("change", () => loadGaps());
  // 刷新按钮贴着各自的面板（左栏不再放全局刷新）
  document.getElementById("refreshMeta").addEventListener("click", () => {
    loadStatus();
    toast("已刷新");
  });

  // ---------------- 启动 ----------------
  (async () => {
    bindLogout();
    initNav("overview");
    await loadMe();
    await Promise.all([loadStatus(), loadFiles(), loadConfig(), loadGaps(), loadReports()]);
  })();
})();

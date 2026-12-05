/* 杏林大健康知识问答 · 前端逻辑
   约束：不引入任何外部依赖；所有服务端文本先转义再插入 DOM，避免 XSS。 */
(() => {
  "use strict";

  const API = {
    ask: "/api/v1/ask",
    capabilities: "/api/v1/capabilities",
    health: "/health",
    me: "/api/v1/auth/me",
    logout: "/api/v1/auth/logout",
    sessions: "/api/v1/activity/sessions",
    sessionDelete: "/api/v1/activity/sessions/delete",
    questions: "/api/v1/activity/questions",
    feedback: "/api/v1/feedback",
    feedbackReport: "/api/v1/feedback/report",
  };

  //: 这些状态下答案不值得直接给客户，允许一键提交「资料缺口」给知识维护员
  const GAP_STATUSES = ["partial", "insufficient", "degraded", "rejected", "failed"];

  const STATUS = {
    ok: { label: "依据充分", tone: "ok" },
    partial: { label: "部分依据", tone: "partial" },
    insufficient: { label: "依据不足", tone: "insufficient" },
    degraded: { label: "降级回答", tone: "degraded" },
    rejected: { label: "已拒绝", tone: "rejected" },
    failed: { label: "未能完成", tone: "failed" },
  };

  const THREAD_MAX = 60;

  const el = {
    app: document.getElementById("app"),
    sidebarToggle: document.getElementById("sidebarToggle"),
    thread: document.getElementById("thread"),
    threadInner: document.getElementById("threadInner"),
    input: document.getElementById("input"),
    composer: document.getElementById("composer"),
    send: document.getElementById("send"),
    historyList: document.getElementById("historyList"),
    sessionList: document.getElementById("sessionList"),
    caps: document.getElementById("caps"),
    capsToggle: document.getElementById("capsToggle"),
    capsGroups: document.getElementById("capsGroups"),
    capsCount: document.getElementById("capsCount"),
    railDot: document.getElementById("railDot"),
    railStatusText: document.getElementById("railStatusText"),
    barDot: document.getElementById("barDot"),
    barText: document.getElementById("barText"),
    barKnowledge: document.getElementById("barKnowledge"),
    whoami: document.getElementById("whoami"),
    railWho: document.getElementById("railWho"),
    historyManage: document.getElementById("historyManage"),
    historyActions: document.getElementById("historyActions"),
    historyPicked: document.getElementById("historyPicked"),
    historyAll: document.getElementById("historyAll"),
    historyCancel: document.getElementById("historyCancel"),
    historyDelete: document.getElementById("historyDelete"),
    newSession: document.getElementById("newSession"),
    logout: document.getElementById("logout"),
    backOffice: document.getElementById("backOffice"),
    toast: document.getElementById("toast"),
  };

  const state = {
    busy: false,
    user: null,
    sessionId: "",
    caps: null,
    intentNames: {},
    examples: [],
    sessions: [],
    questions: [],
    messages: [], // 当前会话消息
    managing: false, // 历史会话是否处于「管理」态（批量删除）
    picked: new Set(), // 管理态下勾选的会话号
  };

  // ---------------- 工具 ----------------
  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function num(value) {
    return typeof value === "number" ? value.toLocaleString("zh-CN") : "—";
  }

  let toastTimer = null;
  function toast(text) {
    el.toast.textContent = text;
    el.toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.remove("show"), 2400);
  }

  function scrollToBottom() {
    el.thread.scrollTop = el.thread.scrollHeight;
  }


  function timeLabel(ts) {
    if (!ts) return "";
    // 服务端格式：YYYY-MM-DD HH:mm:ss（本地时区）
    const parsed = new Date(String(ts).replace(" ", "T"));
    if (Number.isNaN(parsed.getTime())) return String(ts);
    const diff = Date.now() - parsed.getTime();
    if (diff >= 0 && diff < 60 * 1000) return "刚刚";
    if (diff >= 0 && diff < 60 * 60 * 1000) return Math.floor(diff / 60000) + " 分钟前";
    const pad = (n) => String(n).padStart(2, "0");
    return pad(parsed.getMonth() + 1) + "-" + pad(parsed.getDate()) + " " + pad(parsed.getHours()) + ":" + pad(parsed.getMinutes());
  }

  function readJSON(key, fallback) {
    try {
      const raw = JSON.parse(localStorage.getItem(key) || "null");
      return raw == null ? fallback : raw;
    } catch (_) {
      return fallback;
    }
  }

  function writeJSON(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch (_) {
      /* 隐私模式/配额满：本地草稿只是便利功能，写入失败可忽略 */
    }
  }

  function newSessionId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID().replace(/-/g, "");
    return "s" + Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
  }

  function toLogin() {
    const next = encodeURIComponent(location.pathname + location.search);
    location.replace("/login?next=" + next);
  }

  async function api(path, options) {
    const opts = options || {};
    const res = await fetch(path, {
      method: opts.method || "GET",
      headers: Object.assign({ "Content-Type": "application/json" }, opts.headers || {}),
    });
    if (res.status === 401) {
      toLogin();
      throw new Error("未登录");
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.message || "请求失败（" + res.status + "）");
    return data;
  }

  // ---------------- 当前会话（按账号隔离的本地草稿） ----------------
  function threadKey() {
    return "xl:thread:" + (state.user ? state.user.username : "anon");
  }

  function loadThread() {
    const raw = readJSON(threadKey(), null);
    if (!raw || !Array.isArray(raw.messages)) return { sessionId: "", messages: [] };
    return {
      sessionId: typeof raw.sessionId === "string" ? raw.sessionId : "",
      messages: raw.messages.filter(
        (m) => m && (m.role === "user" || m.role === "assistant") && (m.text || m.data || m.error)
      ),
    };
  }

  function saveThread() {
    writeJSON(threadKey(), {
      sessionId: state.sessionId,
      messages: state.messages.slice(-THREAD_MAX),
    });
  }

  // ---------------- 短期记忆（只带最近几轮，不落服务端） ----------------
  /** 取「当前问之前」的最近几轮，随请求发给服务端做指代消解。 */
  function buildHistory() {
    const turns = [];
    state.messages.forEach((msg) => {
      if (msg.role === "user" && msg.text) {
        turns.push({ role: "user", content: msg.text });
      } else if (msg.role === "assistant" && msg.data) {
        const text = String(msg.data.body || msg.data.answer || "").trim();
        if (text) turns.push({ role: "assistant", content: text.slice(0, 300) });
      }
    });
    return turns.slice(-6);
  }

  // ---------------- 本地会话镜像（服务端历史不可用时的兜底） ----------------
  function localSessionsKey() {
    return "xl:sessions:" + (state.user ? state.user.username : "anon");
  }

  function localSessions() {
    const list = readJSON(localSessionsKey(), []);
    return Array.isArray(list) ? list : [];
  }

  function nowLabel() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return (
      d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate()) + " " +
      pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" + pad(d.getSeconds())
    );
  }

  /** 本地只存正文与状态（不带来源细节），控制 localStorage 体积。 */
  function compactMessages() {
    return state.messages.slice(-40).map((msg) => {
      if (msg.role === "user") return { role: "user", text: msg.text || "" };
      if (msg.data) {
        return {
          role: "assistant",
          body: String(msg.data.body || msg.data.answer || "").slice(0, 1200),
          status: msg.data.status || "insufficient",
          intents: msg.data.intents || [],
          elapsed: msg.data.elapsed || 0,
        };
      }
      return {
        role: "assistant",
        body: String(msg.error || ""),
        status: "failed",
        intents: [],
        elapsed: 0,
      };
    });
  }

  /**
   * 每问一次就更新本地会话镜像。
   * 作用有两个：服务端历史接口不可用（旧进程 / 未重启）时左栏不至于空着，
   * 以及点开历史会话时即使服务端查不到也能从本机草稿恢复正文。
   */
  function rememberSession(question) {
    if (!state.sessionId) return;
    const list = localSessions();
    const prev = list.find((s) => s && s.id === state.sessionId) || {};
    const rest = list.filter((s) => s && s.id !== state.sessionId);
    rest.unshift({
      id: state.sessionId,
      title: prev.title || String(question || "").slice(0, 28),
      updated_at: nowLabel(),
      questions: state.messages.filter((m) => m.role === "user").length,
      messages: compactMessages(),
    });
    writeJSON(localSessionsKey(), rest.slice(0, 8));
  }

  /** 从本地镜像恢复一段会话（服务端无记录时的兜底）。 */
  function restoreLocalSession(id) {
    const local = localSessions().find((s) => s && s.id === id);
    if (!local || !Array.isArray(local.messages) || !local.messages.length) return false;
    state.sessionId = id;
    state.messages = local.messages.map((m) => {
      if (m.role === "user") return { role: "user", text: m.text || "" };
      return {
        role: "assistant",
        data: {
          body: m.body || "",
          answer: m.body || "",
          status: m.status || "insufficient",
          intents: m.intents || [],
          citations: [],
          caveats: [],
          elapsed: m.elapsed || 0,
          restored: true,
        },
      };
    });
    saveThread();
    renderThread();
    return true;
  }

  // ---------------- 登录态 / 资料 ----------------
  async function loadMe() {
    try {
      const data = await api(API.me);
      return data.user;
    } catch (_) {
      return null;
    }
  }

  function renderUser(user) {
    state.user = user;
    const name = user.display_name || user.username || "";
    const role = user.role_label || "";
    // 姓名与角色同名时（例如演示账号「咨询人员」）不要写成「咨询人员（咨询人员）」
    const label = !role || role === name ? name : name + "（" + role + "）";
    if (el.whoami) el.whoami.textContent = label;
    if (el.railWho) el.railWho.textContent = "当前用户：" + label;

    // 管理员 / 维护人员从咨询台回自己的后台；页面没有该链接时直接跳过。
    if (!el.backOffice) return;
    if (user.role === "admin") {
      el.backOffice.hidden = false;
      el.backOffice.href = "/admin";
      el.backOffice.innerHTML = "管理后台" + '<span class="kbd">↗</span>';
    } else if (user.role === "maintainer") {
      el.backOffice.hidden = false;
      el.backOffice.href = "/ops";
      el.backOffice.innerHTML = "运维台" + '<span class="kbd">↗</span>';
    } else {
      el.backOffice.hidden = true;
    }
  }

  // ---------------- 状态 ----------------
  async function loadHealth() {
    try {
      const res = await fetch(API.health, { headers: { Accept: "application/json" } });
      const data = await res.json();
      const service = data.service || "degraded";
      const tone = service === "ok" ? "ok" : service === "partial" ? "partial" : "degraded";
      const text = service === "ok" ? "服务正常" : service === "partial" ? "部分依赖不可用" : "服务降级";
      setStatus(tone, text);

      const comps = data.components || {};
      const missing = [];
      if (!(comps.knowledge_graph && comps.knowledge_graph.ok)) missing.push("知识图谱");
      if (!(comps.literature_index && comps.literature_index.ok)) missing.push("文献库");
      if (!(comps.llm && comps.llm.ok)) missing.push("大模型服务");
      if (missing.length) el.barText.textContent = `${text}（${missing.join("、")}）`;
    } catch (_) {
      setStatus("degraded", "无法获取服务状态");
    }
  }

  function setStatus(tone, text) {
    [el.railDot, el.barDot].forEach((dot) => {
      dot.className = "dot " + (tone === "degraded" ? "degraded" : tone);
    });
    el.railStatusText.textContent = text;
    el.barText.textContent = text;
  }

  // ---------------- 能力目录（只用于意图名与首页示例；完整目录在 /report） ----------------
  async function loadCapabilities() {
    try {
      const data = await api(API.capabilities);
      state.caps = data;
      state.examples = Array.isArray(data.examples) ? data.examples : [];
      state.intentNames = {};
      (data.intents || []).forEach((it) => {
        state.intentNames[it.key] = it.name;
      });
      renderExamples();
      renderKnowledge(data.knowledge || {});
    } catch (_) {
      renderExamples();
    }
  }

  //: 能力目录拿不到时的兜底示例（保证首页永远有可点的问法）
  const FALLBACK_EXAMPLES = [
    "百日咳有哪些症状",
    "糖尿病不能吃什么",
    "高血压需要做哪些检查",
    "咳嗽可能是什么病",
  ];

  //: 每个业务分类最多列几条示例（一轮取一条，保证同一个分类里问题不重样）
  const EXAMPLES_PER_TOPIC = 5;

  /**
   * 把示例问法按「常用 + 问题主题」分组。
   *
   * 注意用的是 `topic`（症状与疾病 / 用药与治疗 / 饮食宜忌 / 检查与科室 / 人群与预防），
   * 不是 `category`——后者按主体类型分，「亚健康状态」一组就有 40 多条，展开后全是同类问题。
   */
  function groupedExamples() {
    const intents = (state.caps && state.caps.intents) || [];
    const topics = (state.caps && state.caps.topics) || [];
    const groups = [];

    const featured = (state.examples || []).map((q) => String(q).trim()).filter(Boolean).slice(0, 6);
    if (featured.length) groups.push({ label: "常用", items: featured });

    if (intents.length) {
      // 先按主题归拢每类意图的示例，再逐轮取第 n 条，避免一个意图把整类占满
      const buckets = new Map();
      intents.forEach((it) => {
        const key = it.topic || it.category || "其他";
        if (!buckets.has(key)) buckets.set(key, []);
        const list = (it.examples || []).map((q) => String(q).trim()).filter(Boolean);
        if (list.length) buckets.get(key).push(list);
      });

      const order = topics.length ? topics.slice() : Array.from(buckets.keys());
      order.forEach((key) => {
        const lists = buckets.get(key) || [];
        const items = [];
        for (let round = 0; round < EXAMPLES_PER_TOPIC && items.length < EXAMPLES_PER_TOPIC; round += 1) {
          for (const list of lists) {
            const value = list[round];
            if (value && items.length < EXAMPLES_PER_TOPIC) items.push(value);
          }
        }
        if (items.length) groups.push({ label: key, items });
      });
    }
    if (!groups.length) groups.push({ label: "常用", items: FALLBACK_EXAMPLES.slice() });

    // 跨组去重，避免同一个问法在「常用」和类别里各出现一次
    const seen = new Set();
    return groups
      .map((group) => ({
        label: group.label,
        items: group.items.filter((q) => {
          const key = String(q).trim();
          if (!key || seen.has(key)) return false;
          seen.add(key);
          return true;
        }),
      }))
      .filter((group) => group.items.length);
  }

  /**
   * 左栏「能问什么」：按「常用 + 能力类别」分组渲染示例问法。
   * 点一条直接填进输入框——比只列能力名更好用，所以不再单开一份能力清单。
   */
  function renderExamples() {
    if (!el.capsGroups) return;
    const groups = groupedExamples();
    const total = groups.reduce((sum, group) => sum + group.items.length, 0);
    if (el.capsCount) el.capsCount.textContent = total ? groups.length + " 类 · " + total + " 条" : "";
    el.capsGroups.innerHTML = "";

    if (!total) {
      el.capsGroups.innerHTML = '<p class="muted">暂无示例问法</p>';
      return;
    }

    groups.forEach((group) => {
      const box = document.createElement("div");
      box.className = "example-group";

      const title = document.createElement("p");
      title.className = "example-group-title";
      title.textContent = group.label;

      const list = document.createElement("div");
      list.className = "example-list";
      group.items.forEach((q) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "example-item";
        btn.textContent = q;
        btn.title = q;
        btn.addEventListener("click", () => {
          setInput(q);
          el.input.focus();
        });
        list.appendChild(btn);
      });

      box.appendChild(title);
      box.appendChild(list);
      el.capsGroups.appendChild(box);
    });
  }

  // ---------------- 「能问什么」：折叠 / 展开（默认收起，状态记在本地） ----------------
  const CAPS_KEY = "xl:caps:open";

  function applyCapsOpen(open) {
    if (!el.caps) return;
    el.caps.classList.toggle("collapsed", !open);
    if (el.capsToggle) {
      el.capsToggle.setAttribute("aria-expanded", open ? "true" : "false");
      el.capsToggle.textContent = open ? "收起" : "展开";
    }
  }

  function initCaps() {
    // 折叠是默认态：能力目录是「想不起来能问什么」时才展开的参考，不是常驻列表
    applyCapsOpen(readJSON(CAPS_KEY, false) === true);
    if (!el.capsToggle) return;
    el.capsToggle.addEventListener("click", () => {
      const open = el.caps.classList.contains("collapsed");
      applyCapsOpen(open);
      writeJSON(CAPS_KEY, open);
    });
  }

  // ---------------- 左栏收起 / 展开（状态记在本地） ----------------
  const SIDEBAR_KEY = "xl:sidebar:collapsed";

  function applySidebar(collapsed) {
    if (!el.app) return;
    el.app.classList.toggle("sidebar-collapsed", collapsed);
    if (el.sidebarToggle) {
      el.sidebarToggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
      el.sidebarToggle.setAttribute("aria-label", collapsed ? "展开左栏" : "收起左栏");
    }
  }

  function initSidebar() {
    applySidebar(readJSON(SIDEBAR_KEY, false) === true);
    if (!el.sidebarToggle) return;
    el.sidebarToggle.addEventListener("click", () => {
      const collapsed = !el.app.classList.contains("sidebar-collapsed");
      applySidebar(collapsed);
      writeJSON(SIDEBAR_KEY, collapsed);
    });
  }

  function renderKnowledge(knowledge) {
    const graph = knowledge.graph || {};
    const parts = [];
    if (typeof graph.Disease === "number") parts.push(num(graph.Disease) + " 个亚健康状态");
    if (typeof knowledge.literature_chunks === "number") parts.push(num(knowledge.literature_chunks) + " 条文献片段");
    el.barKnowledge.textContent = parts.join(" · ");
  }

  // ---------------- 历史（服务端，按账号） ----------------
  async function loadRemoteHistory() {
    try {
      const [sessions, questions] = await Promise.all([
        api(API.sessions),
        api(API.questions + "?limit=8"),
      ]);
      state.sessions = Array.isArray(sessions) ? sessions : [];
      state.questions = Array.isArray(questions) ? questions : [];
    } catch (_) {
      // 服务端不可用（例如接口还是旧版本 / 进程未重启）时退回本地镜像，
      // 左栏不会空着，也不会把错误抛给用户。
      state.sessions = [];
      state.questions = [];
    }
    renderSessions();
    renderQuestions();
  }

  /** 服务端历史 + 本地镜像合并（按 id 去重，按时间倒序）。 */
  function mergedSessions() {
    const remote = (state.sessions || []).filter(Boolean);
    const seen = new Set(remote.map((s) => s.id));
    const local = localSessions().filter((s) => s && s.id && !seen.has(s.id));
    return remote
      .concat(local)
      .sort((a, b) => String(b.updated_at || "").localeCompare(String(a.updated_at || "")));
  }

  /** 最近提问：服务端流水优先，不足时用当前会话里问过的问题补齐。 */
  function mergedQuestions() {
    const rows = (state.questions || [])
      .filter((q) => q && q.question)
      .map((q) => ({ question: q.question, ts: q.ts || "" }));
    const seen = new Set(rows.map((r) => r.question));
    state.messages
      .filter((m) => m.role === "user" && m.text)
      .slice(-8)
      .forEach((m) => {
        if (!seen.has(m.text)) {
          seen.add(m.text);
          rows.push({ question: m.text, ts: "" });
        }
      });
    return rows.slice(0, 8);
  }

  function renderSessions() {
    const rows = mergedSessions();
    el.sessionList.innerHTML = "";
    if (!rows.length) {
      el.sessionList.innerHTML = '<li class="placeholder">暂无历史会话</li>';
      updatePickedLabel();
      return;
    }
    rows.slice(0, state.managing ? 30 : 8).forEach((s) => {
      const li = document.createElement("li");
      if (state.managing) {
        // 管理态：整行是复选框，点击勾选而不是打开会话
        const label = document.createElement("label");
        label.className = "pick";
        const box = document.createElement("input");
        box.type = "checkbox";
        box.checked = state.picked.has(s.id);
        box.addEventListener("change", () => {
          if (box.checked) state.picked.add(s.id);
          else state.picked.delete(s.id);
          updatePickedLabel();
        });
        const text = document.createElement("span");
        text.className = "pick-text";
        text.textContent = s.title || "未命名会话";
        text.title = (s.title || "") + "（" + timeLabel(s.updated_at) + "）";
        label.appendChild(box);
        label.appendChild(text);
        li.appendChild(label);
      } else {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.title = s.title || "";
        btn.innerHTML =
          '<span class="sess-title">' + esc(s.title || "未命名会话") + "</span>" +
          '<span class="sess-meta">' + esc(timeLabel(s.updated_at)) + " · " +
          esc(s.questions || 0) + " 问</span>";
        btn.addEventListener("click", () => openSession(s.id));
        li.appendChild(btn);
      }
      el.sessionList.appendChild(li);
    });
    updatePickedLabel();
  }

  // ---------------- 历史会话：管理态与批量删除 ----------------
  function updatePickedLabel() {
    const count = state.picked.size;
    if (el.historyPicked) el.historyPicked.textContent = "已选 " + count + " 段";
    if (el.historyDelete) el.historyDelete.disabled = count === 0;
    if (el.historyAll) el.historyAll.textContent = count >= mergedSessions().length && count > 0 ? "取消全选" : "全选";
  }

  function setManaging(on) {
    state.managing = on;
    state.picked.clear();
    if (el.historyManage) {
      el.historyManage.textContent = on ? "完成" : "管理";
      el.historyManage.classList.toggle("is-on", on);
      el.historyManage.setAttribute("aria-pressed", on ? "true" : "false");
    }
    if (el.historyActions) el.historyActions.hidden = !on;
    renderSessions();
  }

  async function deletePickedSessions() {
    const ids = Array.from(state.picked);
    if (!ids.length) return;
    if (!window.confirm("删除选中的 " + ids.length + " 段会话？删除后不可恢复。")) return;
    if (el.historyDelete) el.historyDelete.disabled = true;
    try {
      const res = await fetch(API.sessionDelete, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.message || "删除失败");
      toast(data.message || "已删除");
      const removedCurrent = ids.includes(state.sessionId);
      setManaging(false);
      if (removedCurrent) {
        startNewSession();
      } else {
        await loadRemoteHistory();
      }
    } catch (err) {
      toast(err.message || "删除失败");
      if (el.historyDelete) el.historyDelete.disabled = false;
    }
  }

  function renderQuestions() {
    const rows = mergedQuestions();
    el.historyList.innerHTML = "";
    if (!rows.length) {
      el.historyList.innerHTML = '<li class="placeholder">暂无记录</li>';
      return;
    }
    rows.forEach((item) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.title = item.question + (item.ts ? "（" + item.ts + "）" : "");
      btn.textContent = item.question;
      btn.addEventListener("click", () => {
        setInput(item.question);
        el.input.focus();
      });
      li.appendChild(btn);
      el.historyList.appendChild(li);
    });
  }

  async function openSession(id) {
    // 点的是当前正在聊的这段：直接重绘，不要重新拉接口把草稿覆盖掉
    if (id === state.sessionId && state.messages.length) {
      renderThread();
      return;
    }
    try {
      const data = await api(API.sessions + "/" + encodeURIComponent(id));
      state.sessionId = id;
      state.messages = (data.messages || []).map((m) => {
        if (m.role === "user") return { role: "user", text: m.text || "" };
        return {
          role: "assistant",
          data: {
            body: m.body || "",
            answer: m.body || "",
            status: m.status || "insufficient",
            intents: m.intents || [],
            citations: [],
            caveats: [],
            elapsed: m.elapsed || 0,
            restored: true,
          },
        };
      });
      saveThread();
      renderThread();
      toast("已载入历史会话（回答为存档正文，来源与提示未存档）");
    } catch (err) {
      // 服务端没有这段（接口未就绪 / 记录被清理）→ 用本机草稿兜底
      if (restoreLocalSession(id)) {
        toast("已从本机草稿恢复这段会话（服务端暂无记录）");
        return;
      }
      toast(err.message || "载入失败");
    }
  }

  // ---------------- 回答反馈：有用 / 没用（只投一次）+ 上报问题 ----------------
  /** 同一条回答的指纹（会话 + 问题 + 正文开头），刷新页面后仍能认出已经评过。 */
  function voteKeyOf(question, bodyText) {
    return [state.sessionId, question || "", String(bodyText || "").slice(0, 40)].join("|");
  }

  function votesKey() {
    return "xl:votes:" + (state.user ? state.user.username : "anon");
  }

  function voteOf(key) {
    const map = readJSON(votesKey(), {});
    return map && typeof map === "object" ? map[key] || "" : "";
  }

  function rememberVote(key, vote) {
    const map = readJSON(votesKey(), {}) || {};
    map[key] = vote;
    // 只留最近 200 条，避免 localStorage 无限增长
    const keys = Object.keys(map);
    if (keys.length > 200) keys.slice(0, keys.length - 200).forEach((k) => delete map[k]);
    writeJSON(votesKey(), map);
  }

  /**
   * 上报「回答有误」：走独立接口，不写进资料缺口
   * （缺口是「知识没覆盖」，这里是「回答错了」，处理人、统计口径都不一样）。
   * 返回 true 表示提交成功，卡片据此锁定按钮。
   */
  async function submitReport(question, note) {
    try {
      const res = await fetch(API.feedbackReport, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question || "",
          detail: String(note || "").trim().slice(0, 200),
          session_id: state.sessionId,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.message || "上报失败");
      toast(data.message || "已上报，管理员与维护人员会在统计大盘看到");
      return true;
    } catch (err) {
      toast(err.message || "上报失败");
      return false;
    }
  }

  // ---------------- 渲染消息 ----------------
  function renderEmpty() {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.innerHTML =
      "<h2>把客户的问题直接交给系统</h2>" +
      "<p>支持自然语言提问，覆盖亚健康状态、症状、饮食宜忌、保健品、检查等 18 类固定查询与开放式咨询。回答会标注依据状态、提示与可追溯来源，供你审核后再答复客户。</p>" +
      '<p class="empty-hint">没想好怎么问？展开左侧「能问什么」点一条即可填入。追问也不用重复主语 —— 直接问「那它不能吃什么」，系统会带上当前会话的上文。</p>';
    el.threadInner.appendChild(empty);
  }

  function renderThread() {
    el.threadInner.innerHTML = "";
    if (!state.messages.length) {
      renderEmpty();
      return;
    }
    let lastQuestion = "";
    state.messages.forEach((msg) => {
      if (msg.role === "user") {
        lastQuestion = msg.text;
        appendUser(msg.text);
      } else if (msg.error) {
        renderError(appendCard(""), msg.error, msg.question || lastQuestion);
      } else if (msg.data) {
        renderAnswer(appendCard(""), msg.data, msg.question || lastQuestion);
      }
    });
    scrollToBottom();
  }

  function appendUser(text) {
    const div = document.createElement("div");
    div.className = "msg-user";
    div.textContent = text;
    el.threadInner.appendChild(div);
    scrollToBottom();
  }

  function appendCard(html) {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = html || "";
    el.threadInner.appendChild(card);
    scrollToBottom();
    return card;
  }

  function appendPending() {
    return appendCard(
      '<div class="pending"><span>正在查询知识库并核对依据</span>' +
        '<span class="wave"><i></i><i></i><i></i></span></div>'
    );
  }

  function intentLabel(intents) {
    if (!intents || !intents.length) return "综合咨询";
    const names = intents.map((k) => state.intentNames[k]).filter(Boolean);
    return names.length ? names.join("、") : "综合咨询";
  }

  function paragraphs(text) {
    return String(text || "")
      .split(/\n{2,}/)
      .map((p) => p.trim())
      .filter(Boolean)
      .map((p) => "<p>" + esc(p).replace(/\n/g, "<br>") + "</p>")
      .join("");
  }

  function renderAnswer(card, data, question) {
    const meta = STATUS[data.status] || STATUS.insufficient;
    const bodyText = (data.body || data.answer || "").trim();
    const caveats = Array.isArray(data.caveats) ? data.caveats : [];
    const citations = Array.isArray(data.citations) ? data.citations : [];
    const elapsed = typeof data.elapsed === "number" && data.elapsed > 0 ? data.elapsed.toFixed(1) + " 秒" : "";
    // 依据不足 / 部分依据的答案，允许一键转成「资料缺口」给知识维护员补资料
    const needsGap = Boolean(question) && GAP_STATUSES.includes(data.status);

    let html = "";
    html +=
      '<div class="card-head">' +
      '<span class="badge ' + esc(meta.tone) + '"><span class="dot"></span>' + esc(meta.label) + "</span>" +
      '<span class="card-tag">' + esc(intentLabel(data.intents)) + "</span>" +
      (data.restored ? '<span class="card-tag">历史存档</span>' : "") +
      (data.cached ? '<span class="card-tag">复用缓存</span>' : "") +
      (data.degraded ? '<span class="card-tag">依赖降级</span>' : "") +
      "</div>";

    // 多轮追问被消解时，把"实际理解的问题"写出来，方便咨询人员核对
    const resolved = String(data.resolved_question || "").trim();
    if (resolved && question && resolved !== question) {
      html += '<p class="resolved">理解为：' + esc(resolved) + "</p>";
    }

    html += '<div class="card-body">' + (paragraphs(bodyText) || "<p>（本次没有可展示的正文）</p>") + "</div>";

    if (caveats.length) {
      html += '<ul class="notes">' + caveats.map((c) => "<li>" + esc(c) + "</li>").join("") + "</ul>";
    }

    if (citations.length) {
      html +=
        '<details class="cites"><summary>参考来源 ' + citations.length + " 条</summary><ol>" +
        citations
          .map((c) => {
            const kind = c.kind === "graph" ? "知识图谱" : "文献";
            const detail = c.detail ? ' <span class="detail">' + esc(c.detail) + "</span>" : "";
            return '<li><span class="kind">' + esc(kind) + "</span>" + esc(c.label) + detail + "</li>";
          })
          .join("") +
        "</ol></details>";
    }

    html +=
      '<div class="card-foot">' +
      "<span>" + esc(elapsed) + "</span>" +
      '<span class="vote">' +
      '<button type="button" data-vote="up">有用</button>' +
      '<button type="button" data-vote="down">没用</button>' +
      "</span>" +
      '<button type="button" data-act="report">' +
      (needsGap ? "补充说明 / 上报" : "回答有误？上报") +
      "</button>" +
      '<span class="spacer"></span>' +
      '<button type="button" data-act="copy">复制回答</button>' +
      "</div>" +
      '<div class="card-report" hidden>' +
      '<textarea rows="2" maxlength="160" placeholder="哪里不对？例如：药名写错、结论与本院口径不一致、缺少依据（可留空直接提交）"></textarea>' +
      '<div class="card-report-actions">' +
      '<button type="button" data-act="report-cancel">取消</button>' +
      '<button type="button" data-act="report-send">提交给知识维护员</button>' +
      "</div>" +
      "</div>";

    card.className = "card";
    card.innerHTML = html;

    const copyBtn = card.querySelector('[data-act="copy"]');
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(data.answer || bodyText);
          toast("已复制到剪贴板");
        } catch (_) {
          toast("复制失败，请手动选择文本");
        }
      });
    }

    // 上报详情：展开一个说明框，写进资料缺口给知识维护员处理
    const reportBtn = card.querySelector('[data-act="report"]');
    const reportBox = card.querySelector(".card-report");
    const reportCancel = card.querySelector('[data-act="report-cancel"]');
    const reportSend = card.querySelector('[data-act="report-send"]');
    const reportText = reportBox ? reportBox.querySelector("textarea") : null;

    // 评价只有「有用 / 没用」，投过就锁死；刷新页面后按本地记录继续锁定（不能改判）
    const voteKey = voteKeyOf(question, bodyText);
    const voteButtons = Array.from(card.querySelectorAll("[data-vote]"));

    function lockVote(vote) {
      card.dataset.voted = vote;
      voteButtons.forEach((item) => {
        item.classList.toggle("is-on", item.dataset.vote === vote);
        item.disabled = true;
      });
    }

    const votedBefore = voteOf(voteKey);
    if (votedBefore) lockVote(votedBefore);

    voteButtons.forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (card.dataset.voted) return;
        const vote = btn.dataset.vote;
        btn.disabled = true;
        try {
          const res = await fetch(API.feedback, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: question || "", vote, session_id: state.sessionId }),
          });
          const payload = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(payload.message || "反馈失败");
          if (payload.counted === false) {
            // 服务端已有这条回答的评价（换浏览器 / 清过缓存）：以服务端为准，不能改判
            const decided = payload.vote || vote;
            lockVote(decided);
            rememberVote(voteKey, decided);
            toast(payload.message || "这条回答你已经评价过，评价不能修改");
            return;
          }
          lockVote(vote);
          rememberVote(voteKey, vote);
          if (vote === "down" && reportBox) {
            // 判「没用」时顺手把说明框展开，省一次点击（可不填直接提交）
            reportBox.hidden = false;
            if (reportText) reportText.focus();
          }
          toast(vote === "up" ? "已记录：这条回答有用" : "已记录：这条回答不准确，可在下方说明问题");
        } catch (err) {
          btn.disabled = false;
          toast(err.message || "反馈失败");
        }
      });
    });

    if (reportBtn && reportBox && reportText) {
      reportBtn.addEventListener("click", () => {
        reportBox.hidden = !reportBox.hidden;
        if (!reportBox.hidden) reportText.focus();
      });
      reportCancel.addEventListener("click", () => {
        reportBox.hidden = true;
      });
      reportSend.addEventListener("click", async () => {
        reportSend.disabled = true;
        reportSend.textContent = "提交中…";
        const sent = await submitReport(question, reportText.value);
        if (!sent) {
          reportSend.disabled = false;
          reportSend.textContent = "提交给知识维护员";
          return;
        }
        reportText.value = "";
        reportText.disabled = true;
        reportBox.hidden = true;
        reportSend.textContent = "已提交";
        reportBtn.disabled = true;
        reportBtn.textContent = "已上报";
      });
    }

    scrollToBottom();
  }

  function renderError(card, message, question) {
    card.className = "card is-error";
    card.innerHTML =
      '<div class="card-head"><span class="badge failed"><span class="dot"></span>请求未完成</span></div>' +
      '<div class="card-body"><p>' + esc(message) + "</p></div>" +
      '<div class="card-foot"><span class="spacer"></span>' +
      '<button type="button" data-act="retry">重新提问</button></div>';
    const retry = card.querySelector('[data-act="retry"]');
    if (retry) {
      retry.addEventListener("click", () => {
        if (card.parentNode) card.parentNode.removeChild(card);
        ask(question);
      });
    }
    scrollToBottom();
  }

  // ---------------- 问答 ----------------
  async function ask(rawQuestion) {
    const question = String(rawQuestion || "").trim();
    if (!question || state.busy) return;

    if (!state.sessionId) state.sessionId = newSessionId();
    if (state.messages.length === 0) el.threadInner.innerHTML = "";

    // 先取上文（不含当前这问），交给服务端做指代消解
    const history = buildHistory();

    appendUser(question);
    state.messages.push({ role: "user", text: question });
    saveThread();
    rememberSession(question);
    const card = appendPending();
    setBusy(true);

    try {
      const res = await fetch(API.ask, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, session_id: state.sessionId, history }),
      });
      if (res.status === 401) {
        toLogin();
        return;
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const msg =
          data && data.message
            ? data.message
            : res.status === 429
            ? "提问过于频繁，请稍后再试。"
            : "服务暂时不可用，请稍后再试。";
        throw new Error(msg);
      }
      renderAnswer(card, data, question);
      state.messages.push({ role: "assistant", data, question });
      saveThread();
      rememberSession(question);
      // 依据不足的回答会被服务端自动归集到「资料缺口」，左栏只刷新历史
      loadRemoteHistory();
    } catch (err) {
      const msg = err && err.message ? err.message : "网络异常，请检查服务是否已启动。";
      renderError(card, msg, question);
      state.messages.push({ role: "assistant", error: msg, question });
      saveThread();
      rememberSession(question);
    } finally {
      setBusy(false);
      el.input.focus();
    }
  }

  function setBusy(busy) {
    state.busy = busy;
    el.send.disabled = busy || el.input.value.trim().length === 0;
    el.send.textContent = busy ? "查询中…" : "发送";
  }

  function setInput(text) {
    el.input.value = text;
    autosize();
    el.send.disabled = !text.trim();
    el.input.focus();
  }

  function autosize() {
    el.input.style.height = "auto";
    el.input.style.height = Math.min(el.input.scrollHeight, 168) + "px";
  }

  // ---------------- 事件 ----------------
  el.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    const q = el.input.value;
    el.input.value = "";
    autosize();
    setBusy(false);
    ask(q);
  });

  el.input.addEventListener("input", () => {
    autosize();
    el.send.disabled = state.busy || el.input.value.trim().length === 0;
  });

  el.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!el.send.disabled) el.composer.requestSubmit();
    }
  });

  function startNewSession() {
    state.messages = [];
    state.sessionId = newSessionId();
    saveThread();
    renderThread();
    setInput("");
    if (state.managing) setManaging(false);
  }

  el.newSession.addEventListener("click", () => {
    startNewSession();
    toast("已开始新对话，上一段保存在左栏「历史会话」");
  });

  // ---------------- 历史会话：管理 / 全选 / 批量删除 ----------------
  if (el.historyManage) {
    el.historyManage.addEventListener("click", () => setManaging(!state.managing));
  }
  if (el.historyCancel) {
    el.historyCancel.addEventListener("click", () => setManaging(false));
  }
  if (el.historyDelete) {
    el.historyDelete.addEventListener("click", () => deletePickedSessions());
  }
  if (el.historyAll) {
    el.historyAll.addEventListener("click", () => {
      const rows = mergedSessions();
      if (state.picked.size >= rows.length) state.picked.clear();
      else rows.forEach((s) => state.picked.add(s.id));
      renderSessions();
    });
  }

  if (el.logout) {
    el.logout.addEventListener("click", async () => {
      if (!window.confirm("确定退出登录？退出后需要重新输入账号密码。")) return;
      try {
        await fetch(API.logout, { method: "POST" });
      } catch (_) {
        /* 即便失败也回登录页 */
      }
      location.replace("/login");
    });
  }

  window.addEventListener("focus", () => {
    if (!state.busy) loadHealth();
  });

  // ---------------- 启动 ----------------
  (async () => {
    autosize();
    // 左栏收起状态先应用，避免加载完用户信息才"跳"一下
    initSidebar();
    initCaps();
    // 主题只在后台「账号设置」里切换，咨询台只负责沿用已存的模式（跟随系统也要实时生效）
    if (window.XLTheme) window.XLTheme.mount(null);

    const user = await loadMe();
    if (!user) return;
    renderUser(user);

    const thread = loadThread();
    state.messages = thread.messages;
    state.sessionId = thread.sessionId || newSessionId();

    renderThread();
    loadHealth();

    // 先拿到能力目录，保证回答卡片能显示中文意图名（否则会退化成「综合咨询」）
    await loadCapabilities();
    if (state.messages.length) renderThread();

    await loadRemoteHistory();

    // 支持 /?q=问题 直达（便于把某个问题链接发给同事，也便于自测）
    const preset = new URLSearchParams(location.search).get("q");
    if (preset && preset.trim()) {
      setInput(preset.trim());
      ask(preset.trim());
    }
  })();
})();

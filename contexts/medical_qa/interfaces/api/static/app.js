/* 杏林大健康知识问答 · 前端逻辑
   约束：不引入任何外部依赖；所有服务端文本先转义再插入 DOM，避免 XSS。 */
(() => {
  "use strict";

  const API = {
    ask: "/api/v1/ask",
    capabilities: "/api/v1/capabilities",
    health: "/health",
  };

  const STATUS = {
    ok: { label: "依据充分", tone: "ok" },
    partial: { label: "部分依据", tone: "partial" },
    insufficient: { label: "依据不足", tone: "insufficient" },
    degraded: { label: "降级回答", tone: "degraded" },
    rejected: { label: "已拒绝", tone: "rejected" },
    failed: { label: "未能完成", tone: "failed" },
  };

  const HISTORY_KEY = "xl_history_v1";
  const HISTORY_MAX = 12;

  const el = {
    thread: document.getElementById("thread"),
    threadInner: document.getElementById("threadInner"),
    empty: document.getElementById("empty"),
    input: document.getElementById("input"),
    composer: document.getElementById("composer"),
    send: document.getElementById("send"),
    capList: document.getElementById("capList"),
    historyList: document.getElementById("historyList"),
    exampleChips: document.getElementById("exampleChips"),
    railDot: document.getElementById("railDot"),
    railStatusText: document.getElementById("railStatusText"),
    barDot: document.getElementById("barDot"),
    barText: document.getElementById("barText"),
    barKnowledge: document.getElementById("barKnowledge"),
    newSession: document.getElementById("newSession"),
    toast: document.getElementById("toast"),
  };

  const state = {
    busy: false,
    caps: null,
    intentNames: {},          // intent_key -> 中文名
    examples: [],             // 首页推荐问法
    history: loadHistory(),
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

  function loadHistory() {
    try {
      const raw = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      return Array.isArray(raw) ? raw.filter((x) => x && typeof x.q === "string") : [];
    } catch (_) {
      return [];
    }
  }

  function saveHistory() {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(state.history.slice(0, HISTORY_MAX)));
    } catch (_) {
      /* 隐私模式下写入失败可忽略 */
    }
  }

  function pushHistory(question) {
    state.history = [{ q: question, t: Date.now() }]
      .concat(state.history.filter((x) => x.q !== question))
      .slice(0, HISTORY_MAX);
    saveHistory();
    renderHistory();
  }

  // ---------------- 状态 ----------------
  async function loadHealth() {
    try {
      const res = await fetch(API.health, { headers: { Accept: "application/json" } });
      const data = await res.json();
      const service = data.service || "degraded";
      const tone = service === "ok" ? "ok" : service === "partial" ? "partial" : "degraded";
      const text =
        service === "ok" ? "服务正常" : service === "partial" ? "部分依赖不可用" : "服务降级";
      setStatus(tone, text);

      const comps = data.components || {};
      const kg = comps.knowledge_graph && comps.knowledge_graph.ok;
      const lit = comps.literature_index && comps.literature_index.ok;
      const llm = comps.llm && comps.llm.ok;
      const missing = [];
      if (!kg) missing.push("知识图谱");
      if (!lit) missing.push("文献库");
      if (!llm) missing.push("大模型服务");
      if (missing.length) {
        el.barText.textContent = `${text}（${missing.join("、")}）`;
      }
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

  // ---------------- 能力目录 ----------------
  async function loadCapabilities() {
    try {
      const res = await fetch(API.capabilities, { headers: { Accept: "application/json" } });
      if (!res.ok) throw new Error("capabilities " + res.status);
      const data = await res.json();
      state.caps = data;
      state.examples = Array.isArray(data.examples) ? data.examples : [];
      state.intentNames = {};
      (data.intents || []).forEach((it) => {
        state.intentNames[it.key] = it.name;
      });
      renderCapabilities(data.intents || [], data.categories || []);
      renderExamples();
      renderKnowledge(data.knowledge || {});
    } catch (_) {
      el.capList.innerHTML = '<li class="placeholder">能力目录暂不可用</li>';
      renderExamples();
    }
  }

  /** 侧栏用短名：分组标题已表明主体类型，行内只留目标侧（如「亚健康状态—症状」→「症状」）。 */
  function shortName(name) {
    return String(name || "")
      .replace(/^[^—]+—/, "")
      .replace("（限制关系）", "（限制）")
      .replace("（推荐关系）", "（推荐）");
  }

  function renderCapabilities(intents, categories) {
    const groups = new Map();
    intents.forEach((it) => {
      const key = categories.includes(it.category) ? it.category : "其他";
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(it);
    });

    const frag = document.createDocumentFragment();
    Array.from(groups.keys())
      .sort((a, b) => categories.indexOf(a) - categories.indexOf(b))
      .forEach((group) => {
        const head = document.createElement("li");
        head.className = "cap-group";
        head.style.cssText = "padding:10px 8px 3px;font-size:11px;color:var(--muted-2);letter-spacing:.06em";
        head.textContent = group;
        frag.appendChild(head);

        groups.get(group).forEach((it) => {
          const li = document.createElement("li");
          const btn = document.createElement("button");
          btn.type = "button";
          btn.title = it.name + (it.examples && it.examples[0] ? "（例：" + it.examples[0] + "）" : "");
          btn.innerHTML =
            '<span class="code">' + esc(String(it.code).padStart(2, "0")) + "</span>" +
            '<span class="name">' + esc(shortName(it.name)) + "</span>";
          btn.addEventListener("click", () => {
            const example = (it.examples && it.examples[0]) || "";
            if (!example) return;
            setInput(example);
            markActiveCap(btn);
            toast("已填入示例问法，可直接发送");
          });
          li.appendChild(btn);
          frag.appendChild(li);
        });
      });

    el.capList.innerHTML = "";
    el.capList.appendChild(frag);
  }

  function markActiveCap(btn) {
    el.capList.querySelectorAll("button.is-active").forEach((b) => b.classList.remove("is-active"));
    btn.classList.add("is-active");
  }

  function renderExamples() {
    const pool = state.examples.length
      ? state.examples
      : ["百日咳有哪些症状", "糖尿病不能吃什么", "高血压需要做哪些检查", "咳嗽可能是什么病"];
    el.exampleChips.innerHTML = "";
    pool.slice(0, 6).forEach((q) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = q;
      btn.addEventListener("click", () => {
        setInput(q);
        el.input.focus();
      });
      el.exampleChips.appendChild(btn);
    });
  }

  function renderKnowledge(knowledge) {
    const graph = knowledge.graph || {};
    const disease = graph.Disease;
    const chunks = knowledge.literature_chunks;
    const parts = [];
    if (typeof disease === "number") parts.push(num(disease) + " 个亚健康状态");
    if (typeof chunks === "number") parts.push(num(chunks) + " 条文献片段");
    el.barKnowledge.textContent = parts.join(" · ");
  }

  function renderHistory() {
    el.historyList.innerHTML = "";
    if (!state.history.length) {
      el.historyList.innerHTML = '<li class="placeholder">暂无记录</li>';
      return;
    }
    state.history.slice(0, 8).forEach((item) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.title = item.q;
      btn.textContent = item.q;
      btn.addEventListener("click", () => {
        setInput(item.q);
        el.input.focus();
      });
      li.appendChild(btn);
      el.historyList.appendChild(li);
    });
  }

  // ---------------- 渲染消息 ----------------
  function hideEmpty() {
    if (el.empty && el.empty.parentNode) el.empty.parentNode.removeChild(el.empty);
  }

  function appendUser(text) {
    const div = document.createElement("div");
    div.className = "msg-user";
    div.textContent = text;
    el.threadInner.appendChild(div);
    scrollToBottom();
  }

  function appendCard(html, extraClass) {
    const card = document.createElement("div");
    card.className = "card" + (extraClass ? " " + extraClass : "");
    card.innerHTML = html;
    el.threadInner.appendChild(card);
    scrollToBottom();
    return card;
  }

  function appendPending() {
    const card = appendCard(
      '<div class="pending"><span>正在查询知识库并核对依据</span>' +
        '<span class="wave"><i></i><i></i><i></i></span></div>'
    );
    return card;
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

  function renderAnswer(card, data) {
    const meta = STATUS[data.status] || STATUS.insufficient;
    const bodyText = (data.body || data.answer || "").trim();
    const caveats = Array.isArray(data.caveats) ? data.caveats : [];
    const citations = Array.isArray(data.citations) ? data.citations : [];
    const elapsed = typeof data.elapsed === "number" ? data.elapsed.toFixed(1) + " 秒" : "";

    let html = "";
    html +=
      '<div class="card-head">' +
      '<span class="badge ' + esc(meta.tone) + '"><span class="dot"></span>' + esc(meta.label) + "</span>" +
      '<span class="card-tag">' + esc(intentLabel(data.intents)) + "</span>" +
      (data.cached ? '<span class="card-tag">复用缓存</span>' : "") +
      (data.degraded ? '<span class="card-tag">依赖降级</span>' : "") +
      "</div>";

    html += '<div class="card-body">' + (paragraphs(bodyText) || "<p>（本次没有可展示的正文）</p>") + "</div>";

    if (caveats.length) {
      html +=
        '<ul class="notes">' +
        caveats.map((c) => "<li>" + esc(c) + "</li>").join("") +
        "</ul>";
    }

    if (citations.length) {
      html +=
        '<details class="cites"><summary>参考来源 ' + citations.length + " 条</summary><ol>" +
        citations
          .map((c) => {
            const kind = c.kind === "graph" ? "知识图谱" : "文献";
            const detail = c.detail ? ' <span class="detail">' + esc(c.detail) + "</span>" : "";
            return "<li><span class=\"kind\">" + esc(kind) + "</span>" + esc(c.label) + detail + "</li>";
          })
          .join("") +
        "</ol></details>";
    }

    html +=
      '<div class="card-foot">' +
      "<span>" + esc(elapsed) + "</span>" +
      '<span class="spacer"></span>' +
      '<button type="button" data-act="copy">复制回答</button>' +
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

    hideEmpty();
    appendUser(question);
    pushHistory(question);
    const card = appendPending();
    setBusy(true);

    try {
      const res = await fetch(API.ask, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const msg =
          data && data.message
            ? data.message
            : res.status === 401
            ? "当前服务需要访问凭证，请联系管理员。"
            : res.status === 429
            ? "提问过于频繁，请稍后再试。"
            : "服务暂时不可用，请稍后再试。";
        throw new Error(msg);
      }
      renderAnswer(card, data);
    } catch (err) {
      renderError(card, err && err.message ? err.message : "网络异常，请检查服务是否已启动。", question);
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

  el.newSession.addEventListener("click", () => {
    el.threadInner.innerHTML = "";
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.id = "empty";
    empty.innerHTML =
      "<h2>把客户的问题直接交给系统</h2>" +
      "<p>支持自然语言提问，覆盖亚健康状态、症状、饮食宜忌、保健品、检查等 18 类固定查询与开放式咨询。回答会标注依据状态、提示与可追溯来源，供你审核后再答复客户。</p>" +
      '<div class="chips" id="exampleChips"></div>';
    el.threadInner.appendChild(empty);
    el.empty = empty;
    el.exampleChips = document.getElementById("exampleChips");
    renderExamples();
    setInput("");
    toast("已开始新会话");
  });

  window.addEventListener("focus", () => {
    if (!state.busy) loadHealth();
  });

  // ---------------- 启动 ----------------
  (async () => {
    renderHistory();
    renderExamples();
    autosize();
    loadHealth();

    // 先拿到能力目录，保证回答卡片能显示中文意图名（否则会退化成「综合咨询」）
    await loadCapabilities();

    // 支持 /?q=问题 直达（便于把某个问题链接发给同事，也便于自测）
    const preset = new URLSearchParams(location.search).get("q");
    if (preset && preset.trim()) {
      setInput(preset.trim());
      ask(preset.trim());
    }
  })();
})();

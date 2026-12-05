/* 管理后台 / 运维台共用：请求封装、左侧导航、当前用户、提示条、格式化。 */
(() => {
  "use strict";

  const toastEl = document.getElementById("toast");
  let toastTimer = null;

  function toast(text, tone) {
    if (!toastEl) return;
    toastEl.textContent = text;
    toastEl.className = "toast show" + (tone === "error" ? " error" : "");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.className = "toast";
    }, 2800);
  }

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtTime(value) {
    if (!value) return "—";
    return String(value).replace("T", " ").slice(0, 16);
  }

  function fmtSize(bytes) {
    const n = Number(bytes) || 0;
    if (n >= 1024 * 1024) return (n / 1024 / 1024).toFixed(1) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(0) + " KB";
    return n + " B";
  }

  async function api(path, options) {
    const opts = options || {};
    const res = await fetch(path, {
      method: opts.method || "GET",
      headers: Object.assign({ "Content-Type": "application/json" }, opts.headers || {}),
      body: opts.body ? JSON.stringify(opts.body) : undefined,
    });
    if (res.status === 401) {
      location.replace("/login?next=" + encodeURIComponent(location.pathname));
      throw new Error("未登录或会话已过期");
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.message || "请求失败（" + res.status + "）");
      err.status = res.status;
      err.path = path;
      throw err;
    }
    return data;
  }

  /**
   * 把接口错误翻成可执行的提示。
   * 典型场景：改了前端但服务进程没重启 —— 页面是新的（静态文件实时读盘），
   * 接口却还是旧的，于是所有新接口都 404。直接把原因写出来，别让人以为是"系统坏了"。
   */
  function apiErrorHint(err, fallback) {
    if (err && (err.status === 404 || err.status === 405)) {
      return (
        "接口未注册（" + err.status + "）：当前运行的服务还是旧版本。" +
        "页面是磁盘上的新文件，但接口要重启进程才会生效 —— 请先 stop.bat 再 run.ps1，然后刷新本页。"
      );
    }
    return (err && err.message) || fallback || "加载失败";
  }

  async function loadMe() {
    try {
      const data = await api("/api/v1/auth/me");
      const el = document.getElementById("whoami");
      if (el) el.textContent = userLabel(data.user);
      syncProfile(data.user);
      renderConsoleLinks(data.user);
      return data.user;
    } catch (_) {
      return null;
    }
  }

  function bindLogout() {
    const btn = document.getElementById("logout");
    if (!btn) return;
    btn.addEventListener("click", async () => {
      // 退出要二次确认：后台一点就掉登录态，误点成本太高
      if (!window.confirm("确定退出登录？退出后需要重新输入账号密码。")) return;
      try {
        await api("/api/v1/auth/logout", { method: "POST" });
      } catch (_) {
        /* 即便失败也回登录页，避免停在半登录状态 */
      }
      location.replace("/login");
    });
  }

  /** 左侧分区导航：点一下切到对应 section，刷新后停在原分区。 */
  function initNav(defaultSection) {
    const links = Array.from(document.querySelectorAll(".nav-item[data-section]"));
    const sections = Array.from(document.querySelectorAll(".section"));

    function show(id) {
      const exists = sections.some((s) => s.id === "sec-" + id);
      const target = exists ? id : defaultSection;
      sections.forEach((s) => {
        s.hidden = s.id !== "sec-" + target;
      });
      links.forEach((l) => {
        const active = l.dataset.section === target;
        l.classList.toggle("active", active);
        l.setAttribute("aria-current", active ? "page" : "false");
      });
      window.scrollTo({ top: 0, behavior: "auto" });
    }

    links.forEach((link) => {
      link.addEventListener("click", () => {
        if (location.hash.slice(1) === link.dataset.section) show(link.dataset.section);
        else location.hash = link.dataset.section;
      });
    });

    window.addEventListener("hashchange", () => show(location.hash.slice(1)));
    show(location.hash.slice(1) || defaultSection);
  }

  function renderHealth(target, health) {
    if (!target) return;
    const components = (health && health.components) || {};
    const labels = {
      knowledge_graph: "知识图谱（Neo4j）",
      literature_index: "文献向量库（Milvus）",
      llm: "大模型服务",
    };
    const rows = Object.keys(components).map((key) => {
      const item = components[key] || {};
      const ok = item.ok !== false;
      const extra = item.error ? '<em>' + esc(item.error) + "</em>" : "";
      return (
        '<div class="kv">' +
        "<span>" + esc(labels[key] || key) + "</span>" +
        '<strong class="' + (ok ? "ok" : "bad") + '">' + (ok ? "正常" : "异常") + "</strong>" +
        extra +
        "</div>"
      );
    });
    target.innerHTML = rows.join("") || '<p class="muted">无组件信息</p>';
  }

  // ---------------- 账号设置（个人资料 + 修改密码，内联表单，不用弹窗） ----------------
  const ROLE_HOME_LINK = { admin: ["/admin", "管理后台"], maintainer: ["/ops", "运维台"] };

  /** 姓名 + 角色：两者相同时不要写成「咨询人员 · 咨询人员」。 */
  function userLabel(user) {
    const name = user.display_name || user.username || "";
    const role = user.role_label || "";
    return !role || role === name ? name : name + "（" + role + "）";
  }

  /** 左栏底部的跨后台入口：只列「当前页之外的、自己有权进的」后台，避免重复。 */
  function renderConsoleLinks(user) {
    const box = document.querySelector(".console-account");
    if (!box) return;
    box.querySelectorAll("[data-console-link]").forEach((node) => node.remove());

    const links = [];
    const here = location.pathname;
    const own = ROLE_HOME_LINK[user.role];
    if (own && own[0] !== here) links.push({ href: own[0], label: own[1] });

    links.reverse().forEach((item) => {
      const a = document.createElement("a");
      a.className = "nav-item";
      a.href = item.href;
      a.dataset.consoleLink = "1";
      a.textContent = item.label;
      box.appendChild(a);
    });
  }

  /** 个人资料回填（`/auth/me` 已经带这几个字段，不用再发一次请求）。 */
  function syncProfile(user) {
    const form = document.getElementById("accountProfileForm");
    if (!form || !user) return;
    form.display_name.value = user.display_name || "";
    form.phone.value = user.phone || "";
    form.email.value = user.email || "";
    form.department.value = user.department || "";
  }

  /**
   * 三个后台页只放一个空的 <section id="sec-account">，内容在这里统一装配。
   * 外观在左栏单独一项（和「账号设置」同级），这一页只放个人资料与密码。
   */
  function mountAccountSection() {
    const section = document.getElementById("sec-account");
    if (!section) return;

    section.innerHTML =
      '<div class="section-head">' +
      "<div><h1>账号设置</h1>" +
      '<p class="muted">个人资料与登录密码。外观切换在左栏底部；改密后其它设备上的登录会立即失效。</p></div>' +
      "</div>" +
      '<div class="panel">' +
      "<h2>个人资料</h2>" +
      '<form id="accountProfileForm" class="form-grid" autocomplete="off">' +
      '<label class="field"><span>姓名</span><input name="display_name" maxlength="32" placeholder="用于界面展示"></label>' +
      '<label class="field"><span>电话</span><input name="phone" maxlength="20" placeholder="选填"></label>' +
      '<label class="field"><span>邮箱</span><input name="email" type="email" maxlength="64" placeholder="选填"></label>' +
      '<label class="field"><span>科室</span><input name="department" maxlength="32" placeholder="选填"></label>' +
      '<div class="form-actions"><button class="btn-primary" type="submit">保存资料</button></div>' +
      "</form>" +
      '<p id="accountProfileHint" class="hint" role="status"></p>' +
      "</div>" +
      '<div class="panel">' +
      "<h2>修改密码</h2>" +
      '<form id="accountPwdForm" class="form-grid" autocomplete="off">' +
      '<label class="field"><span>原密码</span><input name="old" type="password" required autocomplete="current-password"></label>' +
      '<label class="field"><span>新密码（至少 8 位）</span><input name="next" type="password" required minlength="8" maxlength="128" autocomplete="new-password"></label>' +
      '<label class="field"><span>确认新密码</span><input name="confirm" type="password" required minlength="8" maxlength="128" autocomplete="new-password"></label>' +
      '<div class="form-actions"><button class="btn-primary" type="submit">保存新密码</button></div>' +
      "</form>" +
      '<p id="accountPwdHint" class="hint" role="status"></p>' +
      "</div>";

    // 个人资料
    const profileForm = section.querySelector("#accountProfileForm");
    const profileHint = section.querySelector("#accountProfileHint");
    const profileOk = profileForm.querySelector('button[type="submit"]');
    profileForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      profileHint.className = "hint";
      profileHint.textContent = "";
      profileOk.disabled = true;
      profileOk.textContent = "保存中…";
      try {
        const data = await api("/api/v1/auth/profile", {
          method: "PATCH",
          body: {
            display_name: profileForm.display_name.value.trim(),
            phone: profileForm.phone.value.trim(),
            email: profileForm.email.value.trim(),
            department: profileForm.department.value.trim(),
          },
        });
        const who = document.getElementById("whoami");
        if (who && data.user) who.textContent = userLabel(data.user);
        profileHint.className = "hint ok-text";
        profileHint.textContent = "已保存。";
      } catch (err) {
        profileHint.className = "hint bad";
        profileHint.textContent = err.message || "保存失败";
      } finally {
        profileOk.disabled = false;
        profileOk.textContent = "保存资料";
      }
    });

    const form = section.querySelector("#accountPwdForm");
    const hint = section.querySelector("#accountPwdHint");
    const ok = form.querySelector('button[type="submit"]');

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      hint.className = "hint";
      hint.textContent = "";
      if (form.next.value !== form.confirm.value) {
        hint.className = "hint bad";
        hint.textContent = "两次输入的新密码不一致";
        return;
      }
      ok.disabled = true;
      ok.textContent = "提交中…";
      try {
        await api("/api/v1/auth/password", {
          method: "POST",
          body: { old_password: form.old.value, new_password: form.next.value },
        });
        form.reset();
        hint.className = "hint ok-text";
        hint.textContent = "密码已修改，下次登录请使用新密码。";
      } catch (err) {
        hint.className = "hint bad";
        hint.textContent = err.message || "修改失败";
      } finally {
        ok.disabled = false;
        ok.textContent = "保存新密码";
      }
    });
  }

  // 外观：左栏底部一个按钮，点击循环「跟随系统 → 浅色 → 深色」
  if (window.XLTheme) window.XLTheme.mount(document.querySelector("[data-theme-toggle]"));
  mountAccountSection();

  window.XL = { api, esc, toast, loadMe, bindLogout, fmtTime, fmtSize, initNav, renderHealth, apiErrorHint };
})();

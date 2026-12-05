/* 登录页：调用 /api/v1/auth/login，成功后按角色跳到各自入口。 */
(() => {
  "use strict";

  const form = document.getElementById("loginForm");
  const username = document.getElementById("username");
  const password = document.getElementById("password");
  const errorBox = document.getElementById("loginError");
  const button = document.getElementById("loginBtn");

  // 主题：亮 / 暗 / 跟随系统（登录页也要能切，否则暗色用户进来先刺眼）
  if (window.XLTheme) window.XLTheme.mount(document.querySelector("[data-theme-toggle]"));

  /** 只接受站内相对路径，避免 ?next= 被当成开放重定向。 */
  function safeNext(value) {
    if (!value || !value.startsWith("/") || value.startsWith("//")) return "";
    if (value.startsWith("/login")) return "";
    return value;
  }

  function showError(text) {
    errorBox.textContent = text;
    errorBox.hidden = false;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorBox.hidden = true;
    button.disabled = true;
    button.textContent = "登录中…";

    try {
      const res = await fetch("/api/v1/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username.value.trim(), password: password.value }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.message || (res.status === 429 ? "尝试过于频繁，请稍后再试。" : "登录失败"));
      }
      const next = safeNext(new URLSearchParams(location.search).get("next"));
      location.replace(next || (data.user && data.user.home) || "/");
    } catch (err) {
      showError(err.message || "网络异常，请稍后再试。");
      password.value = "";
      password.focus();
      button.disabled = false;
      button.textContent = "登录";
    }
  });
})();

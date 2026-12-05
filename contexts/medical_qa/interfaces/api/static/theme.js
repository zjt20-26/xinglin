/* 主题切换：浅色 / 深色 / 跟随系统。

   分工：
   - 首屏不闪白由各页面 <head> 里的内联脚本负责（在样式表之前写好 data-theme）；
   - 这里只负责切换、记忆（xl:theme）与跟随系统变化。
   约定：颜色一律走 styles.css 的 CSS 变量，新增组件不要写死色值，否则暗色下会"白斑"。
*/
(() => {
  "use strict";

  const KEY = "xl:theme";
  const ORDER = ["auto", "light", "dark"];
  const LABEL = { auto: "跟随系统", light: "浅色", dark: "深色" };
  const ICON = { auto: "◐", light: "☀", dark: "☾" };
  const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  function read() {
    try {
      const value = localStorage.getItem(KEY);
      if (value === "light" || value === "dark" || value === "auto") return value;
    } catch (_) {
      /* 隐私模式下读不到，按跟随系统处理 */
    }
    return "auto";
  }

  function save(mode) {
    try {
      localStorage.setItem(KEY, mode);
    } catch (_) {
      /* 存不了就只在本次生效 */
    }
  }

  function resolve(mode) {
    if (mode === "dark") return "dark";
    if (mode === "light") return "light";
    return media && media.matches ? "dark" : "light";
  }

  function apply(mode) {
    const root = document.documentElement;
    root.setAttribute("data-theme", resolve(mode));
    root.setAttribute("data-theme-mode", mode);
  }

  function refresh() {
    const mode = read();
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.textContent = ICON[mode] + " " + LABEL[mode];
      btn.title = "外观：" + LABEL[mode] + "（点击切换浅色 / 深色 / 跟随系统）";
    });
  }

  function cycle() {
    const current = read();
    const next = ORDER[(ORDER.indexOf(current) + 1) % ORDER.length];
    save(next);
    apply(next);
    refresh();
    return next;
  }

  /** 直接指定模式（后台「账号设置 → 外观」用三选一按钮，不靠循环点击）。 */
  function set(mode) {
    const next = ORDER.indexOf(mode) >= 0 ? mode : "auto";
    save(next);
    apply(next);
    refresh();
    return next;
  }

  function mount(button) {
    apply(read());
    if (button) button.addEventListener("click", () => cycle());
    refresh();
  }

  // 跟随系统时，系统切换深浅色要立刻反映
  if (media) {
    const onChange = () => {
      if (read() === "auto") apply("auto");
    };
    if (media.addEventListener) media.addEventListener("change", onChange);
    else if (media.addListener) media.addListener(onChange);
  }

  window.XLTheme = { apply, cycle, set, mount, refresh, read, resolve, label: (mode) => LABEL[mode] };
  apply(read());
})();

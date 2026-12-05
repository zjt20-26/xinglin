/* 图表：KPI、折线、条形、占比条。
   约束：不引入任何外部依赖（无 CDN、无构建），全部用原生 DOM / 内联 SVG。
   所有文本先转义再插入，避免服务端内容带来 XSS。 */
(() => {
  "use strict";

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function n(value) {
    const num = Number(value);
    if (!Number.isFinite(num)) return "—";
    return num.toLocaleString("zh-CN");
  }

  /** KPI 卡片：label 标题、value 主数字、sub 补充说明。 */
  function kpi(target, items) {
    if (!target) return;
    target.innerHTML = (items || [])
      .map(
        (it) =>
          '<div class="kpi' + (it.tone ? " " + esc(it.tone) : "") + '">' +
          '<span class="kpi-label">' + esc(it.label) + "</span>" +
          '<strong class="kpi-value">' + esc(it.value) + "</strong>" +
          (it.sub ? '<span class="kpi-sub">' + esc(it.sub) + "</span>" : "") +
          "</div>"
      )
      .join("");
  }

  /**
   * 双折线趋势：points = [{date, weekday, visits, asks}]
   * 用 viewBox 固定坐标系，宽度交给 CSS，图表不会随数据量变形。
   */
  function trend(target, points, opts) {
    if (!target) return;
    const rows = Array.isArray(points) ? points : [];
    if (!rows.length) {
      target.innerHTML = '<p class="muted">暂无数据</p>';
      return;
    }
    const o = opts || {};
    const seriesDef = o.series || [
      { key: "visits", label: "访问量", color: "var(--brand)" },
      { key: "asks", label: "提问量", color: "var(--chart-2)" },
    ];

    const W = 640;
    const H = 200;
    const padL = 34;
    const padR = 10;
    const padT = 14;
    const padB = 30;
    const max = Math.max(
      1,
      ...rows.map((row) => Math.max(...seriesDef.map((s) => Number(row[s.key]) || 0)))
    );
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;
    const stepX = rows.length > 1 ? innerW / (rows.length - 1) : 0;
    const x = (i) => padL + stepX * i;
    const y = (v) => padT + innerH * (1 - (Number(v) || 0) / max);

    // 4 条水平网格线 + 数值刻度
    let grid = "";
    for (let i = 0; i <= 4; i += 1) {
      const gy = padT + (innerH / 4) * i;
      const value = Math.round((max / 4) * (4 - i));
      grid +=
        '<line x1="' + padL + '" y1="' + gy.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + gy.toFixed(1) +
        '" stroke="var(--line-soft)" stroke-width="1" />' +
        '<text x="' + (padL - 8) + '" y="' + (gy + 3.5).toFixed(1) +
        '" text-anchor="end" class="chart-axis">' + value + "</text>";
    }

    let lines = "";
    seriesDef.forEach((s) => {
      const d = rows
        .map((row, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(row[s.key]).toFixed(1))
        .join(" ");
      lines +=
        '<path d="' + d + '" fill="none" stroke="' + s.color + '" stroke-width="2" ' +
        'stroke-linejoin="round" stroke-linecap="round" />';
      rows.forEach((row, i) => {
        lines +=
          '<circle cx="' + x(i).toFixed(1) + '" cy="' + y(row[s.key]).toFixed(1) +
          '" r="3" fill="var(--surface)" stroke="' + s.color + '" stroke-width="2">' +
          "<title>" + esc(row.date + " " + s.label + " " + n(row[s.key])) + "</title></circle>";
      });
    });

    const labels = rows
      .map(
        (row, i) =>
          '<text x="' + x(i).toFixed(1) + '" y="' + (H - 8) +
          '" text-anchor="middle" class="chart-axis">' + esc(row.date) + "</text>"
      )
      .join("");

    const legend =
      '<div class="legend">' +
      seriesDef
        .map(
          (s) =>
            '<span><i class="dot" style="background:' + s.color + '"></i>' + esc(s.label) + "</span>"
        )
        .join("") +
      "</div>";

    target.innerHTML =
      legend +
      '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="近 7 天趋势">' +
      grid + lines + labels + "</svg>";
  }

  /** 横向条形：rows = [{label, value}]，用于高频问题 / 意图分布。 */
  function bars(target, rows, opts) {
    if (!target) return;
    const list = (Array.isArray(rows) ? rows : []).filter((r) => r && r.label);
    if (!list.length) {
      target.innerHTML = '<p class="muted">暂无数据</p>';
      return;
    }
    const o = opts || {};
    const max = Math.max(1, ...list.map((r) => Number(r.value) || 0));
    target.innerHTML = list
      .map((row) => {
        const value = Number(row.value) || 0;
        const pct = Math.max(3, Math.round((value / max) * 100));
        return (
          '<div class="bar-row">' +
          '<span class="bar-label" title="' + esc(row.label) + '">' + esc(row.label) + "</span>" +
          '<span class="bar-track"><i style="width:' + pct + '%" class="' + esc(o.tone || "") + '"></i></span>' +
          '<span class="bar-value">' + esc(o.unit === "%" ? value + "%" : n(value)) + "</span>" +
          "</div>"
        );
      })
      .join("");
  }

  /** 占比条：parts = [{label, value, tone}]，用于「有用 / 没用」。 */
  function stack(target, parts) {
    if (!target) return;
    const list = (Array.isArray(parts) ? parts : []).filter((p) => p && Number(p.value) > 0);
    const total = list.reduce((sum, p) => sum + Number(p.value), 0);
    if (!total) {
      target.innerHTML = '<p class="muted">暂无反馈</p>';
      return;
    }
    target.innerHTML =
      '<div class="stack">' +
      list
        .map(
          (p) =>
            '<i class="seg ' + esc(p.tone || "") + '" style="flex:' + Number(p.value) + '" title="' +
            esc(p.label + " " + n(p.value)) + '"></i>'
        )
        .join("") +
      "</div>" +
      '<div class="legend">' +
      list
        .map(
          (p) =>
            '<span><i class="dot ' + esc(p.tone || "") + '"></i>' + esc(p.label) + " " +
            n(p.value) + "（" + Math.round((Number(p.value) / total) * 100) + "%）</span>"
        )
        .join("") +
      "</div>";
  }

  window.XLC = { kpi, trend, bars, stack, esc };
})();

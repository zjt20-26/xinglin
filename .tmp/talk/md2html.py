"""把陈述稿 Markdown 转成符合 html_rules 的 HTML（供 convert_doc.py 转 docx）。

只处理本项目用到的语法子集：二级/三级标题、管道表格、有序/无序列表、引用块、加粗、行内代码。
不做通用 Markdown 兼容——转换规则越少，出稿越可控。
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
DST = Path(sys.argv[2])

BODY_FONT = "font-family:var(--ff-body);font-size:var(--fs-body);color:var(--color-text);line-height:var(--lh-body);text-align:left"
INDENT = "text-indent:2em"


def inline(text: str) -> str:
    """行内标记：先转义，再替换加粗与行内代码。"""
    out = html.escape(text, quote=False)
    out = re.sub(r"\*\*(.+?)\*\*", r'<strong style="font-weight:var(--fw-bold)">\1</strong>', out)
    out = re.sub(r"`(.+?)`", r'<code style="font-family:var(--ff-mono)">\1</code>', out)
    return out


def paragraph(text: str, *, indent: bool = True, extra: str = "") -> str:
    style = f"{BODY_FONT};{INDENT};margin:0 0 var(--spacing-paragraph)" if indent else f"{BODY_FONT};margin:0 0 var(--spacing-paragraph)"
    if extra:
        style += ";" + extra
    return f'<p style="{style}">{inline(text)}</p>'


def render_table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    th = "".join(
        f'<th style="font-family:var(--ff-heading);font-size:var(--fs-body);font-weight:var(--fw-bold);'
        f'color:var(--color-text);background:var(--color-thead);border:1px solid var(--color-border);'
        f'padding:var(--spacing-cell);text-align:left">{inline(c)}</th>'
        for c in head
    )
    trs = []
    for row in body:
        tds = "".join(
            f'<td style="font-family:var(--ff-body);font-size:var(--fs-body);border:1px solid var(--color-border);'
            f'padding:var(--spacing-cell);vertical-align:top;text-align:left">{inline(c)}</td>'
            for c in row
        )
        trs.append(f"<tr>{tds}</tr>")
    return (
        '<table style="width:100%;border-collapse:collapse;margin:0 0 var(--spacing-block)">'
        f"<thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
    )


def convert(md: str) -> tuple[str, str]:
    lines = md.splitlines()
    cover_title = ""
    chapters: list[tuple[str, str]] = []          # (标题, html 片段)
    current: list[str] = []
    buf: list[str] = []
    chapter_idx = 0
    chapter_title = ""

    def flush_para() -> None:
        if buf:
            text = " ".join(buf).strip()
            if text:
                current.append(paragraph(text))
            buf.clear()

    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if line.startswith("# "):                 # 文档主标题 → 封面
            cover_title = line[2:].strip()
            i += 1
            continue

        if line.startswith("## "):                # 章
            flush_para()
            if chapter_title:
                chapters.append((chapter_title, "\n".join(current)))
            chapter_title = line[3:].strip()
            current = []
            chapter_idx += 1
            i += 1
            continue

        if line.startswith("### "):               # 节
            flush_para()
            current.append(
                f'<h2 id="s{chapter_idx}-{len(current)}" style="font-family:var(--ff-heading);'
                f'font-size:var(--fs-h2);font-weight:var(--fw-bold);color:var(--color-primary);'
                f'margin:var(--spacing-section) 0 var(--spacing-paragraph)">{inline(line[4:])}</h2>'
            )
            i += 1
            continue

        if line.startswith("|"):                  # 表格
            flush_para()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            current.append(render_table(rows))
            continue

        if line.startswith("> "):                 # 引用 → 普通段落（保持克制，不做强调块）
            flush_para()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            current.append(paragraph(" ".join(quote)))
            continue

        if line.startswith("- "):                 # 无序列表
            flush_para()
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(lines[i].strip()[2:])
                i += 1
            lis = "".join(
                f'<p style="{BODY_FONT};margin:0 0 0.22em;text-indent:2em">· {inline(x)}</p>'
                for x in items
            )
            current.append(lis)
            continue

        if re.match(r"^\d+\.\s", line):           # 有序列表
            flush_para()
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                raw_item = lines[i].strip()
                num = re.match(r"^(\d+)\.", raw_item).group(1)
                items.append((num, re.sub(r"^\d+\.\s*", "", raw_item)))
                i += 1
            lis = "".join(
                f'<p style="{BODY_FONT};margin:0 0 0.22em;text-indent:2em">'
                f'{num}、{inline(text)}</p>'
                for num, text in items
            )
            current.append(lis)
            continue

        if not line or line == "---":             # 空行 / md 分隔线

            flush_para()
            i += 1
            continue

        buf.append(line)
        i += 1

    flush_para()
    if current or chapter_title:
        chapters.append((chapter_title, "\n".join(current)))

    body = []
    for idx, (title, block) in enumerate(chapters, 1):
        body.append(
            f'<h1 id="chapter-{idx}" style="font-family:var(--ff-heading);font-size:var(--fs-h1);'
            f'font-weight:var(--fw-bold);color:var(--color-primary);text-align:left;'
            f'margin:var(--spacing-chapter) 0 var(--spacing-block);'
            f'text-indent:0;string-set:chapter content(text)">{inline(title)}</h1>\n{block}'
        )
    return cover_title, "\n".join(body)


def main() -> int:
    md = SRC.read_text(encoding="utf-8")
    cover_title, body = convert(md)

    cover = f"""
<section role="cover">
  <p style="font-family:var(--ff-heading);font-size:var(--fs-cover-kicker);color:var(--color-muted);text-align:center;text-indent:0;margin:5.5cm 0 0.6cm;letter-spacing:0.2em">项目陈述稿</p>
  <p style="font-family:var(--ff-heading);font-size:var(--fs-cover-title);font-weight:var(--fw-bold);color:var(--color-primary);text-align:center;text-indent:0;margin:0 0 0.4cm;line-height:1.4">杏林大健康<br>AI 智能问答平台</p>
  <p style="font-family:var(--ff-body);font-size:var(--fs-body);color:var(--color-muted);text-align:center;text-indent:0;margin:0 0 1.8cm">面试 / 答辩用 · 12 个必备问题逐条作答</p>
  <table style="width:78%;border-collapse:collapse;margin:0 auto">
    <tr>
      <td style="font-family:var(--ff-body);font-size:var(--fs-body);color:var(--color-muted);border:none;padding:0.18cm 0;text-align:left;width:38%">项目类型</td>
      <td style="font-family:var(--ff-body);font-size:var(--fs-body);border:none;padding:0.18cm 0;text-align:left">大健康领域智能问答系统（Python / FastAPI / LangGraph / Neo4j / Milvus）</td>
    </tr>
    <tr>
      <td style="font-family:var(--ff-body);font-size:var(--fs-body);color:var(--color-muted);border:none;padding:0.18cm 0;text-align:left">知识规模</td>
      <td style="font-family:var(--ff-body);font-size:var(--fs-body);border:none;padding:0.18cm 0;text-align:left">图谱实体 42,114 个 · 文献切片 1,402 条</td>
    </tr>
    <tr>
      <td style="font-family:var(--ff-body);font-size:var(--fs-body);color:var(--color-muted);border:none;padding:0.18cm 0;text-align:left">工程规模</td>
      <td style="font-family:var(--ff-body);font-size:var(--fs-body);border:none;padding:0.18cm 0;text-align:left">69 个模块 · 9,889 行代码 · 353 项自动化测试</td>
    </tr>
  </table>
</section>
"""

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="docx-page-size" content="A4">
<title>{html.escape(cover_title) or "项目陈述稿"}</title>
<style>
:root {{
  --fs-h1: 17pt;
  --fs-h2: 13.5pt;
  --fs-body: 12pt;
  --fs-small: 10.5pt;
  --fs-cover-title: 30pt;
  --fs-cover-kicker: 12pt;
  --ff-heading: "SimHei";
  --ff-body: "SimSun";
  --ff-mono: "Consolas";
  --lh-body: 1.5;
  --fw-bold: 700;
  --color-primary: #1F5C4A;
  --color-text: #1A1A1A;
  --color-muted: #5F6B66;
  --color-border: #D6E0DB;
  --color-thead: #E8F1ED;
  --spacing-paragraph: 0.22em;
  --spacing-block: 0.9em;
  --spacing-section: 1.1em;
  --spacing-chapter: 1.5em;
  --spacing-cell: 0.18cm 0.22cm;
  --layout-margin: 2.4cm 2.2cm 2.2cm 2.2cm;
}}
@page {{
  size: A4;
  margin: var(--layout-margin);
  @bottom-center {{ content: counter(page); }}
}}
@page cover {{ @bottom-center {{ content: none; }} }}
section[role="cover"] {{ page: cover; }}
</style>
</head>
<body>
{cover}
<section role="body" data-page-restart="1">
{body}
</section>
</body>
</html>
"""
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(doc, encoding="utf-8")
    print(f"html written: {DST}  chars={len(doc)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

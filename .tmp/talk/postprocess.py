"""转换后处理：页边距、表格行不跨页、表格列宽、正文行距。

convert_doc.py 只做 HTML→docx 的忠实映射，下面四件事它不处理，必须在这里补：
1. `@page margin` 不会落成 Word 页边距；
2. 表格行默认允许跨页拆开（一行的文字被切成两页）；
3. HTML 的 `width:100%` 不会变成列宽，长文本列会被挤成「每行两三个字」的竖排；
4. 正文段后距与行距按中文报告的阅读习惯统一。
"""
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

SRC = sys.argv[1] if len(sys.argv) > 1 else "D:/杏林/docs/07_项目陈述稿_杏林大健康.docx"
DST = sys.argv[2] if len(sys.argv) > 2 else SRC

doc = Document(SRC)

# 1) 页边距：与 CSS 里声明的版心一致（上下 2.4cm、左右 2.3cm）
for section in doc.sections:
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.3)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)

usable = (
    doc.sections[0].page_width
    - doc.sections[0].left_margin
    - doc.sections[0].right_margin
)

# 2) 表格：行内禁止断页、表头跨页重复、按内容分配列宽
for table in doc.tables:
    for r_idx, row in enumerate(table.rows):
        tr = row._tr
        trPr = tr.get_or_add_trPr()
        if trPr.find(qn("w:cantSplit")) is None:
            trPr.append(trPr.makeelement(qn("w:cantSplit"), {}))
        if r_idx == 0 and trPr.find(qn("w:tblHeader")) is None:
            trPr.append(trPr.makeelement(qn("w:tblHeader"), {}))

    # 列宽：以每列最长单元格为权重，卡在 6~26 之间，避免短列抢空间、
    # 也避免长列被压到只能竖排。总宽固定为版心宽度。
    cols = len(table.columns)
    weights = []
    for c in range(cols):
        lens = [len(row.cells[c].text.strip()) for row in table.rows]
        longest = min(34, max(6, max(lens) if lens else 8))
        # 0.8 次方压缩长短差：纯按字符数分配会让「0.5」这种短列抢到和正文列一样宽
        weights.append(longest ** 0.8)

    # 每列不低于 3.0cm，剩余宽度按权重再分——否则「我的参与」这类列会被挤成每行两个字
    min_w = int(Cm(3.0))
    widths = [int(usable * w / sum(weights)) for w in weights]
    short = [i for i, w in enumerate(widths) if w < min_w]
    if short and len(short) < cols:
        for i in short:
            widths[i] = min_w
        left = int(usable) - sum(widths)
        rest = [i for i in range(cols) if i not in short]
        rest_total = sum(weights[i] for i in rest) or 1
        for i in rest:
            widths[i] += int(left * weights[i] / rest_total)

    table.autofit = False
    # gridCol 与 tcW 必须同时改：Word 排表优先读 tblGrid，只改单元格宽度不会生效
    for idx, column in enumerate(table.columns):
        column.width = widths[idx]
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            cell.width = widths[idx]

    # 表头不落单：让表头行与第一行正文绑在一起，避免「表头孤零零留在页底」
    for cell in table.rows[0].cells:
        for para in cell.paragraphs:
            para.paragraph_format.keep_with_next = True

    # 单元格内文字：左对齐、段后 0，行距不再强制 20pt（否则单元格被撑高）
    for row in table.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.LEFT
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

# 3) 正文段落：段后 4pt、固定行距 20pt
for paragraph in doc.paragraphs:
    p_pr = paragraph._p.pPr
    if p_pr is not None and p_pr.find(qn("w:pStyle")) is not None:
        style_id = p_pr.find(qn("w:pStyle")).get(qn("w:val"))
        if style_id and "Heading" in style_id:
            continue
    fmt = paragraph.paragraph_format
    if fmt.space_after is None or fmt.space_after > Pt(6):
        fmt.space_after = Pt(4)
    # 固定行距 20pt：小四配 20pt 是中文报告最耐读的一档；
    # 用「倍数行距」时 Word 会按中文字体 1.3 倍行高再乘 1.5，实际到 23.4pt，页面显得很空。
    fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    fmt.line_spacing = Pt(20)

doc.save(DST)
print("post-processed:", DST)

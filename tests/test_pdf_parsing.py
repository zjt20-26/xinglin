"""PDF 解析质量回归测试。

背景：pypdf 对缺少 ToUnicode 映射的老式 CID 字体只能抽出乱码
（实测「一氧化氮在肾性高血压大鼠心肌肥厚中的作用」可读率仅 16.7%），
乱码切片既污染检索、又会被当作证据喂给模型。
修复方式：优先 PyMuPDF + 逐页择优 + 逐页可读率门禁。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from contexts.medical_qa.infrastructure.pdf_loader import (
    MIN_PAGE_READABLE,
    extract_pages,
    load_pdf_pages,
    readable_ratio,
)

PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "pdfs"

#: 曾经解析成全乱码的样本（文件名前缀 -> 修复后应达到的可读率下限）
GARBLED_CASES = [
    ("一氧化氮在肾性高血压大鼠心肌肥厚中的作用", 0.90),
    ("降钙素基因相关肽在原发性高血压病情监测中的作用", 0.90),
    ("糖尿病住院病人的能量需要", 0.90),
    ("糖尿病高血压者尿儿茶酚胺与动态血压的关系", 0.90),
]


def _find(*keywords: str) -> Path:
    for pdf in PDF_DIR.glob("*.pdf"):
        if all(k in pdf.name for k in keywords):
            return pdf
    pytest.skip(f"缺少测试样本: {keywords}")


def test_readable_ratio_distinguishes_garbled_text():
    """可读率必须能区分正常中文与乱码。"""
    assert readable_ratio("一氧化氮在肾性高血压大鼠心肌肥厚中的作用，目的：研究其机制。") > 0.95
    assert readable_ratio("①ݒၭ ᇫཬଲ ࣣᄎ ᇏ ေ") < 0.5
    assert readable_ratio("") == 0.0


@pytest.mark.integration
@pytest.mark.parametrize("keyword,floor", GARBLED_CASES)
def test_previously_garbled_pdfs_are_now_readable(keyword: str, floor: float):
    """这些文献此前是乱码，现在必须能抽出可读正文。"""
    pdf = _find(keyword)
    text = "".join(extract_pages(pdf))
    ratio = readable_ratio(text)
    assert ratio >= floor, f"{pdf.name} 可读率仅 {ratio:.1%}，解析器可能退化了"
    assert keyword[:4] in text


@pytest.mark.integration
def test_chunks_contain_real_chinese_not_mojibake():
    """切片正文必须是真实中文，不能是把乱码当内容入库。"""
    pdf = _find("一氧化氮")
    chunks = list(load_pdf_pages(pdf))
    assert chunks, "应至少解析出一页"
    body = "".join(c.text for c in chunks)
    assert readable_ratio(body) >= 0.90
    # 出现生理学词汇，说明正文被正确还原
    assert any(k in body for k in ("心肌", "高血压", "大鼠"))


@pytest.mark.integration
def test_low_readability_pages_are_dropped():
    """可读率低于门禁的页必须被丢弃，不能进向量库。"""
    for pdf in PDF_DIR.glob("*.pdf"):
        for page in load_pdf_pages(pdf):
            ratio = readable_ratio(page.text)
            assert ratio >= MIN_PAGE_READABLE * 0.9, f"{pdf.name} 第{page.page}页可读率仅 {ratio:.1%}"

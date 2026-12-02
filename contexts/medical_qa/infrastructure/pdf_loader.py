"""PDF 文献解析与切片。

产出 ``LiteratureChunk``：带 doc_id / 标题 / 来源 / 页码，保证回答可追溯（14.8）。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

from contexts.medical_qa.domain.entities import LiteratureChunk
from contexts.shared.errors import IngestError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

#: 页眉页脚噪声模式
_NOISE_PATTERNS = (
    re.compile(r"^·?\s*\d{2,5}\s*·?$"),                       # 页码
    re.compile(r"https?://\S+"),                                # 网址
    re.compile(r"[\w.\-]+@[\w.\-]+"),                           # 邮箱
    re.compile(r"^\s*第\s*\d+\s*页\s*$"),
    re.compile(r"^-\s*\d+\s*-$"),
)


@dataclass(frozen=True)
class RawPage:
    doc_id: str
    title: str
    source: str
    page: int
    text: str


#: 判定"可读文本"的字符集合：中文、英文、数字、常见中英标点与空白
_READABLE_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9\s"
    r"，。、；：（）()《》〈〉【】%．.,\-—/：；！？“”‘’·…]"
)

#: 单页可读率低于此值视为乱码/纯图页（本机实测：正常页 >0.95，乱码页 <0.35）
MIN_PAGE_READABLE = 0.55

#: 整篇可读率低于此值时，换另一个解析器重试（不同库对 CID 字体的还原能力不同）
MIN_DOC_READABLE = 0.80


def readable_ratio(text: str) -> float:
    """可读字符占比，用于识别 PDF 字体编码缺失导致的乱码。"""
    if not text:
        return 0.0
    return len(_READABLE_RE.findall(text)) / len(text)


def _extract_pages_pymupdf(path: Path) -> list[str]:
    """PyMuPDF（MuPDF 引擎）：对老式 CID 字体的还原能力明显强于 pypdf。"""
    import pymupdf  # 延迟导入，缺依赖时不拖慢其他功能

    doc = pymupdf.open(str(path))
    try:
        return [page.get_text() or "" for page in doc]
    finally:
        doc.close()


def _extract_pages_pypdf(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # 单页失败不影响整篇
            logger.warning("pypdf 单页解析失败 %s: %s", path.name, exc)
            pages.append("")
    return pages


#: 按优先级排列的解析器；整篇可读率不达标时依次回退
_EXTRACTORS = (("pymupdf", _extract_pages_pymupdf), ("pypdf", _extract_pages_pypdf))


def extract_pages(path: Path) -> list[str]:
    """抽取整篇文本：逐页在多个解析器之间择优（不同库对 CID 字体的还原能力不同）。

    逐页择优比整篇择优更稳：同一篇 PDF 里，正文页可能 pypdf 更好，而公式页 PyMuPDF 更好。
    """
    results: list[tuple[str, list[str]]] = []
    errors: list[str] = []
    for name, fn in _EXTRACTORS:
        try:
            results.append((name, fn(path)))
        except Exception as exc:  # 缺依赖或文件损坏
            errors.append(f"{name}: {exc}")

    if not results:
        raise IngestError(f"无法解析 PDF: {path.name}", detail="; ".join(errors) or "无可用解析器")
    if len(results) == 1:
        pages = results[0][1]
    else:
        # 页数可能不一致（某库漏页），按较短的对齐，避免错位
        count = min(len(p) for _, p in results)
        pages = []
        picked = {"pymupdf": 0, "pypdf": 0}
        for i in range(count):
            best = max(results, key=lambda kv: readable_ratio(kv[1][i]))
            pages.append(best[1][i])
            picked[best[0]] = picked.get(best[0], 0) + 1
        # 较长的一方多出来的页直接接在后面
        for name, p in results:
            if len(p) > count:
                pages.extend(p[count:])
        logger.debug("逐页择优 %s: %s", path.name, picked)

    score = readable_ratio("".join(pages))
    if score < MIN_DOC_READABLE:
        logger.warning("文献可读率偏低 %.1f%%，OCR 才能进一步改善: %s", score * 100, path.name)
    return pages


def doc_id_of(path: Path) -> str:
    return hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:12]


def clean_title(filename: str) -> str:
    """去掉 PDF 文件名里的技术后缀（_NormalPdf、(1) 等）。"""
    name = Path(filename).stem
    for _ in range(3):  # 允许 "xxx_NormalPdf (1)" 这类叠加后缀
        before = name
        name = re.sub(r"\s*\(\d+\)\s*$", "", name)
        name = re.sub(r"[_\-\s]*[Nn]ormal[Pp]df\s*$", "", name)
        name = name.strip(" _-")
        if name == before:
            break
    return name.strip() or Path(filename).stem


def clean_text(text: str) -> str:
    """清洗：去页眉页脚/网址、合并断行、压缩空白。"""
    if not text:
        return ""
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if any(p.search(line) for p in _NOISE_PATTERNS):
            continue
        # 中文排版常把一个句子拆成多行，长度很短的续行直接拼接
        lines.append(line)
    merged = ""
    for line in lines:
        if merged and (len(line) <= 2 or merged.endswith(("，", "、", "；", "："))):
            merged += line
        elif merged:
            merged += "\n" + line
        else:
            merged = line
    merged = re.sub(r"[ \t\u3000]+", " ", merged)
    merged = re.sub(r"\n{3,}", "\n\n", merged)
    return merged.strip()


def split_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """句级滑窗切分，尽量不切断句子。"""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # 按句末标点与换行切成句子
    sentences = re.split(r"(?<=[。！？；\n])", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        if len(buf) + len(sent) <= chunk_size:
            buf += sent
            continue
        if buf:
            chunks.append(buf)
        # 处理超长单句
        while len(sent) > chunk_size:
            chunks.append(sent[:chunk_size])
            sent = sent[chunk_size - overlap:] if overlap else sent[chunk_size:]
        buf = sent

    if buf:
        chunks.append(buf)

    # 加重叠，提升召回
    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for prev, cur in zip(chunks, chunks[1:]):
            tail = prev[-overlap:] if len(prev) > overlap else prev
            overlapped.append(tail + cur)
        chunks = overlapped

    return [c.strip() for c in chunks if len(c.strip()) >= 20]


def load_pdf_pages(path: Path) -> Iterator[RawPage]:
    """逐页抽取 PDF 文本（自动择优解析器 + 逐页质量门禁）。"""
    title = clean_title(path.name)
    did = doc_id_of(path)
    pages = extract_pages(path)

    for idx, raw in enumerate(pages, start=1):
        ratio = readable_ratio(raw)
        if ratio < MIN_PAGE_READABLE:
            # 纯图页 / 仍无法还原的页：宁可丢弃，也不要让乱码进向量库污染检索
            logger.debug("跳过低可读页 %s 第%d页（可读率 %.1f%%）", path.name, idx, ratio * 100)
            continue
        cleaned = clean_text(raw)
        if len(cleaned) < 30:  # 封面/纯图页
            continue
        yield RawPage(doc_id=did, title=title, source=path.name, page=idx, text=cleaned)


def iter_pdf_chunks(
    pdf_dir: Path,
    chunk_size: int = 400,
    overlap: int = 80,
    limit_files: Optional[int] = None,
) -> Iterator[LiteratureChunk]:
    """把目录下所有 PDF 转成切片流。"""
    pdf_dir = Path(pdf_dir)
    if not pdf_dir.exists():
        raise IngestError(f"文献目录不存在: {pdf_dir}")

    files = sorted(pdf_dir.glob("*.pdf"))
    if limit_files:
        files = files[:limit_files]
    if not files:
        raise IngestError(f"文献目录为空: {pdf_dir}")

    for path in files:
        page_count = 0
        chunk_count = 0
        for page in load_pdf_pages(path):
            page_count += 1
            for i, piece in enumerate(split_text(page.text, chunk_size, overlap)):
                chunk_count += 1
                yield LiteratureChunk(
                    chunk_id=f"{page.doc_id}-p{page.page}-c{i}",
                    doc_id=page.doc_id,
                    title=page.title,
                    source=page.source,
                    page=page.page,
                    content=piece,
                )
        logger.info("解析完成 %s：%d 页 → %d 片段", path.name, page_count, chunk_count)


def collect_chunks(pdf_dir: Path, **kwargs) -> list[LiteratureChunk]:
    return list(iter_pdf_chunks(pdf_dir, **kwargs))

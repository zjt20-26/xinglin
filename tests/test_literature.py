"""S4：文献入库 + 向量检索集成测试（使用独立测试库，不污染生产集合）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from contexts.medical_qa.application.use_cases.ingest_literature import IngestLiteratureUseCase
from contexts.medical_qa.domain.entities import LiteratureChunk
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.medical_qa.infrastructure.milvus_literature_repository import (
    MilvusLiteratureRepository,
)
from contexts.medical_qa.infrastructure.pdf_loader import (
    clean_text,
    clean_title,
    iter_pdf_chunks,
    split_text,
)
from contexts.shared.errors import IngestError

TEST_URI = "D:/milvus_lite/test_literature.db"
TEST_COLLECTION = "test_literature"

pytestmark = pytest.mark.integration


# ---------------- 纯函数（无需依赖） ----------------
def test_clean_title_strips_suffix():
    assert clean_title("肠道菌群_ NormalPdf.pdf") == "肠道菌群"
    assert clean_title("某文献_NormalPdf (1).pdf") == "某文献"


def test_clean_text_removes_noise():
    raw = "·3873·\nhttps://www.chinagp.net\n正文第一句。\n正文第二句。"
    out = clean_text(raw)
    assert "https" not in out and "3873" not in out
    assert "正文第一句" in out


def test_split_text_respects_size_and_overlap():
    text = "这是一个测试句子。" * 100
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 260 for c in chunks)
    assert all(c.strip() for c in chunks)


def test_split_short_text_single_chunk():
    assert split_text("短文本内容测试") == ["短文本内容测试"]


def test_missing_dir_raises():
    with pytest.raises(IngestError):
        list(iter_pdf_chunks(Path("D:/not_exists_pdf_dir")))


# ---------------- 真实入库 ----------------
@pytest.fixture(scope="module")
def repo():
    r = MilvusLiteratureRepository(uri=TEST_URI, collection=TEST_COLLECTION)
    yield r
    r.close()


def test_ingest_one_pdf_and_search(repo):
    pdf_dir = Path("data/pdfs")
    if not pdf_dir.exists():
        pytest.skip("无文献目录")

    use_case = IngestLiteratureUseCase(repo, pdf_dir=pdf_dir)
    report = use_case.execute(reset=True, limit_files=1)
    assert report.chunks > 0
    assert report.written == report.chunks
    assert repo.count() >= report.chunks

    hits = repo.search("2型糖尿病的治疗药物与心肾获益", top_k=3)
    assert hits, "应检索到相关文献片段"
    assert hits[0].score > 0.3
    assert hits[0].title and hits[0].page > 0
    # 相关性排序：得分递减
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_empty_query(repo):
    assert repo.search("   ") == []


def test_index_dedup_by_chunk_id(repo):
    """重复写入同一 chunk_id 不应产生重复行（主键覆盖语义由 Milvus upsert 保证）。"""
    chunk = LiteratureChunk(
        chunk_id="dup-1", doc_id="d-dup", title="去重测试", source="x.pdf", page=1,
        content="这是一段用于验证主键去重的测试内容，长度足够。",
    )
    repo.index_chunks([chunk])
    repo.index_chunks([chunk])
    hits = repo.search("主键去重的测试内容", top_k=5)
    assert sum(1 for h in hits if h.chunk_id == "dup-1") == 1


def test_entity_type_unchanged_sanity():
    assert EntityType.DISEASE.value == "Disease"

"""混合检索：BM25 词法索引 + 向量检索 RRF 融合（单元层，无外部依赖）。"""
from __future__ import annotations

from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.domain.entities import LiteratureChunk
from contexts.medical_qa.domain.lexical import BM25Index, query_terms, tokenize
from contexts.shared.config import Settings


def _chunk(cid: str, content: str, score: float = 0.0) -> LiteratureChunk:
    return LiteratureChunk(
        chunk_id=cid, doc_id="d", title="论文", source="x.pdf", page=1, content=content, score=score
    )


# ---------------- 分词与打分 ----------------
def test_tokenize_keeps_ascii_terms_and_cjk_bigrams():
    tokens = tokenize("二甲双胍 metformin 500mg")
    assert "metformin" in tokens
    assert "500" in tokens
    assert "二甲" in tokens and "双胍" in tokens


def test_query_terms_drop_stop_chars():
    terms = query_terms("高血压的用药是什么")
    assert "的" not in terms and "是" not in terms
    assert "高血" in terms


def test_bm25_prefers_document_with_rare_term():
    index = BM25Index(
        [
            ("a", "高血压患者的血压管理与生活方式干预"),
            ("b", "盐酸二甲双胍片用于2型糖尿病降糖治疗"),
            ("c", "糖尿病饮食控制与运动"),
        ]
    )
    hits = index.search("二甲双胍", top_k=3, min_coverage=0.5)
    assert hits and hits[0].chunk_id == "b"
    assert hits[0].coverage == 1.0


def test_bm25_rejects_unrelated_query_by_coverage():
    index = BM25Index(
        [
            ("a", "高血压患者的血压管理"),
            ("b", "糖尿病饮食控制"),
        ]
    )
    # 查询主体词在语料里不存在 → 覆盖率低 → 不应召回
    assert index.search("量子纠缠对健康的影响", top_k=5, min_coverage=0.5) == []


# ---------------- 融合 ----------------
class _FakeLiterature:
    def __init__(self, vector_hits, keyword_hits):
        self._vector = vector_hits
        self._keyword = keyword_hits
        self.keyword_calls = 0

    def health(self) -> bool:
        return True

    def count(self) -> int:
        return len(self._vector) + len(self._keyword)

    def ensure_ready(self) -> None:
        return None

    def search(self, query, top_k=5, score_threshold=0.0):
        return self._vector[:top_k]

    def keyword_search(self, query, top_k=5, min_coverage=0.5):
        self.keyword_calls += 1
        return self._keyword[:top_k]


class _FakeGraph:
    def health(self) -> bool:
        return True


def test_hybrid_unions_vector_and_keyword_hits():
    lit = _FakeLiterature([_chunk("v1", "向量召回的片段")], [_chunk("k1", "关键词命中的片段")])
    builder = EvidenceBuilder(_FakeGraph(), lit, Settings())

    hits = builder.search_literature_multi(["二甲双胍的作用"])
    ids = [h.chunk_id for h in hits]
    assert "v1" in ids and "k1" in ids


def test_keyword_path_can_be_disabled():
    lit = _FakeLiterature([_chunk("v1", "向量召回的片段")], [_chunk("k1", "关键词命中的片段")])
    builder = EvidenceBuilder(_FakeGraph(), lit, Settings(retrieval_keyword_enabled=False))

    hits = builder.search_literature_multi(["二甲双胍的作用"])
    assert [h.chunk_id for h in hits] == ["v1"]
    assert lit.keyword_calls == 0


def test_hybrid_returns_empty_when_both_paths_miss():
    lit = _FakeLiterature([], [])
    builder = EvidenceBuilder(_FakeGraph(), lit, Settings())
    assert builder.search_literature_multi(["量子纠缠对健康有什么影响"]) == []


def test_keyword_failure_does_not_break_retrieval():
    class _Broken(_FakeLiterature):
        def keyword_search(self, query, top_k=5, min_coverage=0.5):
            raise RuntimeError("bm25 down")

    lit = _Broken([_chunk("v1", "向量召回的片段")], [])
    builder = EvidenceBuilder(_FakeGraph(), lit, Settings())
    assert [h.chunk_id for h in builder.search_literature_multi(["高血压"])] == ["v1"]

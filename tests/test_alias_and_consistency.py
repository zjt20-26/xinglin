"""D5 术语归一 + D7 实体一致性校验（纯单测，不需要 Neo4j/Milvus）。"""
from __future__ import annotations

import pytest

from contexts.medical_qa.application.services.evidence_builder import EntityResolver, EvidenceBuilder
from contexts.medical_qa.domain.aliases import entity_variants
from contexts.medical_qa.domain.entities import LiteratureChunk, RelatedItem
from contexts.medical_qa.domain.value_objects import EntityType


# ---------------- D5：别名与形态变体 ----------------
def test_alias_maps_types_and_abbreviations():
    assert entity_variants("2型糖尿病")[0] == "糖尿病"
    assert entity_variants("慢阻肺")[0] == "慢性阻塞性肺疾病"
    assert entity_variants("心梗")[0] == "心肌梗死"
    assert entity_variants("高血压病")[0] == "高血压"
    assert entity_variants("甲状腺功能亢进")[0] == "甲亢"


def test_drug_alias_and_form_variants():
    assert "盐酸二甲双胍片" in entity_variants("二甲双胍")
    # 带剂型的名字要能回到通用名，否则文献里写「二甲双胍」就匹配不上
    assert "二甲双胍" in entity_variants("盐酸二甲双胍片")


def test_plain_names_are_not_given_fake_form_suffix():
    """「感冒」不能变成「感冒片」——只有含药名词根的才补剂型。"""
    assert entity_variants("感冒") == ["感冒"]
    assert entity_variants("心梗") == ["心肌梗死", "心梗"], "疾病名不补剂型"


class _FakeGraph:
    """只认标准名的最小图谱：简称必须靠 resolver 自己转换。"""

    def __init__(self, names):
        self.names = set(names)

    def find_entities_by_keyword(self, name, expected=None, limit=5):
        if name in self.names:
            return [RelatedItem(name, expected or EntityType.DISEASE)]
        return []


def test_resolver_tries_alias_before_giving_up():
    resolver = EntityResolver(_FakeGraph({"糖尿病", "甲亢"}))
    assert resolver.resolve("2型糖尿病").name == "糖尿病"
    assert resolver.resolve("甲状腺功能亢进").name == "甲亢"
    assert resolver.resolve("完全不存在的名字") is None


# ---------------- D7：文献实体一致性校验 ----------------
class _FakeLiterature:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=5, score_threshold=None):
        return self.chunks[:top_k]

    def keyword_search(self, query, top_k=5, min_coverage=0.5):
        return []


def _chunk(cid, text):
    return LiteratureChunk(cid, "d" + cid, "标题", "x.pdf", 1, text)


def _builder(chunks):
    return EvidenceBuilder(graph=_FakeGraph(set()), literature=_FakeLiterature(chunks))


def test_entity_check_drops_unrelated_chunks():
    builder = _builder(
        [
            _chunk("c1", "痛风患者的降尿酸治疗应分期进行。"),
            _chunk("c2", "迷走神经刺激在脑卒中后上肢运动障碍中的研究。"),
        ]
    )
    hits = builder.search_literature_multi(["痛风 用药"], top_k=5, anchors=["痛风"])
    assert [h.chunk_id for h in hits] == ["c1"], "主体名没出现的片段必须丢弃"


def test_entity_check_keeps_everything_without_anchor():
    builder = _builder([_chunk("c1", "痛风的治疗"), _chunk("c2", "完全无关的内容")])
    hits = builder.search_literature_multi(["痛风 用药"], top_k=5)
    assert len(hits) == 2


def test_entity_check_can_be_disabled(monkeypatch):
    builder = _builder([_chunk("c1", "痛风的治疗"), _chunk("c2", "完全无关的内容")])
    monkeypatch.setattr(builder._settings, "retrieval_entity_check", False)
    hits = builder.search_literature_multi(["痛风 用药"], top_k=5, anchors=["痛风"])
    assert len(hits) == 2, "开关关闭后应退回纯向量召回"


def test_entity_check_uses_drug_alias():
    """主体是「盐酸二甲双胍片」时，文献里写「二甲双胍」也要保留。"""
    builder = _builder([_chunk("c1", "二甲双胍可改善胰岛素抵抗。")])
    hits = builder.search_literature_multi(
        ["二甲双胍 机制"], top_k=5, anchors=["盐酸二甲双胍片"]
    )
    assert [h.chunk_id for h in hits] == ["c1"]

"""轻量词法检索（BM25），与向量检索互补。

为什么需要它：
- 向量模型（MiniLM）对**专有名词**不敏感：「二甲双胍」「血清肌酸激酶」这类词在
  384 维空间里与相邻语义挤在一起，容易召回泛化内容；
- 关键词检索对**精确术语**是强项，但单独用召回不足、且容易被高频词带偏。

因此本模块只提供确定性的词法打分，融合（RRF）与阈值判断由上层负责。
中文不引第三方分词：按「单字 + 相邻二元词」切分，配合 BM25 的 IDF 抑制高频字，
在千级切片上精度足够，且无新依赖。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

#: 连续中文片段
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
#: 英文单词 / 数字（含小数、百分号前的数字）
_ASCII_TOKEN = re.compile(r"[a-zA-Z]+|[0-9]+(?:\.[0-9]+)?")

#: 查询侧忽略的单字（虚词），避免"的/了/是"把覆盖率撑高
_STOP_CHARS = frozenset("的了和与及或是在有对为也就都而及其被把从到吗呢吧啊呀什怎如何个这那些")

#: 单字与二元词都进索引；单字保证召回，二元词保证精度
def tokenize(text: str) -> list[str]:
    """把文本切成检索词（英文/数字按词，中文按单字 + 二元词）。"""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = [m.group(0) for m in _ASCII_TOKEN.finditer(lowered)]

    for run in _CJK_RUN.findall(lowered):
        tokens.extend(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def query_terms(text: str) -> list[str]:
    """查询词：去重、去掉虚词单字、丢掉纯符号。"""
    seen: dict[str, None] = {}
    for token in tokenize(text):
        if len(token) == 1 and token in _STOP_CHARS:
            continue
        if token.strip():
            seen.setdefault(token, None)
    return list(seen)


@dataclass(frozen=True)
class LexicalHit:
    """词法检索的一条命中。"""

    chunk_id: str
    score: float
    coverage: float          # 命中词占查询词的 IDF 比重（0~1）
    matched: tuple[str, ...] = field(default_factory=tuple)


class BM25Index:
    """内存 BM25（k1=1.5, b=0.75），一次性构建、只读查询。

    规模：1400 条 × 400 字 ≈ 数十万词项，构建亚秒级，内存可忽略。
    """

    def __init__(
        self,
        docs: Iterable[tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._postings: dict[str, dict[int, int]] = {}
        self._lengths: list[int] = []
        self._ids: list[str] = []

        for doc_id, text in docs:
            tokens = tokenize(text)
            self._ids.append(doc_id)
            self._lengths.append(len(tokens))
            tf = Counter(tokens)
            for term, count in tf.items():
                self._postings.setdefault(term, {})[len(self._ids) - 1] = count

        self._total = len(self._ids)
        self._avgdl = (sum(self._lengths) / self._total) if self._total else 0.0

    def __len__(self) -> int:
        return self._total

    @property
    def doc_ids(self) -> list[str]:
        return list(self._ids)

    def _idf(self, term: str) -> float:
        df = len(self._postings.get(term, ()))
        return math.log(1 + (self._total - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_coverage: float = 0.5,
    ) -> list[LexicalHit]:
        """返回词法命中的前 top_k 条（已按覆盖率门槛过滤）。"""
        if not self._total or not (query or "").strip():
            return []

        terms = query_terms(query)
        if not terms:
            return []

        idf = {t: self._idf(t) for t in terms}
        total_idf = sum(idf.values()) or 1.0

        scores: dict[int, float] = {}
        matched: dict[int, list[str]] = {}
        matched_idf: dict[int, float] = {}
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            weight = idf[term]
            for idx, tf in postings.items():
                length = self._lengths[idx] or 1
                denom = tf + self._k1 * (1 - self._b + self._b * length / (self._avgdl or 1))
                scores[idx] = scores.get(idx, 0.0) + weight * tf * (self._k1 + 1) / denom
                matched.setdefault(idx, []).append(term)
                matched_idf[idx] = matched_idf.get(idx, 0.0) + weight

        hits: list[LexicalHit] = []
        for idx, score in scores.items():
            coverage = matched_idf[idx] / total_idf
            if coverage < min_coverage:
                continue
            hits.append(
                LexicalHit(
                    chunk_id=self._ids[idx],
                    score=round(score, 4),
                    coverage=round(coverage, 3),
                    matched=tuple(sorted(matched.get(idx, []))),
                )
            )
        hits.sort(key=lambda h: (-h.coverage, -h.score))
        return hits[: max(1, int(top_k))]

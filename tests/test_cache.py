"""S8：缓存与并发幂等测试。"""
from __future__ import annotations

import threading
import time

import pytest

from contexts.medical_qa.application.use_cases.ask_question import AskQuestionUseCase
from contexts.medical_qa.domain.value_objects import AnswerStatus
from contexts.medical_qa.infrastructure.memory_cache import (
    SingleFlight,
    TTLCache,
    cache_key,
    normalize_question,
)


# ---------------- 纯单元 ----------------
def test_normalize_ignores_punctuation_and_space():
    assert normalize_question("感冒 有哪些症状？") == normalize_question("感冒有哪些症状")


def test_cache_key_stable():
    assert cache_key("感冒有哪些症状？") == cache_key("感冒有哪些症状")
    assert cache_key("感冒有哪些症状") != cache_key("感冒不能吃什么")


def test_ttl_cache_set_get_expire():
    c = TTLCache(max_size=2, ttl_seconds=1)
    c.set("a", {"v": 1})
    assert c.get("a") == {"v": 1}
    time.sleep(1.1)
    assert c.get("a") is None


def test_ttl_cache_lru_eviction():
    c = TTLCache(max_size=2, ttl_seconds=60)
    c.set("a", 1)
    c.set("b", 2)
    c.set("c", 3)
    assert c.get("a") is None and c.get("c") == 3


def test_cache_stats():
    c = TTLCache()
    c.set("k", 1)
    c.get("k")
    c.get("miss")
    stats = c.stats()
    assert stats["hits"] == 1 and stats["misses"] == 1


def test_single_flight_runs_once():
    flight = SingleFlight()
    calls = {"n": 0}

    def work():
        calls["n"] += 1
        time.sleep(0.2)
        return "done"

    results = []

    def runner():
        results.append(flight.run("same", work))

    threads = [threading.Thread(target=runner) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    leaders = [r for r in results if r[1]]
    assert calls["n"] == 1
    assert len(leaders) == 1
    assert any(r[0] == "done" for r in results)


# ---------------- 与真实依赖结合 ----------------
class _StubGraph:
    def health(self):
        return True

    def find_entities_by_keyword(self, *a, **k):
        return []

    def get_profile(self, *a, **k):
        return None

    def get_related(self, *a, **k):
        return []

    def get_counts(self):
        return {}


class _StubLiterature:
    def health(self):
        return True

    def search(self, *a, **k):
        return []

    def count(self):
        return 0

    def ensure_ready(self):
        return None


def _make_use_case(cache=None):
    return AskQuestionUseCase(_StubGraph(), _StubLiterature(), cache=cache)


@pytest.mark.integration
def test_same_question_second_time_cached(monkeypatch):
    """同一问题第二次命中缓存，不再调用图（FR-028）。"""
    calls = {"n": 0}
    uc = _make_use_case(cache=TTLCache(max_size=4, ttl_seconds=60))
    original = uc._run

    def counting(*a, **k):
        calls["n"] += 1
        return original(*a, **k)

    monkeypatch.setattr(uc, "_run", counting)

    a1 = uc.execute("完全不存在的亚健康状态ZZZ有什么症状")
    a2 = uc.execute("完全不存在的亚健康状态ZZZ有什么症状？")  # 标点不同应命中同一 key
    assert a1.cached is False
    assert a2.cached is True
    assert calls["n"] == 1


@pytest.mark.integration
def test_rejected_not_cached(monkeypatch):
    uc = _make_use_case(cache=TTLCache(max_size=4, ttl_seconds=60))
    a1 = uc.execute("DROP DATABASE neo4j")
    a2 = uc.execute("DROP DATABASE neo4j")
    assert a1.status is AnswerStatus.REJECTED
    assert a2.cached is False


@pytest.mark.integration
def test_cache_failure_does_not_break_answer():
    class BrokenCache:
        def get(self, key):
            raise RuntimeError("cache down")

        def set(self, key, value, ttl=None):
            raise RuntimeError("cache down")

        def clear(self):
            pass

    uc = _make_use_case(cache=BrokenCache())
    ans = uc.execute("你好")
    assert ans.status is AnswerStatus.OK
    assert ans.text


@pytest.mark.integration
def test_concurrent_same_question_merged(monkeypatch):
    calls = {"n": 0}
    uc = _make_use_case(cache=TTLCache(max_size=8, ttl_seconds=60))
    original = uc._run

    def slow(*a, **k):
        calls["n"] += 1
        time.sleep(0.5)
        return original(*a, **k)

    monkeypatch.setattr(uc, "_run", slow)

    out = []

    def runner():
        out.append(uc.execute("高血压患者不能吃什么"))

    threads = [threading.Thread(target=runner) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert calls["n"] == 1
    assert len(out) == 3
    assert all(a.text for a in out)

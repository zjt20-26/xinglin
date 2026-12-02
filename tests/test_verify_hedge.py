"""依据校验放宽（12.5）：限定/免责话术豁免。

覆盖两点：
1. 领域层 ``HedgeFilter`` / ``SupportChecker`` 的确定性规则；
2. 校验节点在 LLM 校验器误判合规话术时，仍能保留 ``grounded=True``。
"""
from __future__ import annotations

from contexts.medical_qa.application.agent.nodes import QANodes, VerifyResult
from contexts.medical_qa.application.agent.state import empty_state
from contexts.medical_qa.domain.entities import Evidence, RelatedItem
from contexts.medical_qa.domain.services import HedgeFilter, SupportChecker
from contexts.medical_qa.domain.value_objects import EntityType


def _evidence() -> Evidence:
    return Evidence(
        subject="感冒",
        items=[RelatedItem("发热", EntityType.SYMPTOM), RelatedItem("咳嗽", EntityType.SYMPTOM)],
    )


# ---------------- 领域层规则 ----------------
def test_hedge_filter_keeps_assertions_drops_disclaimers():
    text = "感冒常见症状是发热、咳嗽，建议及时咨询专业医生。"
    out = HedgeFilter().assertive_text(text)
    assert "发热" in out and "咳嗽" in out
    assert "咨询" not in out


def test_hedge_filter_detects_pure_hedge_text():
    f = HedgeFilter()
    assert f.is_nonassertive("现有资料未涵盖该问题，建议咨询专业医生。") is True
    assert f.is_nonassertive("感冒常见症状是发热、咳嗽。") is False
    assert f.is_nonassertive("") is True


def test_hedge_filter_exempts_claims_from_verifier():
    f = HedgeFilter()
    claims = ["建议及时咨询专业医生", "以上内容仅供参考", "发热可持续 3 至 5 天"]
    assert f.filter_claims(claims) == ["发热可持续 3 至 5 天"]


def test_support_checker_ignores_hedge_sentences():
    ok, cov = SupportChecker().evaluate("感冒常见症状是发热、咳嗽。建议咨询专业医生。", _evidence())
    assert ok is True and cov == 1.0


def test_support_checker_hedge_only_answer_is_partial():
    """纯话术回答（= 拒绝作答）没有可核对断言，按 partial 处理，与措辞无关。"""
    ok, cov = SupportChecker().evaluate("现有资料未涵盖该问题，建议咨询专业医生。", _evidence())
    assert ok is False and cov == 0.0
    theta = "这部分内容尚不明确，不便给出具体指导。"
    assert SupportChecker().evaluate(theta, _evidence())[0] is False


# ---------------- 校验节点（注入假 LLM） ----------------
class _Structured:
    def __init__(self, payload: VerifyResult, seen: list[str]) -> None:
        self._payload = payload
        self._seen = seen

    def invoke(self, messages):
        self._seen.append(messages[-1][1])
        return self._payload


class _FakeLLM:
    """模拟校验器的误判：把合规话术列为 unsupported。"""

    def __init__(self, payload: VerifyResult) -> None:
        self._payload = payload
        self.seen: list[str] = []

    def with_structured_output(self, _model):
        return _Structured(self._payload, self.seen)


def _verify_with(payload: VerifyResult, answer: str):
    llm = _FakeLLM(payload)
    nodes = QANodes(builder=object(), llm_factory=lambda _t: llm)  # type: ignore[arg-type]
    state = empty_state("感冒有哪些症状")
    state.update({"evidence": _evidence(), "answer_text": answer, "grounded": True})
    out = nodes.verify(state)
    return out, llm


def test_verify_exempts_hedge_only_claims():
    out, llm = _verify_with(
        VerifyResult(supported=False, unsupported=["建议咨询专业医生"]),
        "感冒常见症状是发热、咳嗽，建议咨询专业医生。",
    )
    assert out["grounded"] is True
    assert "verify:hedge_exempted" in out["steps"]
    # 交给校验器的文本不应包含免责话术
    assert "咨询" not in llm.seen[0]


def test_verify_still_rejects_real_unsupported_claim():
    out, _ = _verify_with(
        VerifyResult(supported=False, unsupported=["服用某药 3 天即可痊愈"]),
        "感冒常见症状是发热、咳嗽，服用某药 3 天即可痊愈。",
    )
    assert out["grounded"] is False
    assert any("服用某药" in c for c in out["caveats"])


def test_verify_skips_llm_when_no_assertion():
    out, llm = _verify_with(
        VerifyResult(supported=False, unsupported=["任何内容"]),
        "现有资料未涵盖该问题，建议咨询专业医生。",
    )
    assert out["grounded"] is False
    assert "verify:no_claims" in out["steps"]
    assert llm.seen == []

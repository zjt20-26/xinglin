"""临时探针：验证症状群反查在真实图谱上的效果（跑完即删）。"""
from __future__ import annotations

import time

from contexts.medical_qa.application.services.evidence_builder import EvidenceBuilder
from contexts.medical_qa.domain.differential import compose_candidate_answer
from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository


class NullLit:
    def health(self) -> bool:
        return False

    def search(self, *a, **k):
        return []

    def count(self) -> int:
        return 0


QUESTIONS = [
    "发热咳嗽咳痰5天，右下肺闻及湿啰音，考虑什么病",
    "多饮多尿多食伴体重下降3个月，可能是什么病",
    "反复上腹痛3年，空腹时加重，进食后缓解，考虑什么",
    "活动后气促，双下肢凹陷性水肿，夜间不能平卧",
    "突发左侧肢体无力伴言语不清2小时",
    "突发胸骨后压榨性疼痛2小时，向左肩放射，伴大汗",
    "发热、咳嗽、咽痛、流涕3天",
    "头痛、恶心、呕吐",
]


def main() -> None:
    graph = Neo4jGraphRepository()
    builder = EvidenceBuilder(graph, NullLit())
    lines: list[str] = [f"health={graph.health()}"]

    t0 = time.time()
    lex = builder.symptom_lexicon()
    lines.append(f"词表构建={time.time() - t0:.2f}s 词条={len(lex._patterns) if lex else 0}")  # noqa: SLF001

    for q in QUESTIONS:
        hits = builder.match_symptoms(q)
        t = time.time()
        evidence, candidates, uncovered = builder.build_differential(hits)
        cost = time.time() - t
        lines.append(f"\n## {q}\n识别症状({len(hits)}): {'、'.join(hits) or '无'}")
        lines.append(f"候选({len(candidates)}) 耗时={cost:.2f}s 未覆盖: {'、'.join(uncovered) or '无'}")
        for c in candidates:
            lines.append(
                f"- {c.disease} matched={c.matched} total={c.total_symptoms} "
                f"cov={c.coverage} jac={c.jaccard} {c.confidence}"
            )
        if not candidates:
            lines.append("- （无）")
        lines.append("回答预览：\n" + compose_candidate_answer(hits, candidates, uncovered))

    with open("logs/diff_probe.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()

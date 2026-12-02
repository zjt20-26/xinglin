"""临时探针：看哪些疾病名命中了症状群句子（跑完即删）。"""
from __future__ import annotations

from contexts.medical_qa.domain.differential import compact
from contexts.medical_qa.domain.value_objects import EntityType
from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository

QUESTIONS = [
    "发热咳嗽咳痰5天，右下肺闻及湿啰音，考虑什么病",
    "糖尿病合并高血压怎么选降压药",
    "高血压患者头晕头痛怎么办",
]


def main() -> None:
    g = Neo4jGraphRepository()
    diseases = [n for n in g.list_entity_names(EntityType.DISEASE) if len(compact(n)) >= 2]
    symptoms = set(g.list_entity_names(EntityType.SYMPTOM))
    lines = [f"diseases={len(diseases)}"]
    for q in QUESTIONS:
        hay = compact(q)
        hits = sorted({d for d in diseases if len(compact(d)) >= 2 and compact(d) in hay}, key=len, reverse=True)
        lines.append(f"\n## {q}")
        lines.append("命中疾病: " + "、".join(f"{h}{'[兼症状]' if h in symptoms else ''}" for h in hits[:20]))
    with open("logs/mask_probe.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()

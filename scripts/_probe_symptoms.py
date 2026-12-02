"""临时探针 2：检查症状词典与信息量（跑完即删）。"""
from __future__ import annotations

from contexts.medical_qa.domain.value_objects import EntityType
from contexts.medical_qa.infrastructure.neo4j_graph_repository import Neo4jGraphRepository


def main() -> None:
    g = Neo4jGraphRepository()
    names = g.list_entity_names(EntityType.SYMPTOM)
    lines = [f"total={len(names)}"]
    lines.append("含'发热'的名称: " + "、".join([n for n in names if "发热" in n][:20]))
    lines.append("含'啰音'的名称: " + "、".join([n for n in names if "啰音" in n][:10]))
    lines.append("含'气促'的名称: " + "、".join([n for n in names if "气促" in n][:10]))
    lines.append("含'水肿'的名称: " + "、".join([n for n in names if "水肿" in n][:10]))
    lines.append("含'言语'的名称: " + "、".join([n for n in names if "言语" in n][:10]))
    lines.append("含'胸'的名称: " + "、".join([n for n in names if "胸" in n][:15]))

    with g._session() as s:  # noqa: SLF001
        for kw in ("发热", "咳嗽", "咳痰", "湿啰音", "多饮", "多尿", "头痛", "恶心", "呕吐", "腹痛", "气促"):
            row = s.run(
                "MATCH (s:Symptom {name:$n})<-[:has_symptom]-(d:Disease) "
                "RETURN count(d) AS df",
                n=kw,
            ).single()
            lines.append(f"df({kw}) = {row['df'] if row else 'MISSING'}")

        total = s.run("MATCH (d:Disease) RETURN count(d) AS c").single()["c"]
        lines.append(f"diseases={total}")

        for d in ("肺炎", "大叶性肺炎", "感冒", "病毒性感冒", "脑炎", "肺结核"):
            rows = list(
                s.run(
                    "MATCH (d:Disease {name:$n})-[:has_symptom]->(s:Symptom) RETURN s.name AS s",
                    n=d,
                )
            )
            lines.append(f"{d} 症状({len(rows)}): " + "、".join(r["s"] for r in rows[:15]))

    with open("logs/symptom_probe.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()

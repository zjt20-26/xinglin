"""临时探针：调用本地问答接口并写入 UTF-8 结果（跑完即删）。"""
from __future__ import annotations

import json
import urllib.request

QUESTIONS = [
    "发热咳嗽咳痰5天，右下肺闻及湿啰音，考虑什么病",
    "多饮多尿多食伴体重下降3个月，可能是什么病",
    "糖尿病合并高血压怎么选降压药",
    "高血压患者头晕头痛怎么办",
    "糖尿病不能吃什么",
    "咳嗽可能是什么病",
]


def ask(question: str) -> dict:
    body = json.dumps({"question": question}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8001/api/v1/ask",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    out: list[str] = []
    for q in QUESTIONS:
        r = ask(q)
        out.append(f"## {q}")
        out.append(f"- status: {r['status']}")
        out.append(f"- intents: {','.join(r['intents'])}")
        out.append(f"- citations: {len(r['citations'])}")
        out.append(f"- caveats: {r.get('caveats')}")
        out.append(f"- body:\n{r.get('body')}")
        out.append("")
    with open("logs/e2e_diff.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))


if __name__ == "__main__":
    main()

"""实测脚本：放宽依据校验后，回答状态分布（需服务已启动）。"""
from __future__ import annotations

import json
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010"
QUESTIONS = [
    "感冒有哪些症状",
    "糖尿病适合吃什么",
    "高血压需要做哪些检查",
    "颈椎病怎么按摩",
    "一氧化氮对心血管有什么作用",
    "量子纠缠对健康有什么影响",
]

with httpx.Client(timeout=120) as client:
    for q in QUESTIONS:
        r = client.post(f"{BASE}/api/v1/ask", json={"question": q})
        r.raise_for_status()
        d = r.json()
        para = (d["answer"].split("\n")[0] or "")[:60]
        print(f"Q: {q}")
        print(f"  status={d['status']:<12} degraded={d['degraded']} cached={d['cached']} elapsed={d['elapsed']:.2f}s")
        print(f"  caveats={json.dumps(d['caveats'], ensure_ascii=False)}")
        print(f"  head={para}")

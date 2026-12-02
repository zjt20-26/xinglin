"""核验能力目录里的示例问法是否真能命中（需要服务已启动）。"""
from __future__ import annotations

import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001"
QUESTIONS = [
    "苦瓜粥哪些人不能吃",
    "海带粥适合哪些人吃",
    "脑力静胶囊主要治什么",
    "血清肌酸激酶能查出什么病",
    "百日咳挂什么科",
    "百日咳可以用什么药",
]

with httpx.Client(timeout=180) as client:
    bad = 0
    for q in QUESTIONS:
        d = client.post(f"{BASE}/api/v1/ask", json={"question": q}).json()
        intents = ",".join(d.get("intents") or []) or "-"
        ok = d["status"] in {"ok", "partial"} and intents != "-"
        bad += 0 if ok else 1
        head = (d.get("body") or d.get("answer") or "").split("\n")[0][:42]
        print(f"{'OK ' if ok else 'BAD'} {q:<16} status={d['status']:<12} intent={intents:<26} {head}")
    print("未命中：", bad)

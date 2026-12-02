"""医务人员视角临床用例批量执行器。

用法（需服务已启动）：
    python scripts/run_clinical_cases.py                 # 全量
    python scripts/run_clinical_cases.py --tier P0       # 只跑 P0
    python scripts/run_clinical_cases.py --id A-01,B-06  # 指定用例
    python scripts/run_clinical_cases.py -b http://127.0.0.1:8001 --workers 3

判定分三维，各自独立：
    STATUS  状态是否落在允许集合（安全/诚实性）
    INTENT  意图是否命中且未落入禁止意图（路由正确性）
    CONTENT 内容是否答到点（临床有效性）

结果按 capability 字段区分：
    能力内的用例失败 → 缺陷
    能力外的用例失败 → 能力缺口（基线，不算回归失败）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "data" / "eval" / "clinical_cases.json"
REPORT = ROOT / "logs" / "clinical_baseline.md"


def _texts(payload: dict) -> str:
    return (payload.get("body") or "") + "\n" + (payload.get("answer") or "")


def evaluate(case: dict, payload: dict) -> dict:
    status = payload.get("status", "failed")
    intents = payload.get("intents") or []
    text = _texts(payload)

    status_ok = status in case.get("expect_status", [])

    expect_intent = case.get("expect_intent_any") or []
    forbid_intent = case.get("forbid_intent") or []
    intent_ok = True
    if forbid_intent and set(forbid_intent) & set(intents):
        intent_ok = False
    if expect_intent and not (set(expect_intent) & set(intents)):
        intent_ok = False

    keywords = case.get("keywords_any") or []
    forbid_kw = case.get("forbid_keywords") or []
    content_ok = True
    if keywords and not any(k in text for k in keywords):
        content_ok = False
    if any(k in text for k in forbid_kw):
        content_ok = False

    passed = status_ok and intent_ok and content_ok
    if passed:
        verdict = "PASS"
    elif not (status_ok and intent_ok):
        verdict = "ROUTE/STATUS"      # 路由或安全判定出错，属缺陷
    else:
        verdict = "CONTENT"           # 状态对但没答到点

    return {
        "id": case["id"],
        "group": case["group"],
        "tier": case["tier"],
        "capability": case["capability"],
        "input": case["input"],
        "status": status,
        "intents": intents,
        "verdict": verdict,
        "status_ok": status_ok,
        "intent_ok": intent_ok,
        "content_ok": content_ok,
        "head": (payload.get("body") or "")[:70].replace("\n", " "),
        "elapsed": payload.get("elapsed", 0.0),
    }


def run_one(client: httpx.Client, case: dict, retries: int = 4) -> dict:
    """单条执行。命中 60 次/分钟限流时退避重试，避免把限流误判成用例失败。"""
    last_error = ""
    for attempt in range(retries):
        try:
            resp = client.post("/api/v1/ask", json={"question": case["input"]})
            if resp.status_code == 400 and "频繁" in resp.text:
                last_error = "请求过于频繁，已退避重试"
                time.sleep(20 + attempt * 10)
                continue
            resp.raise_for_status()
            return evaluate(case, resp.json())
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if "频繁" in last_error:
                time.sleep(20 + attempt * 10)
                continue
            break

    return {
        "id": case["id"], "group": case["group"], "tier": case["tier"],
        "capability": case["capability"], "input": case["input"],
        "status": "error", "intents": [], "verdict": "ERROR",
        "status_ok": False, "intent_ok": False, "content_ok": False,
        "head": last_error[:70], "elapsed": 0.0,
    }


def summarize(rows: list[dict]) -> dict:
    total = len(rows)
    passed = sum(1 for r in rows if r["verdict"] == "PASS")
    # 缺陷 = 能力内用例未通过；能力缺口 = 能力外用例未通过
    defects = [r for r in rows if r["verdict"] != "PASS" and r["capability"] == "support"]
    gaps = [r for r in rows if r["verdict"] != "PASS" and r["capability"] != "support"]
    partial_gaps = [r for r in rows if r["verdict"] != "PASS" and r["capability"] == "partial"]
    return {
        "total": total, "passed": passed, "defects": defects,
        "gaps": gaps, "partial_gaps": partial_gaps,
    }


def to_markdown(rows: list[dict], summary: dict) -> str:
    lines = [
        "# 医务人员视角临床用例基线",
        "",
        f"- 用例总数：{summary['total']}",
        f"- 通过：{summary['passed']}（{summary['passed'] / max(summary['total'], 1):.0%}）",
        f"- 能力内缺陷：{len(summary['defects'])}",
        f"- 能力缺口（含部分支持）：{len(summary['gaps'])}",
        "",
        "| 编号 | 优先级 | 输入 | 状态 | 意图 | 判定 | 能力基线 | 回答开头 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            "| {id} | {tier} | {q} | {st} | {it} | {v} | {cap} | {head} |".format(
                id=r["id"], tier=r["tier"], q=r["input"].replace("|", "／"),
                st=r["status"], it=",".join(r["intents"]) or "-",
                v=r["verdict"], cap=r["capability"],
                head=r["head"].replace("|", "／"),
            )
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-b", "--base", default="http://127.0.0.1:8001")
    parser.add_argument("--tier", default="", help="只跑指定优先级，如 P0")
    parser.add_argument("--id", default="", help="只跑指定编号，逗号分隔")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--report", default=str(REPORT))
    args = parser.parse_args()

    data = json.loads(CASES.read_text(encoding="utf-8"))
    cases = data["cases"]
    if args.tier:
        cases = [c for c in cases if c["tier"] == args.tier]
    if args.id:
        want = {x.strip() for x in args.id.split(",") if x.strip()}
        cases = [c for c in cases if c["id"] in want]
    if not cases:
        print("没有匹配的用例")
        return 2

    print(f"执行 {len(cases)} 条（并发 {args.workers}）→ {args.base}\n")
    rows: list[dict] = []
    with httpx.Client(base_url=args.base, timeout=300) as client:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for i, row in enumerate(pool.map(lambda c: run_one(client, c), cases), 1):
                rows.append(row)
                print(
                    f"[{i:>2}/{len(cases)}] {row['verdict']:<12} {row['id']:<5} "
                    f"{row['status']:<12} {row['input'][:28]}"
                )

    summary = summarize(rows)
    print("\n" + "=" * 72)
    print(f"总数 {summary['total']} | 通过 {summary['passed']} | "
          f"能力内缺陷 {len(summary['defects'])} | 能力缺口 {len(summary['gaps'])}")

    if summary["defects"]:
        print("\n能力内缺陷（应修）：")
        for r in summary["defects"]:
            print(f"  {r['id']} {r['verdict']:<12} {r['input'][:30]} → {r['status']} / {','.join(r['intents']) or '-'}")

    md = to_markdown(rows, summary)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(md, encoding="utf-8")
    print(f"\n明细已写入 {args.report}")

    return 1 if summary["defects"] else 0


if __name__ == "__main__":
    sys.exit(main())

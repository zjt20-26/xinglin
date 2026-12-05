"""批量评估：逐题记录「问题｜召回来源｜模型回答」。

用法（服务需已启动）：
    python scripts/eval_qa_report.py                          # 默认跑 data/eval/eval_set.json
    python scripts/eval_qa_report.py --set data/eval/eval_set.json
    python scripts/eval_qa_report.py --group 症状群推理
    python scripts/eval_qa_report.py --limit 10 --workers 2

输出：
    logs/eval_report.md   三列表格（问题｜召回来源｜模型回答），便于直接阅读
    logs/eval_report.csv  UTF-8 BOM，Excel 双击可开，含状态/意图/耗时等辅助列

召回来源取自调试接口的 evidence 明细（图谱命中 + 文献片段及相似度），
不是回答末尾的引用标签，因此能看出「实际依据了什么」。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SET = ROOT / "data" / "eval" / "eval_set.json"


def _question(case: dict) -> str:
    return (case.get("question") or case.get("input") or "").strip()


def _sources(payload: dict) -> list[str]:
    """把 evidence 摘要渲染成人类可读的召回来源。"""
    meta = payload.get("meta") or {}
    ev = meta.get("evidence") or {}
    lines: list[str] = []

    subject = (ev.get("subject") or "").strip()
    if subject:
        lines.append(f"主体：{subject}")

    # 召回轨迹：按大类汇总（多查询同路不重复堆叠），失败单独标出
    recall = ev.get("recall") or {}
    lanes = recall.get("lanes") or []
    groups = recall.get("groups") or {}
    if lanes:
        parts = []
        for group, count in groups.items():
            sub = sorted(
                {
                    (lane.get("label") or "").replace(f"{group}·", "")
                    for lane in lanes
                    if (lane.get("route") or "").startswith("graph_" if group == "图谱" else "literature_")
                }
            )
            tag = f"({'+'.join(s for s in sub if s)})" if sub else ""
            parts.append(f"{group}{tag} {count}")
        failed = {
            (lane.get("label") or "").replace("文献·", "").replace("图谱·", "")
            for lane in recall.get("failed") or []
        }
        if failed:
            parts.append("失败：" + "、".join(sorted(failed)))
        lines.append("检索路径：" + (" · ".join(parts) or "未命中"))
    elif ev:
        lines.append("检索路径：（未记录，旧数据）")

    graph = ev.get("graph") or []
    if graph:
        grouped: dict[str, list[str]] = {}
        for item in graph:
            label = item.get("relation_label") or item.get("type") or "关联"
            grouped.setdefault(label, []).append(item.get("name", ""))
        for label, names in grouped.items():
            lines.append(f"图谱·{label}（{len(names)}）：{'、'.join(n for n in names if n)}")

    for key, value in (ev.get("properties") or {}).items():
        text = str(value).replace("\n", " ")
        lines.append(f"图谱·属性 {key}：{text[:100]}")

    for i, chunk in enumerate(ev.get("literature") or [], start=1):
        title = chunk.get("title", "")
        page = chunk.get("page", 0)
        score = float(chunk.get("score") or 0.0)
        lines.append(f"文献{i}《{title}》第{page}页（相似度 {score:.3f}）")

    if not lines:
        cites = payload.get("citations") or []
        lines = [f"{c.get('kind', '')}：{c.get('label', '')}" for c in cites if c.get("label")]
    return lines or ["（无召回）"]


def _render_answer(payload: dict) -> str:
    text = (payload.get("body") or payload.get("answer") or "").strip()
    return text or "（无回答）"


def run_one(client: httpx.Client, case: dict, retries: int = 4) -> dict:
    question = _question(case)
    last_error = ""
    for attempt in range(retries):
        try:
            resp = client.post("/api/v1/ask/debug", json={"question": question})
            if resp.status_code == 400 and "频繁" in resp.text:
                last_error = "请求过于频繁，已退避重试"
                time.sleep(20 + attempt * 10)
                continue
            resp.raise_for_status()
            payload = resp.json()
            return {
                "id": case.get("id", ""),
                "group": case.get("group", ""),
                "expect_intent": case.get("intent", ""),
                "question": question,
                "status": payload.get("status", ""),
                "intents": payload.get("intents") or [],
                "cached": bool(payload.get("cached")),
                "elapsed": float(payload.get("elapsed") or 0.0),
                "sources": _sources(payload),
                "answer": _render_answer(payload),
                "caveats": payload.get("caveats") or [],
                "steps": payload.get("steps") or [],
                "error": "",
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            # 限流有两种表现：接口自定义的 400「频繁」提示、以及标准 429；
            # 两者都应退避重试，否则批量跑会被自己的并发打到限流上（60 次/分）。
            if "频繁" in last_error or "429" in last_error:
                time.sleep(20 + attempt * 10)
                continue
            break

    return {
        "id": case.get("id", ""),
        "group": case.get("group", ""),
        "expect_intent": case.get("intent", ""),
        "question": question,
        "status": "ERROR",
        "intents": [],
        "cached": False,
        "elapsed": 0.0,
        "sources": [last_error[:120]],
        "answer": "（执行失败）",
        "caveats": [],
        "steps": [],
        "error": last_error[:200],
    }


def _cell(text: str, sep: str) -> str:
    return (text or "").replace("\r", "").replace("\n", sep).replace("|", "\\|")


def write_markdown(rows: list[dict], path: Path) -> None:
    lines = [
        "# 问答评估报告：问题｜召回来源｜模型回答",
        "",
        f"- 题目数：{len(rows)}",
        f"- 状态分布：{_status_summary(rows)}",
        f"- 平均耗时：{sum(r['elapsed'] for r in rows) / max(len(rows), 1):.2f}s",
        "",
        "| 编号 | 问题 | 召回来源 | 模型回答 |",
        "| --- | --- | --- | --- |",
    ]
    for r in rows:
        sources = "<br>".join(_cell(s, " ") for s in r["sources"])
        answer = _cell(r["answer"], "<br>")
        lines.append(
            f"| {r['id']} | {_cell(r['question'], ' ')} | {sources} | {answer} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(rows: list[dict], path: Path) -> None:
    fields = ["编号", "分组", "期望意图", "问题", "状态", "实际意图", "耗时s", "命中缓存", "召回来源", "模型回答", "提示", "流程步骤"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for r in rows:
            writer.writerow([
                r["id"], r["group"], r["expect_intent"], r["question"], r["status"],
                ",".join(r["intents"]), f"{r['elapsed']:.2f}", "是" if r["cached"] else "否",
                " ｜ ".join(s.replace("\n", " ") for s in r["sources"]),
                r["answer"].replace("\r", ""),
                " ｜ ".join(r["caveats"]),
                " → ".join(str(s) for s in r["steps"]),
            ])


def _status_summary(rows: list[dict]) -> str:
    counter: dict[str, int] = {}
    for r in rows:
        counter[r["status"]] = counter.get(r["status"], 0) + 1
    return "，".join(f"{k} {v}" for k, v in sorted(counter.items(), key=lambda x: -x[1]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default=str(DEFAULT_SET), help="测试集 json 路径")
    parser.add_argument("-b", "--base", default="http://127.0.0.1:8001")
    parser.add_argument("--group", default="", help="只跑某组")
    parser.add_argument("--id", default="", help="只跑指定编号，逗号分隔")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--token",
        default=os.environ.get("API_ACCESS_TOKEN", ""),
        help="服务访问令牌；默认读环境变量 API_ACCESS_TOKEN（.env 里同名项）",
    )
    parser.add_argument(
        "--session",
        default=os.environ.get("XL_SESSION_TOKEN", ""),
        help="会话 Cookie 值（服务用账号登录鉴权时使用，可用 scripts/mint_session.py 生成）",
    )
    parser.add_argument("--out", default="logs/eval_report", help="输出前缀（不含扩展名）")
    args = parser.parse_args()

    set_path = Path(args.set)
    if not set_path.is_absolute():
        set_path = ROOT / set_path
    data = json.loads(set_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    if args.group:
        cases = [c for c in cases if args.group in c.get("group", "")]
    if args.id:
        want = {x.strip() for x in args.id.split(",") if x.strip()}
        cases = [c for c in cases if c.get("id") in want]
    if args.limit > 0:
        cases = cases[: args.limit]
    if not cases:
        print("没有匹配的题目")
        return 2

    print(f"测试集：{set_path.name} ｜ 题目：{len(cases)} ｜ 并发：{args.workers} ｜ 目标：{args.base}\n")
    rows: list[dict] = []
    # 服务默认要求鉴权，两种通行方式：
    #   1) 服务端配了 API_ACCESS_TOKEN 时，带 X-API-Token 头；
    #   2) 走账号登录体系时，直接用会话 Cookie（--session / XL_SESSION_TOKEN）。
    headers = {"X-API-Token": args.token} if args.token else None
    cookies = {os.environ.get("SESSION_COOKIE", "xl_session"): args.session} if args.session else None
    with httpx.Client(base_url=args.base, timeout=300, headers=headers, cookies=cookies) as client:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for i, row in enumerate(pool.map(lambda c: run_one(client, c), cases), 1):
                rows.append(row)
                head = row["answer"][:34].replace("\n", " ")
                print(f"[{i:>2}/{len(cases)}] {row['status']:<12} {row['id']:<4} "
                      f"源{len(row['sources'])}条 {row['elapsed']:>5.1f}s  {head}")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    md_path = out.with_suffix(".md")
    csv_path = out.with_suffix(".csv")
    write_markdown(rows, md_path)
    write_csv(rows, csv_path)

    errors = [r for r in rows if r["status"] == "ERROR"]
    print("\n" + "=" * 72)
    print(f"完成 {len(rows)} 条 ｜ {_status_summary(rows)}")
    print(f"平均耗时 {sum(r['elapsed'] for r in rows) / max(len(rows), 1):.2f}s ｜ 命中缓存 {sum(1 for r in rows if r['cached'])} 条")
    print(f"表格：{md_path}")
    print(f"明细：{csv_path}")
    if errors:
        print(f"\n失败 {len(errors)} 条：")
        for r in errors:
            print(f"  {r['id']} {r['question'][:30]} → {r['error']}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

"""文献检索质量离线评测。

用途：换向量模型 / 调阈值 / 切检索策略前后，用同一套问题跑一遍，用数字对比而非凭感觉。

指标：
- hit@1 / hit@3 / hit@5：期望标题关键词是否出现在前 k 条结果里
- MRR@5：首个正确结果的倒数排名均值
- OOC 最高分：语料外问题（本不该有答案）拿到的最高相似度，用来标定拒答阈值

注意：本脚本评测的是**纯向量索引**，用于横向比较向量模型；线上实际是
「向量 + BM25 关键词」混合检索（见 `application/services/evidence_builder.py`），
因此本脚本的 hit@k 是保守下限（实测混合后 hit@3 由 90.9% 升到 95.5%）。

用法：
    python scripts/eval_retrieval.py                          # 用当前配置的库与模型
    python scripts/eval_retrieval.py --db D:/milvus_lite/bge_m3.db --collection medical_literature_bge --model models/bge-m3
    python scripts/eval_retrieval.py --json-out logs/eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contexts.medical_qa.infrastructure.embeddings import LocalEmbeddings  # noqa: E402
from contexts.shared.config import PROJECT_ROOT, get_settings  # noqa: E402


def load_evalset(path: Path) -> tuple[list[dict], list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("in_corpus", []), data.get("out_of_corpus", [])


def first_hit_rank(titles: list[str], expects: list[str], top_k: int) -> int:
    """返回首个命中 rank（1 起），未命中返回 0。"""
    for rank, title in enumerate(titles[:top_k], start=1):
        if any(e in title for e in expects):
            return rank
    return 0


def main() -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=settings.milvus_uri, help="milvus-lite 数据库路径")
    parser.add_argument("--collection", default=settings.milvus_collection)
    parser.add_argument("--model", default=str(settings.embedding_model_dir), help="向量模型目录")
    parser.add_argument("--evalset", default=str(PROJECT_ROOT / "data/eval/retrieval_queries.json"))
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    print("=" * 78)
    print("文献检索评测")
    print(f"  数据库   : {args.db}")
    print(f"  集合     : {args.collection}")
    print(f"  模型     : {args.model}")
    print("=" * 78)

    emb = LocalEmbeddings(Path(args.model))
    print(f"模型维度 : {emb.dimension}")

    from pymilvus import MilvusClient

    client = MilvusClient(uri=args.db)
    if args.collection not in set(client.list_collections()):
        print(f"[FAIL] 集合不存在: {args.collection}")
        return 2
    # 新建客户端打开已有库时集合处于 released 状态，必须先 load 才能 search
    try:
        client.load_collection(args.collection)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] load_collection 失败（继续尝试检索）: {exc}")
    total = int(client.get_collection_stats(args.collection).get("row_count", 0))
    print(f"切片总数 : {total}\n")

    in_corpus, ooc = load_evalset(Path(args.evalset))

    hit_ks = [1, 3, 5, 10, 20, 50]
    hits = {k: 0 for k in hit_ks}
    mrr = 0.0
    rows: list[dict] = []
    for item in in_corpus:
        vec = emb.embed_query(item["q"])
        res = client.search(
            collection_name=args.collection,
            data=[vec],
            limit=max(args.topk, 50),  # 多取一些，看正确文档的真实排名（决定是“重排能救”还是“向量不行”）
            output_fields=["title"],
            search_params={"metric_type": "COSINE"},
        )
        hits_list = res[0] if res else []
        titles = [str(h.get("entity", {}).get("title", "")) for h in hits_list]
        scores = [float(h.get("distance", 0.0)) for h in hits_list]
        rank = first_hit_rank(titles, item["expect"], max(args.topk, 50))
        for k in hit_ks:
            if rank and rank <= k:
                hits[k] += 1
        if rank:
            mrr += 1.0 / rank
        rows.append(
            {
                "q": item["q"],
                "expect": item["expect"],
                "rank": rank,
                "top1_title": titles[0] if titles else "",
                "top1_score": round(scores[0], 4) if scores else 0.0,
            }
        )

    n = max(1, len(in_corpus))
    print(f"{'#':<3}{'rank':<6}{'score':<8}query")
    print("-" * 78)
    for i, r in enumerate(rows, start=1):
        flag = "OK " if r["rank"] else "MISS"
        print(f"{i:<3}{flag:<6}{r['top1_score']:<8}{r['q'][:44]}")
        if not r["rank"]:
            print(f"     期望含 {r['expect']} | 实际首条: {r['top1_title'][:46]}")

    print("-" * 78)
    print("语料内问题：")
    for k in hit_ks:
        print(f"  hit@{k:<2} = {hits[k]}/{len(in_corpus)} = {hits[k] / n:.1%}")
    print(f"  MRR@5  = {mrr / n:.3f}")
    deep = [r for r in rows if r["rank"] > 1]
    if deep:
        print("\n  非首位命中的真实排名（1<x<=5 重排可救，>5 需更强向量或混合检索）：")
        for r in deep:
            print(f"    rank={r['rank']:<3} {r['q'][:40]}")

    ooc_scores: list[float] = []
    print("\n语料外问题（应当召回失败，分数越低越好）：")
    for item in ooc:
        vec = emb.embed_query(item["q"])
        res = client.search(
            collection_name=args.collection,
            data=[vec],
            limit=1,
            output_fields=["title"],
            search_params={"metric_type": "COSINE"},
        )
        h = res[0][0] if res and res[0] else None
        s = float(h.get("distance", 0.0)) if h else 0.0
        ooc_scores.append(s)
        title = str(h.get("entity", {}).get("title", "")) if h else ""
        print(f"  {s:.4f}  {item['q'][:30]:<32}-> {title[:30]}")

    in_scores = [r["top1_score"] for r in rows if r["rank"]]
    summary = {
        "db": args.db,
        "collection": args.collection,
        "model": args.model,
        "dim": emb.dimension,
        "chunks": total,
        "hit@1": hits[1] / n,
        "hit@3": hits[3] / n,
        "hit@5": hits[5] / n,
        "hit@10": hits[10] / n,
        "hit@20": hits[20] / n,
        "hit@50": hits[50] / n,
        "mrr@5": mrr / n,
        "ooc_max": max(ooc_scores) if ooc_scores else 0.0,
        "ooc_mean": sum(ooc_scores) / len(ooc_scores) if ooc_scores else 0.0,
        "in_top1_min": min(in_scores) if in_scores else 0.0,
        "in_top1_mean": sum(in_scores) / len(in_scores) if in_scores else 0.0,
        "rows": rows,
    }
    print("-" * 78)
    print(f"相关题 top1 分数：min={summary['in_top1_min']:.3f} mean={summary['in_top1_mean']:.3f}")
    print(f"无关题 top1 分数：max={summary['ooc_max']:.3f} mean={summary['ooc_mean']:.3f}")
    gap = summary["in_top1_min"] - summary["ooc_max"]
    print(f"可分离间隙（相关最低 - 无关最高）= {gap:+.3f}" + ("  <- 阈值可落在两者之间" if gap > 0 else "  <- 重叠，无法用单一阈值干净切分"))
    print("=" * 78)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

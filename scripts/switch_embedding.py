"""一键切换向量模型档位。

两个档位的实测差异（同一套 22 题评测集，见 scripts/eval_retrieval.py）：

    MiniLM 384d : hit@1=90.9%  MRR=0.913  相关最低 0.688 / 无关最高 0.610（间隙 0.078）
    BGE-M3 1024d: hit@1=95.5%  MRR=0.955  相关最低 0.781 / 无关最高 0.576（间隙 0.206）

代价：BGE-M3 的全量入库 24.4 分钟，MiniLM 只要 80 秒（约 18 倍）；单查询编码 0.30s vs 0.02s。

用法：
    python scripts/switch_embedding.py --list
    python scripts/switch_embedding.py bge        # 切到 BGE-M3（需已有它建好的库）
    python scripts/switch_embedding.py minilm     # 切回 MiniLM
    python scripts/switch_embedding.py bge --ingest   # 切完并重建向量库（约 25 分钟）
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"

PROFILES = {
    "minilm": {
        "label": "MiniLM 384 维（默认，快）",
        "EMBEDDING_MODEL_PATH": "models/paraphrase-multilingual-MiniLM-L12-v2",
        "EMBEDDING_DIM": "384",
        "MILVUS_DB_PATH": "D:/milvus_lite/medical.db",
        "MILVUS_COLLECTION": "medical_literature",
        "RETRIEVAL_MIN_SCORE": "0.65",
        "ingest_minutes": 1.5,
    },
    "bge": {
        "label": "BGE-M3 1024 维（准，慢 18 倍）",
        "EMBEDDING_MODEL_PATH": "models/bge-m3",
        "EMBEDDING_DIM": "1024",
        "MILVUS_DB_PATH": "D:/milvus_lite/bge_m3.db",
        "MILVUS_COLLECTION": "medical_literature_bge",
        "RETRIEVAL_MIN_SCORE": "0.68",
        "ingest_minutes": 25,
    },
}


def apply_profile(name: str) -> None:
    profile = PROFILES[name]
    if not ENV_FILE.exists():
        raise SystemExit(f"找不到 {ENV_FILE}，请先复制 .env.example")
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    keys = [k for k in profile if k not in ("label", "ingest_minutes")]
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        stripped = line.split("#", 1)[0].strip()
        key = stripped.split("=", 1)[0].strip() if "=" in stripped else ""
        if key in keys:
            out.append(f"{key}={profile[key]}")
            seen.add(key)
        else:
            out.append(line)
    missing = [k for k in keys if k not in seen]
    if missing:
        out.append("")
        out.extend(f"{k}={profile[k]}" for k in missing)
    ENV_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"已切换为 {profile['label']}")
    for k in keys:
        print(f"  {k}={profile[k]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", nargs="?", choices=sorted(PROFILES), help="目标档位")
    parser.add_argument("--list", action="store_true", help="列出所有档位")
    parser.add_argument("--ingest", action="store_true", help="切换后重建向量库")
    args = parser.parse_args()

    if args.list or not args.profile:
        print("可用档位：")
        for name, p in PROFILES.items():
            print(f"  {name:<8}{p['label']}  入库约 {p['ingest_minutes']} 分钟")
            print(f"          库: {p['MILVUS_DB_PATH']} / 阈值 {p['RETRIEVAL_MIN_SCORE']}")
        return 0

    apply_profile(args.profile)

    if args.ingest:
        p = PROFILES[args.profile]
        print(f"\n开始重建向量库（预计约 {p['ingest_minutes']} 分钟）...")
        rc = subprocess.call([sys.executable, str(ROOT / "scripts/ingest_literature.py"), "--reset"], cwd=str(ROOT))
        if rc != 0:
            print("入库失败")
            return rc
        print("入库完成")
    else:
        print("\n提示：若该档位的向量库还没建过，请先执行")
        print(f"  python scripts/ingest_literature.py --reset")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

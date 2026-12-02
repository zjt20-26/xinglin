"""文献入库 CLI。

用法：
    python scripts/ingest_literature.py                 # 增量写入 data/pdfs
    python scripts/ingest_literature.py --reset         # 重建集合并全量写入
    python scripts/ingest_literature.py --limit 2       # 只处理前 2 个 PDF（调试）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contexts.medical_qa.application.use_cases.ingest_literature import IngestLiteratureUseCase
from contexts.medical_qa.infrastructure.milvus_literature_repository import (
    get_literature_repository,
)
from contexts.shared.config import get_settings
from contexts.shared.logging import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="医学文献向量化入库")
    parser.add_argument("--reset", action="store_true", help="重建集合（清空旧数据）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个 PDF")
    parser.add_argument("--pdf-dir", type=str, default=None)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)

    repo = get_literature_repository()
    use_case = IngestLiteratureUseCase(repo, pdf_dir=Path(args.pdf_dir) if args.pdf_dir else None)

    print(f"文献目录: {use_case._pdf_dir}")  # noqa: SLF001
    print(f"向量库  : {settings.milvus_uri} / {settings.milvus_collection}")
    report = use_case.execute(reset=args.reset, limit_files=args.limit)
    print("入库结果:", report.as_dict())
    print("当前集合条数:", repo.count())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

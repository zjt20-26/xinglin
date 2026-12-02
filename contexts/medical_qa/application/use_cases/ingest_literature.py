"""用例：医学文献入库（管理端能力，不对普通用户开放）。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from contexts.medical_qa.domain.repositories import LiteratureIndexer
from contexts.medical_qa.infrastructure.pdf_loader import iter_pdf_chunks
from contexts.shared.config import PROJECT_ROOT
from contexts.shared.errors import IngestError
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

DEFAULT_PDF_DIR = PROJECT_ROOT / "data" / "pdfs"


@dataclass
class IngestReport:
    pdf_dir: str
    files: int = 0
    chunks: int = 0
    written: int = 0
    elapsed_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "pdf_dir": self.pdf_dir,
            "files": self.files,
            "chunks": self.chunks,
            "written": self.written,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "errors": self.errors,
        }


class IngestLiteratureUseCase:
    """把 data/pdfs 下的文献解析、切片、向量化并写入 Milvus。"""

    def __init__(
        self,
        indexer: LiteratureIndexer,
        pdf_dir: Optional[Path] = None,
        chunk_size: int = 400,
        overlap: int = 80,
    ) -> None:
        self._indexer = indexer
        self._pdf_dir = Path(pdf_dir) if pdf_dir else DEFAULT_PDF_DIR
        self._chunk_size = chunk_size
        self._overlap = overlap

    def execute(self, reset: bool = False, limit_files: Optional[int] = None) -> IngestReport:
        if not self._pdf_dir.exists():
            raise IngestError(f"文献目录不存在: {self._pdf_dir}")

        started = time.time()
        report = IngestReport(pdf_dir=str(self._pdf_dir))
        report.files = len(list(self._pdf_dir.glob("*.pdf"))[: limit_files or 10**9])

        chunks = list(
            iter_pdf_chunks(
                self._pdf_dir,
                chunk_size=self._chunk_size,
                overlap=self._overlap,
                limit_files=limit_files,
            )
        )
        report.chunks = len(chunks)
        if not chunks:
            report.errors.append("未解析到任何文本片段")
            report.elapsed_seconds = time.time() - started
            return report

        report.written = self._indexer.index_chunks(chunks, reset=reset)
        report.elapsed_seconds = time.time() - started
        logger.info(
            "文献入库完成：%d 文件 / %d 片段 / 写入 %d 条，耗时 %.1fs",
            report.files, report.chunks, report.written, report.elapsed_seconds,
        )
        return report

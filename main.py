"""服务启动入口。

开发：python main.py（改代码后重启；需要热重载设 API_RELOAD=1）
生产：uvicorn contexts.medical_qa.interfaces.api.app:app --host 0.0.0.0 --port 8000 --workers 1

注意：milvus-lite 为进程内单文件库，多 worker 会争抢同一 db 文件，
生产部署建议 workers=1，或改用独立 Milvus Server。
"""
from __future__ import annotations

import uvicorn

from contexts.shared.config import get_settings
from contexts.shared.logging import configure_logging


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    uvicorn.run(
        "contexts.medical_qa.interfaces.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.api_reload,
        workers=1,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()

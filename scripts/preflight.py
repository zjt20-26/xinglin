"""启动前自检（幂等，可反复执行）。

做的事：
1. 校验配置能正确加载（.env 是否存在、路径是否合法）；
2. 校验/补齐向量模型：models/ 里没有就从 HF 缓存复制，缓存也没有就从镜像下载；
3. 探测 Neo4j 是否可连；
4. 统计 Milvus 里的切片条数。

退出码（供 run.ps1 判断）：
    0  全部就绪
    10 配置错误
    11 LLM_API_KEY 未配置
    20 向量模型缺失且无法自动补齐
    30 Neo4j 不可用
    40 向量库为空（需要入库）

用法：
    python scripts/preflight.py                 # 只检查
    python scripts/preflight.py --fix-model     # 缺模型时自动复制/下载
    python scripts/preflight.py --json          # 机器可读输出（供脚本解析）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

#: 模型仓库 id（缺模型时按此下载）
DEFAULT_REPO_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
#: 国内可用的 HF 镜像（官方站通常不可直连）
HF_MIRRORS = ("https://hf-mirror.com", "https://huggingface.co")

EXIT_OK = 0
EXIT_CONFIG = 10
EXIT_NO_LLM = 11
EXIT_NO_MODEL = 20
EXIT_NO_NEO4J = 30
EXIT_EMPTY_INDEX = 40


def _say(msg: str) -> None:
    print(msg, flush=True)


def _quiet() -> None:
    """关掉第三方库的进度条/冗余警告，让控制台输出干净。"""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:  # transformers 的进度条开关（版本差异，失败不care）
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()
    except Exception:  # noqa: BLE001
        pass


def _model_ready(model_dir: Path) -> bool:
    """模型目录至少要有 config.json 和一份权重，才算可用。"""
    if not model_dir.is_dir():
        return False
    if not (model_dir / "config.json").exists():
        return False
    weights = list(model_dir.glob("*.safetensors")) + list(model_dir.glob("*.bin"))
    return bool(weights)


def _cache_candidates(repo_id: str) -> list[Path]:
    """在 HF 本地缓存中找同名模型的 snapshot 目录（含完整权重的）。"""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    key = "models--" + repo_id.replace("/", "--")
    root = hub / key / "snapshots"
    if not root.is_dir():
        return []
    found = [p for p in sorted(root.iterdir()) if _model_ready(p)]
    return found


def _copy_model(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    # snapshot 里是软链接，必须解引用复制实体文件（Windows 无符号链接权限时尤其重要）
    shutil.copytree(src, dst, symlinks=False)


def _download_model(repo_id: str, dst: Path) -> Path:
    """从镜像下载模型到目标目录，返回实际目录。"""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - 依赖缺失属于环境问题
        raise RuntimeError("缺少 huggingface_hub，无法自动下载模型") from exc

    last_err: Exception | None = None
    for endpoint in HF_MIRRORS:
        try:
            _say(f"  尝试下载源: {endpoint}")
            os.environ["HF_ENDPOINT"] = endpoint
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            path = snapshot_download(
                repo_id=repo_id,
                local_dir=str(dst),
                ignore_patterns=["*.onnx", "*.msgpack", "*.h5", "openvino/*", "onnx/*"],
                max_workers=4,
            )
            return Path(path)
        except Exception as exc:  # noqa: BLE001 - 需要逐个源尝试
            last_err = exc
            _say(f"  该源失败: {type(exc).__name__}: {str(exc)[:120]}")
    raise RuntimeError(f"所有下载源均失败: {last_err}")


def ensure_model(model_dir: Path, repo_id: str, fix: bool) -> tuple[bool, str]:
    """返回 (是否就绪, 说明)。"""
    if _model_ready(model_dir):
        return True, "模型已存在"
    if not fix:
        return False, "模型目录缺失或不完整"

    _say("  模型缺失，开始自动补齐...")
    candidates = _cache_candidates(repo_id)
    if candidates:
        _say(f"  命中本地缓存: {candidates[0]}")
        try:
            _copy_model(candidates[0], model_dir)
            if _model_ready(model_dir):
                return True, "已从本地缓存复制"
        except Exception as exc:  # noqa: BLE001
            _say(f"  复制失败（转下载）: {exc}")

    try:
        _download_model(repo_id, model_dir)
        if _model_ready(model_dir):
            return True, "已从镜像下载"
        return False, "下载完成但目录不完整"
    except Exception as exc:  # noqa: BLE001
        return False, f"自动补齐失败: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="启动前自检")
    parser.add_argument("--fix-model", action="store_true", help="模型缺失时自动复制/下载")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    parser.add_argument(
        "--skip-neo4j", action="store_true", help="跳过 Neo4j 探测（仅做静态检查）"
    )
    parser.add_argument(
        "--skip-index", action="store_true", help="跳过 Milvus 统计（避免与运行中的服务争用文件）"
    )
    args = parser.parse_args()

    _quiet()
    result: dict = {"ok": False, "checks": {}, "exit_code": EXIT_OK}

    # ---------- 1. 配置 ----------
    try:
        from contexts.shared.config import get_settings

        settings = get_settings()
        result["checks"]["config"] = {"ok": True, "summary": settings.safe_summary()}
        if not args.json:
            _say(f"  · 配置 OK：env={settings.env}, 模型={settings.llm_model}")
    except Exception as exc:  # noqa: BLE001
        result["checks"]["config"] = {"ok": False, "error": str(exc)}
        result["exit_code"] = EXIT_CONFIG
        print(json.dumps(result, ensure_ascii=False) if args.json else f"  · 配置错误: {exc}")
        return EXIT_CONFIG

    # ---------- 2. LLM Key ----------
    has_key = bool(settings.llm_api_key)
    result["checks"]["llm"] = {"ok": has_key}
    if not args.json:
        _say(f"  · 大模型 Key：{'已配置' if has_key else '未配置（问答将降级为纯检索）'}")

    # ---------- 3. 向量模型 ----------
    model_dir = settings.embedding_model_dir
    ok, note = ensure_model(model_dir, DEFAULT_REPO_ID, args.fix_model)
    result["checks"]["embedding_model"] = {"ok": ok, "path": str(model_dir), "note": note}
    if not args.json:
        _say(f"  · 向量模型：{note} -> {model_dir}")
    if not ok:
        result["exit_code"] = EXIT_NO_MODEL

    # ---------- 4. Neo4j ----------
    neo4j_ok = None
    if not args.skip_neo4j:
        try:
            from contexts.medical_qa.infrastructure.neo4j_graph_repository import (
                Neo4jGraphRepository,
            )

            repo = Neo4jGraphRepository()
            try:
                neo4j_ok = bool(repo.health())
            finally:
                repo.close()
        except Exception as exc:  # noqa: BLE001
            neo4j_ok = False
            result["checks"].setdefault("neo4j", {})["error"] = str(exc)
        result["checks"]["neo4j"] = {"ok": bool(neo4j_ok)}
        if not args.json:
            _say(f"  · Neo4j：{'可连接' if neo4j_ok else '不可连接'} ({settings.neo4j_uri})")

    # ---------- 5. Milvus 条数 ----------
    count = None
    if not args.skip_index:
        try:
            from contexts.medical_qa.infrastructure.milvus_literature_repository import (
                get_literature_repository,
            )

            repo_lit = get_literature_repository()
            count = int(repo_lit.count())
        except Exception as exc:  # noqa: BLE001
            count = -1
            result["checks"]["milvus"] = {"ok": False, "error": str(exc)}
        else:
            result["checks"]["milvus"] = {"ok": count > 0, "count": count}
        if not args.json:
            _say(f"  · 向量库：{count} 条切片 ({settings.milvus_uri})")

    # ---------- 汇总 ----------
    if count == 0 and result["exit_code"] == EXIT_OK:
        result["exit_code"] = EXIT_EMPTY_INDEX
    if neo4j_ok is False and result["exit_code"] == EXIT_OK:
        result["exit_code"] = EXIT_NO_NEO4J

    result["ok"] = result["exit_code"] == EXIT_OK
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        _say(f"自检结论：{'通过' if result['ok'] else '存在问题（退出码 %d）' % result['exit_code']}")
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())

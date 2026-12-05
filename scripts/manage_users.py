"""账号管理命令行（不依赖 Web 服务）。

用法：
    python scripts/manage_users.py list
    python scripts/manage_users.py reset admin            # 交互输入新密码
    python scripts/manage_users.py create zhang3 张三 consultant
    python scripts/manage_users.py disable zhang3
    python scripts/manage_users.py enable zhang3

密码不落命令行历史：reset 走 getpass 交互输入。
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contexts.medical_qa.domain.identity import ROLE_LABELS, Role  # noqa: E402
from contexts.medical_qa.infrastructure.user_store import get_user_store  # noqa: E402


def _read_password() -> str:
    password = getpass.getpass("新密码（至少 8 位）：")
    if len(password) < 8:
        raise SystemExit("密码至少 8 位")
    if password != getpass.getpass("再输入一次："):
        raise SystemExit("两次输入不一致")
    return password


def main() -> int:
    parser = argparse.ArgumentParser(description="杏林问答账号管理")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="列出账号")
    reset = sub.add_parser("reset", help="重置密码")
    reset.add_argument("username")
    create = sub.add_parser("create", help="新建账号")
    create.add_argument("username")
    create.add_argument("display_name")
    create.add_argument("role", choices=[r.value for r in Role])
    for name in ("disable", "enable"):
        p = sub.add_parser(name, help="停用/启用账号")
        p.add_argument("username")

    args = parser.parse_args()
    store = get_user_store()

    if args.command == "list":
        for user in store.list_users():
            state = "停用" if user.disabled else "启用"
            print(
                f"{user.username:<16}{user.display_name:<10}"
                f"{ROLE_LABELS.get(user.role.value, user.role.value):<8}{state:<4}{user.last_login_at or '-'}"
            )
        return 0

    if args.command == "reset":
        store.update(args.username, password=_read_password())
        print(f"已重置 {args.username} 的密码（其已登录会话将失效）")
        return 0

    if args.command == "create":
        user = store.create(args.username, args.display_name, args.role, _read_password())
        print(f"已创建 {user.username}（{user.role_label}）")
        return 0

    if args.command in {"disable", "enable"}:
        store.update(args.username, disabled=args.command == "disable")
        print(f"已{'停用' if args.command == 'disable' else '启用'} {args.username}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

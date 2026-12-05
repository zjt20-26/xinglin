"""为本地评估生成一个只读会话 Cookie（不需要账号密码，也不需要重启服务）。

原理：会话是 HMAC 签名的无状态 Cookie（见 interfaces/api/security.issue_session），
密钥在 data/security/secret.key，服务进程和本脚本读的是同一份，所以签出来的
Cookie 服务端可直接验签通过。仅用于本地回归/评估，不要在生产环境外传。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contexts.medical_qa.infrastructure.user_store import get_user_store
from contexts.medical_qa.interfaces.api.security import issue_session

username = sys.argv[1] if len(sys.argv) > 1 else "consult"
user = get_user_store().get(username)
if user is None:
    raise SystemExit(f"账号不存在: {username}")
print(issue_session(user))

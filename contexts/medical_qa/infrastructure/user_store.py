"""账号库（JSON 文件 + PBKDF2 密码哈希）。

为什么不用第三方认证框架：
- 本系统是内网单实例工具，账号量在几十个量级，一个 JSON 文件足够；
- 不引入 JWT/数据库依赖，部署只需一个目录可写。

安全约定：
- 只存盐 + PBKDF2-SHA256 摘要，永不保存明文密码；
- 文件权限出错不影响功能，但建议限制为运维账号可读（`data/security/`）；
- 修改密码会使已签发的会话立即失效（会话里带密码版本）。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

from contexts.medical_qa.domain.identity import ROLE_LABELS, Role, User
from contexts.shared.config import Settings, get_settings
from contexts.shared.logging import get_logger

logger = get_logger(__name__)

PBKDF2_ITERATIONS = 240_000
_SALT_BYTES = 16
_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")
_PHONE_RE = re.compile(r"^[0-9+\-() ]{6,20}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")
_AVATAR_RE = re.compile(r"^data:image/(png|jpe?g|webp);base64,[A-Za-z0-9+/=]+$")
MIN_PASSWORD_LEN = 8
#: 头像 data URL 上限（约 300KB，解码后 ~220KB；避免账号文件被图片撑爆）
MAX_AVATAR_CHARS = 300_000


# ---------------- 密码哈希 ----------------
def hash_password(password: str, *, iterations: int = PBKDF2_ITERATIONS) -> str:
    if not password:
        raise ValueError("密码不能为空")
    salt = os.urandom(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"), salt, int(iterations))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def password_version(encoded: str) -> str:
    """密码版本：改密后与会话里的版本不一致，旧会话自动失效。"""
    return hashlib.sha256((encoded or "").encode("utf-8")).hexdigest()[:16]


# ---------------- 账号库 ----------------
class UserStore:
    """账号库（进程内单实例；文件变更按 mtime 自动重载）。"""

    def __init__(self, settings: Optional[Settings] = None, path: Optional[Path] = None) -> None:
        self._settings = settings or get_settings()
        self._path = Path(path) if path else self._settings.users_file
        self._lock = threading.RLock()
        self._mtime: float = -1.0
        self._records: dict[str, dict] = {}

    # ---------------- 读写 ----------------
    @property
    def path(self) -> Path:
        return self._path

    def _load_locked(self) -> dict[str, dict]:
        try:
            mtime = self._path.stat().st_mtime
        except FileNotFoundError:
            self._bootstrap_locked()
            mtime = self._path.stat().st_mtime

        if mtime != self._mtime:
            try:
                payload = json.loads(self._path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.error("账号库读取失败，沿用内存副本: %s", exc)
                return self._records
            users = payload.get("users", []) if isinstance(payload, dict) else []
            self._records = {
                str(u["username"]): u for u in users if isinstance(u, dict) and u.get("username")
            }
            self._mtime = mtime
        return self._records

    def _save_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "users": list(self._records.values())}
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)
        self._mtime = self._path.stat().st_mtime

    def _bootstrap_locked(self) -> None:
        """首次启动创建三个角色的内置账号（密码来自环境变量，可覆盖）。"""
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        seeds = [
            ("consult", "咨询人员", Role.CONSULTANT.value, self._settings.init_consult_password),
            ("admin", "系统管理员", Role.ADMIN.value, self._settings.init_admin_password),
            ("maint", "系统维护", Role.MAINTAINER.value, self._settings.init_maint_password),
        ]
        self._records = {
            username: {
                "username": username,
                "display_name": display,
                "role": role,
                "password": hash_password(password),
                "disabled": False,
                "created_at": now,
                "last_login_at": "",
            }
            for username, display, role, password in seeds
        }
        self._save_locked()
        logger.warning(
            "已创建内置账号 %s（初始密码见 .env 的 INIT_*_PASSWORD，默认值必须尽快修改）",
            ", ".join(f"{u}/{ROLE_LABELS[r]}" for u, _, r, _ in seeds),
        )

    # ---------------- 查询 ----------------
    def list_users(self) -> list[User]:
        with self._lock:
            records = self._load_locked()
            return [self._to_user(r) for _, r in sorted(records.items())]

    def get(self, username: str) -> Optional[User]:
        with self._lock:
            record = self._load_locked().get((username or "").strip())
            return self._to_user(record) if record else None

    def get_password_version(self, username: str) -> str:
        with self._lock:
            record = self._load_locked().get((username or "").strip())
            return password_version(record.get("password", "")) if record else ""

    def count_enabled_admins(self) -> int:
        with self._lock:
            return sum(
                1
                for r in self._load_locked().values()
                if r.get("role") == Role.ADMIN.value and not r.get("disabled")
            )

    # ---------------- 认证 ----------------
    def authenticate(self, username: str, password: str) -> Optional[User]:
        with self._lock:
            record = self._load_locked().get((username or "").strip())
        if not record or record.get("disabled"):
            return None
        if not verify_password(password, record.get("password", "")):
            return None
        self.touch_login(record["username"])
        return self._to_user(record)

    def touch_login(self, username: str) -> None:
        with self._lock:
            record = self._load_locked().get(username)
            if not record:
                return
            record["last_login_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._save_locked()

    # ---------------- 变更 ----------------
    def create(
        self, username: str, display_name: str, role: str, password: str
    ) -> User:
        username = (username or "").strip().lower()
        if not _USERNAME_RE.match(username):
            raise ValueError("用户名需为 3~32 位小写字母/数字/._-，且以字母或数字开头")
        if Role.parse(role) is None:
            raise ValueError("角色不合法")
        if len(password or "") < MIN_PASSWORD_LEN:
            raise ValueError(f"密码至少 {MIN_PASSWORD_LEN} 位")
        with self._lock:
            records = self._load_locked()
            if username in records:
                raise ValueError("用户名已存在")
            records[username] = {
                "username": username,
                "display_name": (display_name or username)[:32],
                "role": Role.parse(role).value,  # type: ignore[union-attr]
                "password": hash_password(password),
                "disabled": False,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "last_login_at": "",
            }
            self._save_locked()
            return self._to_user(records[username])

    def update(
        self,
        username: str,
        *,
        display_name: Optional[str] = None,
        role: Optional[str] = None,
        disabled: Optional[bool] = None,
        password: Optional[str] = None,
    ) -> User:
        with self._lock:
            records = self._load_locked()
            record = records.get(username)
            if not record:
                raise ValueError("用户不存在")

            if role is not None:
                parsed = Role.parse(role)
                if parsed is None:
                    raise ValueError("角色不合法")
                was_admin = record.get("role") == Role.ADMIN.value and not record.get("disabled")
                losing_admin = was_admin and (parsed.value != Role.ADMIN.value)
                if losing_admin and self.count_enabled_admins() <= 1:
                    raise ValueError("必须保留至少一个启用状态的系统管理员")
                record["role"] = parsed.value

            if disabled is True:
                if record.get("role") == Role.ADMIN.value and self.count_enabled_admins() <= 1:
                    raise ValueError("必须保留至少一个启用状态的系统管理员")
                if record.get("username") == username and record.get("role") == Role.ADMIN.value:
                    # 允许，但由路由层再拦"不能停用自己"更稳妥；这里只保证不失去最后一个管理员
                    pass
                record["disabled"] = True
            elif disabled is False:
                record["disabled"] = False

            if display_name is not None:
                record["display_name"] = (display_name or record["username"])[:32]
            if password is not None:
                if len(password) < MIN_PASSWORD_LEN:
                    raise ValueError(f"密码至少 {MIN_PASSWORD_LEN} 位")
                record["password"] = hash_password(password)

            self._save_locked()
            return self._to_user(record)

    def update_profile(
        self,
        username: str,
        *,
        display_name: Optional[str] = None,
        phone: Optional[str] = None,
        email: Optional[str] = None,
        department: Optional[str] = None,
        avatar: Optional[str] = None,
    ) -> User:
        """自助资料修改：只允许本人改这几项，角色/状态/密码不在这里动。"""
        with self._lock:
            records = self._load_locked()
            record = records.get(username)
            if not record:
                raise ValueError("用户不存在")

            if display_name is not None:
                cleaned = (display_name or "").strip()
                if not cleaned:
                    raise ValueError("姓名不能为空")
                record["display_name"] = cleaned[:32]

            if phone is not None:
                cleaned = (phone or "").strip()
                if cleaned and not _PHONE_RE.match(cleaned):
                    raise ValueError("手机号格式不正确")
                record["phone"] = cleaned

            if email is not None:
                cleaned = (email or "").strip()
                if cleaned and (len(cleaned) > 64 or not _EMAIL_RE.match(cleaned)):
                    raise ValueError("邮箱格式不正确")
                record["email"] = cleaned

            if department is not None:
                record["department"] = (department or "").strip()[:32]

            if avatar is not None:
                # 允许传空串来清除头像
                if avatar:
                    if len(avatar) > MAX_AVATAR_CHARS:
                        raise ValueError("头像文件过大（请压缩到 200KB 以内）")
                    if not _AVATAR_RE.match(avatar):
                        raise ValueError("头像格式不支持，请上传 PNG/JPG/WEBP")
                record["avatar"] = avatar

            self._save_locked()
            return self._to_user(record)

    def change_password(self, username: str, old_password: str, new_password: str) -> User:
        with self._lock:
            record = self._load_locked().get(username)
        if not record or not verify_password(old_password, record.get("password", "")):
            raise ValueError("原密码不正确")
        if len(new_password or "") < MIN_PASSWORD_LEN:
            raise ValueError(f"密码至少 {MIN_PASSWORD_LEN} 位")
        return self.update(username, password=new_password)

    # ---------------- 转换 ----------------
    @staticmethod
    def _to_user(record: dict) -> User:
        role = Role.parse(record.get("role", "")) or Role.CONSULTANT
        return User(
            username=str(record.get("username", "")),
            display_name=str(record.get("display_name", "")),
            role=role,
            disabled=bool(record.get("disabled", False)),
            last_login_at=str(record.get("last_login_at", "")),
            phone=str(record.get("phone", "")),
            email=str(record.get("email", "")),
            department=str(record.get("department", "")),
            avatar=str(record.get("avatar", "")),
        )


_store: Optional[UserStore] = None
_store_lock = threading.Lock()


def get_user_store() -> UserStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = UserStore()
    return _store


def reset_user_store() -> None:
    """测试用：强制下次重新读取账号库。"""
    global _store
    with _store_lock:
        _store = None

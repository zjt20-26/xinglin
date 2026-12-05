"""身份与权限（纯领域概念，不依赖 Web 框架）。

三个角色对应三类入口，权限按"能做什么"划分，而不是按路由硬编码：

| 角色 | 入口 | 职责 |
| --- | --- | --- |
| 咨询人员 | `/` | 提问、查能力目录、看自己的会话；`/report` 只读报表、提交资料缺口 |
| 系统管理员 | `/admin` | 账号、统计大盘、权限审计、后台数据（文献入库）、异常处理 |
| 系统维护人员 | `/ops` | 服务/知识库/检索/模型维护与排查；处理咨询人员提交的资料缺口 |
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Role(str, Enum):
    CONSULTANT = "consultant"
    ADMIN = "admin"
    MAINTAINER = "maintainer"

    @classmethod
    def parse(cls, value: str) -> Optional["Role"]:
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            return None


ROLE_LABELS: dict[str, str] = {
    Role.CONSULTANT.value: "咨询人员",
    Role.ADMIN.value: "系统管理员",
    Role.MAINTAINER.value: "系统维护人员",
}

#: 登录后的默认落地页
ROLE_HOME: dict[str, str] = {
    Role.CONSULTANT.value: "/",
    Role.ADMIN.value: "/admin",
    Role.MAINTAINER.value: "/ops",
}

#: 权限点：路由与页面只声明"需要哪个权限"，不直接判断角色
PERMISSIONS: dict[str, frozenset[str]] = {
    Role.CONSULTANT.value: frozenset(
        {
            "ask", "capabilities",
            "report.view",   # 只读报表（不能改配置、不能碰知识库）
            "gaps.view",     # 看自己的资料缺口
            "gaps.submit",   # 把没答上来的问题提交给知识维护员
            "feedback",      # 有用 / 没用 反馈
        }
    ),
    Role.ADMIN.value: frozenset(
        {
            "ask", "capabilities",
            "admin.users", "admin.data", "admin.incidents",
            "admin.activity",  # 查看各账号的会话与提问记录
            "admin.audit",     # 知识上传/修改/删除的权限审计
            "report.view", "gaps.view", "feedback",
        }
    ),
    Role.MAINTAINER.value: frozenset(
        {
            "ask", "capabilities",
            "ops.status", "ops.maintenance", "ops.retrieval", "ops.version",
            "ops.config",      # 在线调整检索参数
            "ops.knowledge",   # 上传/删除文献、查看知识库文件
            "report.view",     # 只读报表
            "gaps.view", "gaps.submit", "gaps.resolve",  # 查看全部缺口、补完归档
            "feedback",
        }
    ),
}


@dataclass(frozen=True)
class User:
    """登录主体（不含任何密码材料）。"""

    username: str
    display_name: str
    role: Role
    disabled: bool = False
    last_login_at: str = ""
    #: 个人资料（咨询人员可自助编辑，管理员可代改）
    phone: str = ""
    email: str = ""
    department: str = ""
    #: 头像：data URL（image/*）或空。用内联数据避免再开一套文件服务与鉴权。
    avatar: str = ""

    @property
    def initials(self) -> str:
        name = (self.display_name or self.username or "?").strip()
        return name[:1].upper()

    @property
    def role_label(self) -> str:
        return ROLE_LABELS.get(self.role.value, self.role.value)

    @property
    def home(self) -> str:
        return ROLE_HOME.get(self.role.value, "/")

    def can(self, permission: str) -> bool:
        if self.disabled:
            return False
        return permission in PERMISSIONS.get(self.role.value, frozenset())

    def as_dict(self) -> dict:
        """对外的用户信息（13.3：绝不包含密码哈希/盐）。"""
        return {
            "username": self.username,
            "display_name": self.display_name,
            "role": self.role.value,
            "role_label": self.role_label,
            "home": self.home,
            "last_login_at": self.last_login_at,
            "phone": self.phone,
            "email": self.email,
            "department": self.department,
            "avatar": self.avatar,
            "initials": self.initials,
        }

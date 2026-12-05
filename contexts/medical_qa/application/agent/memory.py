"""短期记忆：只在「当前会话」内生效的上下文。

为什么放在服务端做：
用户追问「那它不能吃什么」时，单轮检索拿不到主语。前端把最近几轮问答随请求带上来
（不持久化到服务端历史里），服务端据此把追问改写成独立问句，再走原有的检索/生成链路。

边界（改这块之前先读）：
- 上文**只用于理解指代**，不作为证据；回答仍必须落在检索到的图谱/文献上；
- 条数与长度双限（``MAX_TURNS`` / ``MAX_TURN_CHARS``），避免前端塞长文撑爆 prompt 或注入；
- 改写失败一律降级为「上一轮问题 + 当前追问」拼接，绝不能让问答失败。
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

#: 参与改写的轮数（一问一答算一轮）
MAX_TURNS = 3
#: 单条上文的字符上限
MAX_TURN_CHARS = 300
#: 一次请求最多接受的消息条数（user/assistant 各算一条）
MAX_HISTORY_ITEMS = 6

#: 追问线索：出现这些词时几乎一定依赖上文。
#: 刻意不收单字"他/她/那"（会被"其他""那么"这类词误伤），宁少不滥。
_FOLLOWUP_CUES = (
    "它", "这个", "那个", "这些", "那些", "上面", "刚才", "前面",
    "还有", "呢", "同上", "同样", "继续", "再来", "那么", "然后",
)

#: 短问句阈值：中文问句普遍不长，太长就不会是"它呢"这种追问
SHORT_QUESTION_LEN = 8


def normalize_history(raw: Optional[Iterable[Any]]) -> list[dict[str, str]]:
    """清洗前端带来的上文：只留 user/assistant、截断长度、保留最近若干条。"""
    items: list[dict[str, str]] = []
    for turn in raw or []:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        items.append({"role": role, "content": content[:MAX_TURN_CHARS]})
    return items[-MAX_HISTORY_ITEMS:]


def format_history(history: Optional[Iterable[Any]], max_turns: int = MAX_TURNS) -> str:
    """把上文拼成给 LLM 的文本块；没有上文时返回空串。"""
    rows = normalize_history(history)[-(max_turns * 2):]
    if not rows:
        return ""
    label = {"user": "用户", "assistant": "助手"}
    return "\n".join(f"{label[row['role']]}：{row['content']}" for row in rows)


def previous_question(history: Optional[Iterable[Any]]) -> str:
    for turn in reversed(normalize_history(history)):
        if turn["role"] == "user":
            return turn["content"]
    return ""


def looks_like_followup(question: str) -> bool:
    """判断是否是需要上文的追问（指代词或极短问句）。"""
    q = (question or "").strip()
    if not q:
        return False
    if len(q) <= SHORT_QUESTION_LEN:
        return True
    return any(cue in q for cue in _FOLLOWUP_CUES)


def fallback_rewrite(question: str, history: Optional[Iterable[Any]]) -> str:
    """LLM 改写失败时的确定性兜底：把上一轮问题与当前追问拼在一起。"""
    q = (question or "").strip()
    prev = previous_question(history)
    if not prev or prev in q:
        return q
    return f"{prev}；追问：{q}"[:200]

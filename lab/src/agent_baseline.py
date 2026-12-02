from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    SYSTEM_PROMPT,
    compose_answer,
    estimate_context_tokens,
    estimate_tokens,
    facts_from_messages,
    is_recall_request,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _session_key(user_id: str, thread_id: str) -> str:
    # Thread được tách theo cả user để hai người dùng trùng thread_id không thấy lịch sử của nhau.
    return f"{user_id}\x1f{thread_id}"


class BaselineAgent:
    """Agent A: chỉ có within-session memory (lịch sử của đúng thread hiện tại).

    - Không có `User.md`, không có summary: mỗi lượt đưa toàn bộ lịch sử thread vào prompt.
    - Thread mới (kể cả cùng user) bắt đầu trống nên quên mọi fact cũ.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_sessions: dict[str, list[SessionState]] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            try:
                self.langchain_agent = self._maybe_build_langchain_agent()
            except Exception as exc:  # thiếu SDK/credentials → vẫn chạy offline
                print(f"[baseline] live mode unavailable, using offline: {type(exc).__name__}")

    def _session(self, user_id: str, thread_id: str) -> SessionState:
        key = _session_key(user_id, thread_id)
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._thread_sessions.setdefault(thread_id, []).append(self.sessions[key])
        return self.sessions[key]

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            try:
                return self._reply_live(user_id, thread_id, message)
            except Exception as exc:  # _reply_live đã rollback message user → chạy offline an toàn
                print(f"[baseline] live call failed ({type(exc).__name__}); falling back to offline")
        return self._reply_offline(thread_id, message, user_id=user_id)

    def token_usage(self, thread_id: str) -> int:
        return sum(s.token_usage for s in self._thread_sessions.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(s.prompt_tokens_processed for s in self._thread_sessions.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _prompt_tokens(self, session: SessionState) -> int:
        # system + toàn bộ lịch sử thread (đã gồm message hiện tại đúng một lần)
        return estimate_context_tokens([SYSTEM_PROMPT, *(m["content"] for m in session.messages)])

    def _reply_offline(self, thread_id: str, message: str, user_id: str = "default") -> dict[str, Any]:
        session = self._session(user_id, thread_id)
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = self._prompt_tokens(session)

        if is_recall_request(message):
            # Chỉ đọc lịch sử của thread hiện tại (không có lớp nhớ bền vững).
            response = compose_answer(message, facts_from_messages(session.messages))
        else:
            response = "Đã ghi nhận trong phiên này."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    # ------------------------------------------------------------------ live

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(user_id, thread_id)
        session.messages.append({"role": "user", "content": message})
        estimated = self._prompt_tokens(session)
        payload = [("system", SYSTEM_PROMPT)] + [
            ("human" if m["role"] == "user" else "ai", m["content"]) for m in session.messages
        ]
        try:
            result = self.langchain_agent.invoke(payload)
        except Exception:
            session.messages.pop()
            raise
        response = message_text(result).strip() or "(empty)"
        prompt_tokens = input_tokens_from_usage([result]) or estimated
        session.messages.append({"role": "assistant", "content": response})
        # Giữ cùng estimator cho cột "agent tokens" để so được với offline.
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: chat model của provider trong config (không cần agent framework)."""

        return build_chat_model(self.config.model)

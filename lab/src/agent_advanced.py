from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    SYSTEM_PROMPT,
    CompactMemoryManager,
    UserProfileStore,
    active_facts,
    compose_answer,
    estimate_context_tokens,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,  # noqa: F401  (API CP1, dùng trong test/benchmark)
    facts_from_messages,
    is_recall_request,
    render_profile_view,
    select_updates,
    summary_facts,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text

ADVANCED_INSTRUCTIONS = (
    "Dùng hồ sơ User.md cho fact dài hạn (giá trị trong hồ sơ là bản mới nhất), "
    "summary cho bối cảnh cũ và recent messages cho câu hỏi tiếp nối."
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


def _env_int(name: str) -> int | None:
    value = (os.getenv(name) or "").strip()
    return int(value) if value.isdigit() and int(value) > 0 else None


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session: recent messages của thread (CompactMemoryManager)
    2. persistent: `User.md` của từng user (UserProfileStore), đọc lại sau khi tạo instance mới
    3. compact: summary của phần lịch sử cũ khi thread vượt ngưỡng token

    Bonus:
    - B1 `config.confidence_threshold`: chỉ ghi fact có confidence ≥ ngưỡng.
    - B2 `decay_half_life` (env `PROFILE_DECAY_HALF_LIFE`, mặc định tắt): fact lâu không được
      xác nhận lại sẽ bị ẩn khỏi prompt/câu trả lời (vẫn còn trên đĩa, xác nhận lại thì sống lại).
    - B3 live mode: cùng pipeline memory, response do chat model của provider sinh ra.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, set[str]] = {}
        self.decay_half_life: int | None = _env_int("PROFILE_DECAY_HALF_LIFE")

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            try:
                self.langchain_agent = self._maybe_build_langchain_agent()
            except Exception as exc:  # thiếu SDK/credentials → vẫn chạy offline
                print(f"[advanced] live mode unavailable, using offline: {type(exc).__name__}")

    # ----------------------------------------------------------------- public

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    def context_for(self, user_id: str, thread_id: str) -> AgentContext:
        return AgentContext(user_id=user_id, memory_path=str(self.profile_store.path_for(user_id)))

    # --------------------------------------------------------------- pipeline

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}\x1f{thread_id}"
        self._thread_keys.setdefault(thread_id, set()).add(key)
        return key

    def _learn(self, user_id: str, message: str) -> dict[str, tuple[str, float]]:
        """Bước 1–2: trích fact, lọc theo confidence threshold, ghi vào User.md."""

        updates = select_updates(extract_profile_candidates(message), self.config.confidence_threshold)
        self.profile_store.upsert_facts(user_id, updates, tick=True)
        return updates

    def _profile_view(self, user_id: str) -> tuple[str, dict[str, str]]:
        doc = self.profile_store.load(user_id)
        facts = active_facts(doc, self.decay_half_life)
        return render_profile_view(doc, facts), {k: r.value for k, r in facts.items()}

    def _prompt_parts(self, user_id: str, thread_id: str) -> list[str]:
        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        profile_text, _ = self._profile_view(user_id)
        return [SYSTEM_PROMPT, ADVANCED_INSTRUCTIONS, profile_text, ctx["summary"], *(m["content"] for m in ctx["messages"])]

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """system + User.md (fact còn hiệu lực) + summary + recent (gồm message hiện tại một lần)."""

        return estimate_context_tokens(self._prompt_parts(user_id, thread_id))

    def _finish_turn(self, user_id: str, thread_id: str, message: str, response: str, prompt_tokens: int) -> None:
        self.compact_memory.append(self._key(user_id, thread_id), "assistant", response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = self._learn(user_id, message)
        self.compact_memory.append(self._key(user_id, thread_id), "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message, updates)
        self._finish_turn(user_id, thread_id, message, response, prompt_tokens)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline", "profile_updates": sorted(updates)}

    def _offline_response(
        self, user_id: str, thread_id: str, message: str, updates: dict[str, tuple[str, float]] | None = None
    ) -> str:
        """Trả lời xác định: hồ sơ bền vững là nguồn chính, fact trong thread chỉ lấp chỗ trống."""

        if not is_recall_request(message):
            if updates:
                saved = "; ".join(f"{PROFILE_FIELDS[k]} = {v}" for k, (v, _) in updates.items())
                return f"Đã lưu vào hồ sơ: {saved}."
            return "Đã ghi nhận."
        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        facts = {**summary_facts(ctx["summary"]), **facts_from_messages(ctx["messages"], self.config.confidence_threshold)}
        facts.update(self._profile_view(user_id)[1])
        return compose_answer(message, facts)

    # ------------------------------------------------------------------- live

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = self._learn(user_id, message)
        key = self._key(user_id, thread_id)
        self.compact_memory.append(key, "user", message)
        estimated = self._estimate_prompt_context_tokens(user_id, thread_id)
        ctx = self.compact_memory.context(key)
        profile_text, _ = self._profile_view(user_id)
        system = "\n\n".join(
            part for part in (SYSTEM_PROMPT, ADVANCED_INSTRUCTIONS, profile_text, ctx["summary"]) if part
        )
        payload = [("system", system)] + [
            ("human" if m["role"] == "user" else "ai", m["content"]) for m in ctx["messages"]
        ]
        try:
            result = self.langchain_agent.invoke(payload)
            response = message_text(result).strip() or "(empty)"
            prompt_tokens = input_tokens_from_usage([result]) or estimated
            mode = "live"
        except Exception as exc:  # lỗi mạng/quota: trả lời offline, không ghi lặp state
            print(f"[advanced] live call failed ({type(exc).__name__}); offline fallback for this turn")
            response = self._offline_response(user_id, thread_id, message, updates)
            prompt_tokens, mode = estimated, "offline-fallback"
        self._finish_turn(user_id, thread_id, message, response, prompt_tokens)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": mode, "profile_updates": sorted(updates)}

    def _maybe_build_langchain_agent(self):
        """Bonus live mode: chat model của provider trong config.

        Memory (User.md, summary, recent) vẫn do code trong lab quản lý để hai chế độ dùng
        cùng một pipeline và cùng cách đo; model chỉ thay phần sinh câu trả lời.
        """

        return build_chat_model(self.config.model)

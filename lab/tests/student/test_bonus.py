"""Test cho phần bonus B1 (confidence), B2 (decay), B3 (live wiring) và một số ca ngoài dataset."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import extract_profile_candidates, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, **overrides):
    config = load_config(tmp_path)
    return replace(config, state_dir=tmp_path / "state", live_mode=False, **overrides)


ASK = "Hiện tại mình sống ở đâu và làm nghề gì?"
HEDGED = [
    "Mình đang sống ở Cần Thơ và làm data analyst.",
    "Hình như tháng sau mình sẽ chuyển ra Hà Nội, nhưng chưa chắc.",
    "Có lẽ mình sẽ chuyển sang làm product manager.",
    "Hôm nay mình làm việc ở Đà Lạt.",
]


# --- B1: confidence threshold -------------------------------------------------

def test_hedged_statements_get_low_confidence():
    by_value = {c.value: c.confidence for m in HEDGED for c in extract_profile_candidates(m)}
    assert by_value["Cần Thơ"] >= 0.7 and by_value["data analyst"] >= 0.7
    assert by_value["Hà Nội"] < 0.7 and by_value["product manager"] < 0.7 and by_value["Đà Lạt"] < 0.7


def test_confidence_threshold_before_after(tmp_path: Path):
    answers = {}
    for threshold in (0.0, 0.7):
        agent = AdvancedAgent(make_config(tmp_path / str(threshold), confidence_threshold=threshold), force_offline=True)
        for message in HEDGED:
            agent.reply("ha", "learn", message)
        answers[threshold] = norm(agent.reply("ha", "ask", ASK)["response"])
    # trước (ngưỡng 0): fact rào đón ghi đè fact thật
    assert "cần thơ" not in answers[0.0] and "product manager" in answers[0.0]
    # sau (ngưỡng 0.7): giữ fact chắc chắn
    assert "cần thơ" in answers[0.7] and "data analyst" in answers[0.7]
    assert all(x not in answers[0.7] for x in ("hà nội", "đà lạt", "product manager"))


def test_threshold_does_not_block_confident_correction(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path, confidence_threshold=0.7), force_offline=True)
    agent.reply("ha", "learn", "Mình đang sống ở Cần Thơ.")
    agent.reply("ha", "learn", "Cập nhật nhé: mình đã chuyển hẳn ra Hải Phòng rồi.")
    answer = norm(agent.reply("ha", "ask", "Giờ mình sống ở đâu?")["response"])
    assert "hải phòng" in answer and "cần thơ" not in answer


# --- B2: decay ------------------------------------------------------------------

def _decay_run(tmp_path: Path, half_life, reconfirm_at=None, fillers=12):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.decay_half_life = half_life
    agent.reply("ngoc", "t", "Mình tên là Bảo Ngọc. Mình đang sống ở Vũng Tàu.")
    for i in range(fillers):
        if i == reconfirm_at:
            agent.reply("ngoc", "t", "Mình vẫn sống ở Vũng Tàu.")
        agent.reply("ngoc", "t", f"Ghi chú công việc số {i}.")
    restarted = AdvancedAgent(make_config(tmp_path), force_offline=True)
    restarted.decay_half_life = half_life
    return norm(restarted.reply("ngoc", "fresh", "Mình tên gì và đang sống ở đâu?")["response"])


def test_decay_off_keeps_fact(tmp_path: Path):
    answer = _decay_run(tmp_path, None)
    assert "vũng tàu" in answer and "bảo ngọc" in answer


def test_decay_hides_unconfirmed_fact_but_name_is_pinned(tmp_path: Path):
    answer = _decay_run(tmp_path, half_life=3)
    assert "vũng tàu" not in answer  # fact lâu không xác nhận bị ẩn → rủi ro quên fact còn đúng
    assert "bảo ngọc" in answer  # name được pin


def test_reconfirmation_refreshes_decayed_fact(tmp_path: Path):
    answer = _decay_run(tmp_path, half_life=3, reconfirm_at=10)
    assert "vũng tàu" in answer


def test_decay_is_soft_fact_stays_on_disk(tmp_path: Path):
    _decay_run(tmp_path, half_life=3)
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    assert "Vũng Tàu" in agent.profile_store.read_text("ngoc")


# --- B3: live path wiring (fake model, không gọi mạng) -----------------------------

class FakeAIMessage:
    def __init__(self, content: str, input_tokens: int):
        self.content = content
        self.usage_metadata = {"input_tokens": input_tokens, "output_tokens": 5}


class FakeChatModel:
    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    def invoke(self, payload):
        self.calls.append(payload)
        if self.fail:
            raise RuntimeError("quota")
        return FakeAIMessage("Bạn là Quốc Bảo, sống ở Quy Nhơn.", input_tokens=123)


def test_live_path_injects_profile_and_uses_provider_usage(tmp_path: Path):
    config = make_config(tmp_path)
    AdvancedAgent(config, force_offline=True).reply("bao", "old", "Mình tên là Quốc Bảo. Mình đang sống ở Quy Nhơn.")
    agent = AdvancedAgent(config, force_offline=True)
    agent.langchain_agent = FakeChatModel()
    result = agent.reply("bao", "new", "Mình tên gì?")
    assert result["mode"] == "live" and result["prompt_tokens"] == 123
    system_role, system_text = agent.langchain_agent.calls[0][0]
    assert system_role == "system" and "Quốc Bảo" in system_text and "Quy Nhơn" in system_text
    assert agent.langchain_agent.calls[0][-1] == ("human", "Mình tên gì?")
    assert agent.prompt_token_usage("new") == 123


def test_live_failure_falls_back_without_duplicating_state(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.langchain_agent = FakeChatModel(fail=True)
    result = agent.reply("bao", "t", "Mình tên là Quốc Bảo.")
    assert result["mode"] == "offline-fallback"
    messages = agent.compact_memory.context("bao\x1ft")["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]

    baseline = BaselineAgent(make_config(tmp_path), force_offline=True)
    baseline.langchain_agent = FakeChatModel(fail=True)
    assert baseline.reply("bao", "t", "Xin chào")["mode"] == "offline"
    assert [m["role"] for m in baseline.sessions["bao\x1ft"].messages] == ["user", "assistant"]


# --- Ca ngoài dataset -------------------------------------------------------------

def test_unknown_location_and_vietnamese_profession():
    facts = extract_profile_updates("Mình tên là Hoàng Yến. Mình đang sống ở Quảng Ngãi và làm giáo viên.")
    assert facts["name"] == "Hoàng Yến" and facts["location"] == "Quảng Ngãi" and facts["profession"] == "giáo viên"


def test_pet_name_is_not_user_name():
    facts = extract_profile_updates("Mình nuôi một con mèo tên Mướp.")
    assert "name" not in facts and facts["pet"] == "mèo tên Mướp"


def test_questions_with_locations_do_not_overwrite(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("x", "t", "Mình sống ở Huế.")
    agent.reply("x", "t", "Mình có nên chuyển ra Hà Nội không?")
    agent.reply("x", "t", "Ở Sài Gòn thời tiết thế nào?")
    assert "huế" in norm(agent.reply("x", "fresh", "Mình đang ở đâu?")["response"])

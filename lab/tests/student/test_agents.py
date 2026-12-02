from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    # chưa có file → chuỗi rỗng, size 0
    assert store.read_text("minh") == ""
    assert store.file_size("minh") == 0

    path = store.write_text("minh", "- Nơi ở: Cần Thơ\n- Nghề: tester\n")
    assert path.name == "User.md" and path.exists()
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())

    # edit chỉ thay đúng một lần xuất hiện
    store.write_text("minh", "Cần Thơ, Cần Thơ")
    assert store.edit_text("minh", "Cần Thơ", "Vinh") is True
    assert store.read_text("minh") == "Vinh, Cần Thơ"
    assert store.edit_text("minh", "Hà Nội", "x") is False
    assert store.read_text("minh") == "Vinh, Cần Thơ"
    assert store.file_size("minh") == len("Vinh, Cần Thơ".encode("utf-8"))

    # user khác hoa/thường không dùng chung file; ID thoát thư mục bị từ chối
    store.write_text("Minh", "khác")
    assert store.path_for("Minh") != store.path_for("minh")
    assert store.read_text("minh") == "Vinh, Cần Thơ"
    for bad in ("../x", "a/b", "..", "", "CON"):
        with pytest.raises(ValueError):
            store.path_for(bad)


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t", "user", "Mình tên là Quốc Bảo. Mình đang sống ở Quy Nhơn.")
    for i in range(6):
        manager.append("t", "user", f"Đoạn bối cảnh dài số {i}. " + "Nội dung lặp để vượt ngưỡng. " * 8)
    ctx = manager.context("t")

    # recent giữ nguyên nội dung + thứ tự
    assert [m["content"] for m in ctx["messages"]] == [
        f"Đoạn bối cảnh dài số {i}. " + "Nội dung lặp để vượt ngưỡng. " * 8 for i in (4, 5)
    ]
    assert ctx["compactions"] == manager.compaction_count("t") >= 2
    # summary vẫn giữ fact từ message đầu dù đã nén nhiều lần, và ngắn hơn phần bị thay
    summary = norm(ctx["summary"])
    assert "quốc bảo" in summary and "quy nhơn" in summary
    replaced = estimate_tokens("Mình tên là Quốc Bảo. Mình đang sống ở Quy Nhơn.") + sum(
        estimate_tokens(f"Đoạn bối cảnh dài số {i}. " + "Nội dung lặp để vượt ngưỡng. " * 8) for i in range(4)
    )
    assert 0 < estimate_tokens(ctx["summary"]) < replaced
    # thread khác không bị ảnh hưởng; thread lạ trả state rỗng
    assert manager.compaction_count("khác") == 0
    assert manager.context("khác") == {"messages": [], "summary": "", "compactions": 0}


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    teach = "Mình tên là Quốc Bảo. Mình đang sống ở Quy Nhơn và làm QA engineer."
    baseline.reply("bao", "s1", teach)
    advanced.reply("bao", "s1", teach)
    advanced.reply("bao", "s1", "Mình không còn ở Quy Nhơn, giờ mình chuyển ra Hải Phòng sống.")
    advanced.reply("bao", "s1", "Đà Lạt chỉ là nơi đi du lịch thôi.")

    question = "Mình tên gì, đang sống ở đâu và làm nghề gì?"
    # Baseline: nhớ trong cùng thread, quên ở thread mới
    assert "quốc bảo" in norm(baseline.reply("bao", "s1", question)["response"])
    assert "quốc bảo" not in norm(baseline.reply("bao", "s2", question)["response"])

    # Advanced: tạo instance mới từ cùng state_dir rồi hỏi ở thread mới
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("bao", "s2", question)["response"])
    assert "quốc bảo" in answer and "hải phòng" in answer and "qa engineer" in answer
    assert "quy nhơn" not in answer and "đà lạt" not in answer
    # user khác không thấy hồ sơ của "bao"
    other = norm(restarted.reply("khach", "s2", question)["response"])
    assert "quốc bảo" not in other and "hải phòng" not in other
    assert "Quốc Bảo" in restarted.profile_store.read_text("bao")


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("u", "long", "Mình tên là Quốc Bảo.")
    baseline.reply("u", "long", "Mình tên là Quốc Bảo.")
    for i in range(30):
        text = f"Báo cáo vận hành tuần {i}: " + "pipeline chạy ổn, cần theo dõi chi phí GPU. " * 6
        baseline.reply("u", "long", text)
        advanced.reply("u", "long", text)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    adv, base = advanced.prompt_token_usage("long"), baseline.prompt_token_usage("long")
    assert 0 < adv < base / 2
    # Token hội thoại không cộng lặp lịch sử: hai agent cùng thứ tự lớn
    assert advanced.token_usage("long") < adv
    # Sau compact vẫn trả lời được fact ở đầu thread
    assert "quốc bảo" in norm(advanced.reply("u", "long", "Mình tên gì?")["response"])

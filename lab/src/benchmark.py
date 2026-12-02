from __future__ import annotations

import argparse
import json
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


@dataclass
class RecallRecord:
    conversation_id: str
    question: str
    answer: str
    expected: list[str]
    forbidden: list[str] = field(default_factory=list)
    recall: float = 0.0
    quality: float = 0.0


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (UTF-8, giữ nguyên thứ tự conversation)."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of conversations")
    return data


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (hoặc expected rỗng)."""

    if not expected:
        return 0
    answer_n = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in answer_n)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


_UNCERTAIN = ("chưa có thông tin", "không biết", "không nhớ", "i don't know")


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality 0–5 (heuristic offline, KHÔNG phải đánh giá ngữ nghĩa của model):

    - 3 điểm × tỉ lệ chuỗi kỳ vọng xuất hiện (coverage liên tục, mịn hơn recall 0/0.5/1)
    - 1 điểm nếu ngắn gọn: 0 < estimate_tokens(answer) ≤ 80
    - 1 điểm nếu trả lời dứt khoát: không chứa cụm "chưa có thông tin"/"không biết"
    Câu trả lời rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    answer_n = _norm(answer)
    coverage = sum(1 for item in expected if _norm(item) in answer_n) / len(expected) if expected else 0.0
    concise = 1.0 if 0 < estimate_tokens(answer) <= 80 else 0.0
    decisive = 0.0 if any(marker in answer_n for marker in _UNCERTAIN) else 1.0
    return round(min(5.0, 3.0 * coverage + concise + decisive), 4)


def _evaluate(agent, conversations: list[dict[str, Any]]) -> tuple[list[str], list[RecallRecord]]:
    """Giao thức thống nhất: train từng conversation rồi hỏi recall ngay, mỗi câu một thread mới.

    Agent chỉ nhận `question`; `expected_contains`/`forbidden_contains` chỉ dùng để chấm.
    """

    threads: list[str] = []
    records: list[RecallRecord] = []
    for index, conversation in enumerate(conversations):
        conv_id = str(conversation.get("id", index))
        user_id = conversation["user_id"]
        train_thread = f"{index:03d}-{conv_id}-train"
        threads.append(train_thread)
        for turn in conversation.get("turns", []):
            agent.reply(user_id, train_thread, turn)
        for q_index, item in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{index:03d}-{conv_id}-recall-{q_index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = list(item.get("expected_contains", []))
            records.append(
                RecallRecord(
                    conversation_id=conv_id,
                    question=item["question"],
                    answer=answer,
                    expected=expected,
                    forbidden=list(item.get("forbidden_contains", [])),
                    recall=float(recall_points(answer, expected)),
                    quality=float(heuristic_quality(answer, expected)),
                )
            )
    return threads, records


def _row(agent_name: str, agent, conversations, threads, records, before: dict[str, int]) -> BenchmarkRow:
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(r.recall for r in records) / len(records), 4) if records else 0.0,
        response_quality=round(sum(r.quality for r in records) / len(records), 4) if records else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(u) - size for u, size in before.items()),
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def _users(conversations) -> list[str]:
    return list(dict.fromkeys(c["user_id"] for c in conversations))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent trên cả suite và trả về sáu chỉ số (gồm cả các lượt recall)."""

    before = {user: agent.memory_file_size(user) for user in _users(conversations)}
    threads, records = _evaluate(agent, conversations)
    return _row(agent_name, agent, conversations, threads, records, before)


def format_rows(rows: list[BenchmarkRow]) -> str:
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    try:
        from tabulate import tabulate

        return tabulate(table, headers=COLUMNS, tablefmt="github", disable_numparse=True)
    except ImportError:  # pragma: no cover - tabulate nằm trong requirements
        lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in table]
        return "\n".join(lines)


def _suite_stats(conversations) -> str:
    turns = sum(len(c.get("turns", [])) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation · {turns} lượt · {questions} câu recall"


def _run_suite(config, conversations, agents, force_offline: bool = True, tweak=None) -> tuple[list[BenchmarkRow], dict]:
    """Mỗi agent có agent mới + state tạm mới; state tự dọn khi xong."""

    rows, details = [], {}
    for name, cls in agents:
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            agent = cls(replace(config, state_dir=Path(tmp)), force_offline=force_offline)
            if tweak:
                tweak(agent)
            before = {user: agent.memory_file_size(user) for user in _users(conversations)}
            threads, records = _evaluate(agent, conversations)
            rows.append(_row(name, agent, conversations, threads, records, before))
            details[name] = records
    return rows, details


# ---------------------------------------------------------------------------
# Bonus: dữ liệu ngoài dataset cho B1 (confidence) và B2 (decay)
# ---------------------------------------------------------------------------

BONUS_CONFIDENCE_SUITE = [
    {
        "id": "b1-hedge",
        "user_id": "bonus_thu_ha",
        "turns": [
            "Chào bạn, mình tên là Thu Hà.",
            "Mình đang sống ở Cần Thơ và làm data analyst cho một công ty bán lẻ.",
            "Hình như tháng sau mình sẽ chuyển ra Hà Nội, nhưng chưa chắc.",
            "Có lẽ mình sẽ chuyển sang làm product manager.",
            "Hôm nay mình làm việc ở Đà Lạt.",
        ],
        "recall_questions": [
            {
                "question": "Hiện tại mình sống ở đâu và làm nghề gì?",
                "expected_contains": ["Cần Thơ", "data analyst"],
                "forbidden_contains": ["Hà Nội", "product manager", "Đà Lạt"],
            }
        ],
    },
    {
        "id": "b1-real-correction",
        "user_id": "bonus_thu_ha",
        "turns": ["Cập nhật nhé: mình đã chuyển hẳn ra Hải Phòng rồi.", "Nghề của mình vẫn là data analyst."],
        "recall_questions": [
            {
                "question": "Giờ mình sống ở đâu?",
                "expected_contains": ["Hải Phòng"],
                "forbidden_contains": ["Cần Thơ", "Hà Nội", "Đà Lạt"],
            }
        ],
    },
]

_FILLERS = [
    "Hôm nay mình review pipeline dữ liệu số {i}.",
    "Mình đọc thêm tài liệu về monitoring phần {i}.",
    "Chiều nay team họp sprint lần {i}.",
]

BONUS_DECAY_SUITE = [
    {
        "id": "b2-unconfirmed",
        "user_id": "bonus_bao_ngoc",
        "turns": ["Mình tên là Bảo Ngọc. Mình đang sống ở Vũng Tàu và làm data engineer."]
        + [_FILLERS[i % 3].format(i=i) for i in range(12)],
        "recall_questions": [
            {"question": "Mình tên gì, đang sống ở đâu và làm nghề gì?", "expected_contains": ["Bảo Ngọc", "Vũng Tàu", "data engineer"]}
        ],
    },
    {
        "id": "b2-reconfirmed",
        "user_id": "bonus_bao_ngoc",
        "turns": [_FILLERS[i % 3].format(i=i) for i in range(12, 18)]
        + ["Mình vẫn sống ở Vũng Tàu và vẫn làm data engineer."]
        + [_FILLERS[i % 3].format(i=i) for i in range(18, 21)],
        "recall_questions": [
            {"question": "Mình đang sống ở đâu và làm nghề gì?", "expected_contains": ["Vũng Tàu", "data engineer"]}
        ],
    },
]


def _stale_rate(records: list[RecallRecord]) -> float:
    checked = [r for r in records if r.forbidden]
    if not checked:
        return 0.0
    return sum(1 for r in checked if any(_norm(f) in _norm(r.answer) for f in r.forbidden)) / len(checked)


def run_bonus(config, standard) -> None:
    advanced = [("Advanced", AdvancedAgent)]

    print("## Bonus B1 — Confidence threshold (before/after)")
    print(f"Suite ngoài dataset: {_suite_stats(BONUS_CONFIDENCE_SUITE)}; ngưỡng mặc định = {config.confidence_threshold}")
    table = []
    for threshold in (0.0, config.confidence_threshold):
        cfg = replace(config, confidence_threshold=threshold)
        rows, details = _run_suite(cfg, BONUS_CONFIDENCE_SUITE, advanced)
        std_rows, _ = _run_suite(cfg, standard, advanced)
        table.append((threshold, rows[0], _stale_rate(details["Advanced"]), std_rows[0], details["Advanced"]))
    print("| threshold | bonus recall | stale-fact rate | bonus memory (bytes) | standard recall |")
    print("|---|---|---|---|---|")
    for threshold, row, stale, std_row, _ in table:
        print(f"| {threshold:.2f} | {row.recall_score:.3f} | {stale:.2f} | {row.memory_growth_bytes} | {std_row.recall_score:.3f} |")
    for threshold, _, _, _, records in table:
        for record in records:
            print(f"\n[threshold={threshold:.2f}] Q: {record.question}\n{record.answer}")

    print("\n## Bonus B2 — Memory decay (logical clock = số lượt của user)")
    print(f"Suite ngoài dataset: {_suite_stats(BONUS_DECAY_SUITE)}; name được pin (không decay)")
    print("| half-life (lượt) | decay-suite recall | standard recall | stress recall |")
    print("|---|---|---|---|")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")
    decay_details = {}
    for half_life in (None, 50, 3):
        def tweak(agent, hl=half_life):
            agent.decay_half_life = hl

        rows, details = _run_suite(config, BONUS_DECAY_SUITE, advanced, tweak=tweak)
        std_rows, _ = _run_suite(config, standard, advanced, tweak=tweak)
        stress_rows, _ = _run_suite(config, stress, advanced, tweak=tweak)
        label = "off" if half_life is None else str(half_life)
        decay_details[label] = details["Advanced"]
        print(f"| {label} | {rows[0].recall_score:.3f} | {std_rows[0].recall_score:.3f} | {stress_rows[0].recall_score:.3f} |")
    for label, records in decay_details.items():
        for record in records:
            print(f"\n[half-life={label}] {record.conversation_id} Q: {record.question}\n{record.answer}")


def run_live(config, suites) -> int:
    if not config.live_mode:
        print(
            "Live mode chưa bật: đặt LLM_PROVIDER, LLM_MODEL, API key trong `.env` và LAB_FORCE_OFFLINE=0. "
            "Core benchmark không cần live."
        )
        return 0
    print(f"## Live vs offline — provider={config.model.provider}, model={config.model.model_name} (không in API key)")
    agents = [("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)]
    for title, conversations in suites:
        for mode, offline in (("offline", True), ("live", False)):
            started = time.perf_counter()
            rows, details = _run_suite(config, conversations, agents, force_offline=offline)
            print(f"\n### {title} — {mode} ({time.perf_counter() - started:.1f}s)")
            print(format_rows(rows))
            if mode == "live":
                for name, records in details.items():
                    for record in records[:3]:
                        print(f"\n[{name}] Q: {record.question}\nA: {record.answer[:400]}")
    print("\nGhi chú: ở live, Prompt tokens processed lấy từ usage_metadata của provider nếu có, nên không cùng thang với estimator offline.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Day18 memory benchmark (offline mặc định)")
    parser.add_argument("--bonus", action="store_true", help="chạy thêm đối chứng bonus B1/B2")
    parser.add_argument("--live", action="store_true", help="so sánh offline/live (cần .env có API key)")
    args = parser.parse_args()

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")
    suites = [("Standard", standard), ("Long-Context Stress", stress)]

    if args.live:
        raise SystemExit(run_live(config, suites))

    agents = [("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)]
    print("# Day18 Track3 — Memory benchmark (offline, deterministic)")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, compact_keep_messages={config.compact_keep_messages}, "
        f"confidence_threshold={config.confidence_threshold}; estimator = ceil(len(NFC text)/4)"
    )
    for title, conversations in suites:
        rows, _ = _run_suite(config, conversations, agents)
        print(f"\n## {title} ({_suite_stats(conversations)})\n")
        print(format_rows(rows))

    if args.bonus:
        print()
        run_bonus(config, standard)


if __name__ == "__main__":
    main()

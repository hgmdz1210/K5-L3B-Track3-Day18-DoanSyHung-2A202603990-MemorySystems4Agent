from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

try:  # dùng chung ngưỡng mặc định với LabConfig
    from config import DEFAULT_CONFIDENCE_THRESHOLD
except Exception:  # pragma: no cover - config luôn có trong lab/src
    DEFAULT_CONFIDENCE_THRESHOLD = 0.7

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field nhiều giá trị: fact mới được gộp vào danh sách thay vì thay thế.
MULTI_VALUE_FIELDS = {"interests", "response_style"}
# Field không bị decay (danh tính ổn định).
PINNED_FIELDS = {"name"}
MAX_INTERESTS = 8

SYSTEM_PROMPT = "Bạn là trợ lý tiếng Việt. Trả lời ngắn gọn, đúng sự thật, dựa trên ngữ cảnh được cung cấp."


# ---------------------------------------------------------------------------
# CP1 — estimator
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token xác định: ~4 ký tự (NFC, đã strip) cho một token.

    Chuỗi rỗng/chỉ có khoảng trắng trả 0; chuỗi có nội dung trả số nguyên dương.
    Chuẩn hóa NFC để cùng một câu gõ dạng NFD/NFC cho cùng số token.
    """

    if not text:
        return 0
    stripped = unicodedata.normalize("NFC", text).strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def estimate_context_tokens(parts: list[str]) -> int:
    """Tổng token của các phần context (system, profile, summary, từng message)."""

    return sum(estimate_tokens(part) for part in parts)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


# ---------------------------------------------------------------------------
# CP1 — User.md storage
# ---------------------------------------------------------------------------

_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


@dataclass
class FactRecord:
    """Một fact trong User.md kèm metadata cho confidence/decay."""

    field: str
    value: str
    confidence: float = 1.0
    updated_at: int = 0  # đồng hồ logic (số lượt) khi fact được ghi/xác nhận gần nhất
    hits: int = 1  # số lần fact được xác nhận lại


@dataclass
class ProfileDoc:
    user_id: str
    clock: int = 0
    facts: dict[str, FactRecord] = field(default_factory=dict)
    extras: list[str] = field(default_factory=list)  # nội dung tự do không thuộc schema


_FACT_LINE = re.compile(
    r"^- (?P<label>[^:]+): (?P<value>.*?) <!-- key=(?P<key>[a-z_]+) conf=(?P<conf>[0-9.]+) "
    r"at=(?P<at>\d+) hits=(?P<hits>\d+) -->$"
)
_CLOCK_LINE = re.compile(r"^<!-- memory-clock: (\d+) -->$")
_HEADER_PREFIX = "# User.md"
_FACTS_HEADING = "## Hồ sơ ổn định"
_EXTRAS_HEADING = "## Ghi chú khác"


def parse_profile(user_id: str, text: str) -> ProfileDoc:
    doc = ProfileDoc(user_id=user_id)
    for raw in (text or "").splitlines():
        line = raw.rstrip("\r")
        clock = _CLOCK_LINE.match(line.strip())
        fact = _FACT_LINE.match(line.strip())
        if clock:
            doc.clock = int(clock.group(1))
        elif fact and fact.group("key") in PROFILE_FIELDS:
            doc.facts[fact.group("key")] = FactRecord(
                field=fact.group("key"),
                value=fact.group("value"),
                confidence=float(fact.group("conf")),
                updated_at=int(fact.group("at")),
                hits=int(fact.group("hits")),
            )
        elif line.strip() in {"", _FACTS_HEADING, _EXTRAS_HEADING} or line.startswith(_HEADER_PREFIX):
            continue
        else:
            doc.extras.append(line)
    return doc


def _clean_value(value: str) -> str:
    return normalize_text(value).replace("<!--", "").replace("-->", "").strip(" .,;:")


def render_profile(doc: ProfileDoc) -> str:
    lines = [f"{_HEADER_PREFIX} — {doc.user_id}", "", f"<!-- memory-clock: {doc.clock} -->", "", _FACTS_HEADING]
    for key in PROFILE_FIELDS:
        rec = doc.facts.get(key)
        if rec is None:
            continue
        lines.append(
            f"- {PROFILE_FIELDS[key]}: {_clean_value(rec.value)} <!-- key={key} conf={rec.confidence:.2f} "
            f"at={rec.updated_at} hits={rec.hits} -->"
        )
    if doc.extras:
        lines += ["", _EXTRAS_HEADING, *doc.extras]
    return "\n".join(lines) + "\n"


def render_profile_view(doc: ProfileDoc, facts: dict[str, FactRecord]) -> str:
    """Phần hồ sơ đưa vào prompt: chỉ fact còn hiệu lực, không metadata."""

    lines = [f"{_HEADER_PREFIX} — {doc.user_id}"]
    for key in PROFILE_FIELDS:
        if key in facts:
            lines.append(f"- {PROFILE_FIELDS[key]}: {facts[key].value}")
    lines += doc.extras
    return "\n".join(lines) if (facts or doc.extras) else ""


def decay_strength(rec: FactRecord, clock: int, half_life: int | None) -> float:
    """Độ mạnh của fact sau decay: confidence * 0.5^(tuổi / (half_life * hits)).

    Fact được nhắc lại nhiều lần (hits cao) giảm chậm hơn; field PINNED không decay.
    `half_life=None` tắt decay.
    """

    if not half_life or rec.field in PINNED_FIELDS:
        return rec.confidence
    age = max(0, clock - rec.updated_at)
    return rec.confidence * 0.5 ** (age / (half_life * max(1, rec.hits)))


def active_facts(doc: ProfileDoc, half_life: int | None = None, floor: float = 0.35) -> dict[str, FactRecord]:
    return {k: r for k, r in doc.facts.items() if decay_strength(r, doc.clock, half_life) >= floor}


def merge_fact_value(field_name: str, old: str | None, new: str) -> str:
    """Gộp giá trị cho field nhiều giá trị; field đơn trị lấy giá trị mới (correction)."""

    if field_name not in MULTI_VALUE_FIELDS or not old:
        return _strip_negated_traits(new) if field_name == "response_style" else new
    items = [x.strip() for x in old.split(";") if x.strip()]
    for item in (x.strip() for x in new.split(";") if x.strip()):
        if field_name == "response_style" and item.startswith("không "):
            items = [x for x in items if _norm(x) != _norm(item[6:])]
            continue
        if field_name == "response_style" and re.fullmatch(r"\d+ bullet", item):
            items = [x for x in items if not re.fullmatch(r"(\d+ )?bullet", x)]
        if field_name == "response_style" and item == "bullet" and any(re.fullmatch(r"\d+ bullet", x) for x in items):
            continue
        items = [x for x in items if _norm(x) != _norm(item)] + [item]
    if field_name == "interests":
        items = items[-MAX_INTERESTS:]
    return "; ".join(items)


def _strip_negated_traits(value: str) -> str:
    return "; ".join(x.strip() for x in value.split(";") if x.strip() and not x.strip().startswith("không "))


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`: mỗi user một file `<root>/<user>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        """Ánh xạ user → file. Từ chối ID có thể thoát khỏi `root_dir` bằng ValueError."""

        if not isinstance(user_id, str) or not _SAFE_USER_ID.match(user_id) or ".." in user_id:
            raise ValueError(f"Unsafe user id: {user_id!r}")
        if user_id.split(".")[0].lower() in _WINDOWS_RESERVED:
            raise ValueError(f"Reserved user id: {user_id!r}")
        # Hệ thống file Windows/macOS không phân biệt hoa thường: thêm hash để `An` và `an`
        # không bao giờ dùng chung một file.
        folder = user_id.lower()
        if folder != user_id:
            folder += "-" + hashlib.sha1(user_id.encode("utf-8")).hexdigest()[:8]
        root = Path(self.root_dir).resolve()
        path = (root / folder / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"User path escapes root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_bytes().decode("utf-8") if path.exists() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để Windows không đổi `\n` thành `\r\n` (file_size phải khớp UTF-8).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc -------------------------------------------------

    def load(self, user_id: str) -> ProfileDoc:
        return parse_profile(user_id, self.read_text(user_id))

    def save(self, doc: ProfileDoc) -> Path:
        return self.write_text(doc.user_id, render_profile(doc))

    def facts(self, user_id: str, half_life: int | None = None) -> dict[str, str]:
        doc = self.load(user_id)
        return {k: r.value for k, r in active_facts(doc, half_life).items()}

    def upsert_facts(
        self, user_id: str, updates: dict[str, tuple[str, float]], tick: bool = True
    ) -> ProfileDoc:
        """Ghi các fact (value, confidence) vào User.md; tăng đồng hồ logic nếu `tick`.

        Field đơn trị: giá trị mới thay giá trị cũ (correction). Cùng giá trị: tăng `hits`.
        """

        doc = self.load(user_id)
        if tick:
            doc.clock += 1
        for key, (value, confidence) in updates.items():
            if key not in PROFILE_FIELDS or not value.strip():
                continue
            old = doc.facts.get(key)
            merged = merge_fact_value(key, old.value if old else None, value)
            if not merged:
                continue
            if old and _norm(old.value) == _norm(merged):
                old.hits += 1
                old.confidence = max(old.confidence, confidence)
                old.updated_at = doc.clock
            else:
                doc.facts[key] = FactRecord(
                    key, merged, confidence, doc.clock, (old.hits + 1) if old and key in MULTI_VALUE_FIELDS else 1
                )
        if tick or updates:
            self.save(doc)
        return doc


# ---------------------------------------------------------------------------
# CP1 — fact extraction
# ---------------------------------------------------------------------------


@dataclass
class FactCandidate:
    field: str
    value: str
    confidence: float
    reason: str


_QUESTION_TAIL = re.compile(
    r"(?:là gì|gì|ở đâu|đâu|nào|bao nhiêu|phải không|đúng không|có .{1,60} không|chưa)\s*[.!]*\s*$"
)
_HEDGE = re.compile(
    r"(?<!\w)(?:hình như|có lẽ|chắc là|không chắc|chưa chắc|nghe nói|dự định|đang định|định(?!\s+cư)|sắp|cân nhắc|"
    r"có khi|biết đâu|có thể|sẽ|maybe|probably)(?!\w)"
)
_TEMPORARY = re.compile(
    r"(?<!\w)(?:hôm nay|tối nay|sáng nay|chiều nay|trưa nay|mấy ngày|vài ngày|hai ngày|ba ngày|"
    r"cuối tuần|tạm thời|tuần trước)(?!\w)"
)


def is_question(sentence: str) -> bool:
    text = _norm(normalize_text(sentence))
    return text.endswith("?") or bool(_QUESTION_TAIL.search(text))


def _clause_before(sentence: str, start: int, floor: int = 0) -> str:
    return re.split(r"[,;:]", sentence[floor:start])[-1].casefold()


def _clause_after(sentence: str, end: int, ceil: int | None = None) -> str:
    return re.split(r"[,;:.!?]", sentence[end:ceil])[0].casefold()


def _capitalized_run(text: str, max_words: int = 4) -> str:
    """Lấy chuỗi từ viết hoa liên tiếp ở đầu `text` (tên riêng)."""

    segment = re.split(r"[,.;:!?()\"]", text, maxsplit=1)[0]
    words: list[str] = []
    for word in segment.split():
        if not word[0].isupper() or len(words) >= max_words:
            break
        words.append(word)
    return " ".join(words)


_STOP_WORDS = {
    "như", "nhưng", "mỗi", "và", "rồi", "vì", "để", "cho", "buổi", "khi", "lúc", "hằng", "hàng",
    "nhé", "lắm", "nữa", "ở", "tại", "với", "thì", "mà", "từ", "cũng", "của", "trong", "là",
}


def _phrase(text: str, max_words: int = 4) -> str:
    segment = re.split(r"[,.;:!?()\"]", text, maxsplit=1)[0]
    words: list[str] = []
    for word in segment.split():
        if word.casefold() in _STOP_WORDS or len(words) >= max_words:
            break
        words.append(word)
    return " ".join(words)


# --- name -----------------------------------------------------------------
_NAME_CUE = re.compile(
    r"(?:(?<!\w)(?:mình|tôi|em|tớ)\s+tên(?:\s+là)?|(?<!\w)tên\s+(?:của\s+)?(?:mình|tôi|em|tớ)(?:\s+là)?|"
    r"(?:^|(?<=[:;,]))\s*tên(?:\s+là)?)\s+",
    re.IGNORECASE,
)


def _name_candidates(sentence: str) -> list[FactCandidate]:
    out = []
    for match in _NAME_CUE.finditer(sentence):
        name = _capitalized_run(sentence[match.end():])
        if name:
            conf = 0.95 if "là" in match.group(0).casefold() else 0.85
            out.append(FactCandidate("name", name, conf, "name cue"))
    return out


# --- location -------------------------------------------------------------
_LOC_POSITIVE = re.compile(
    r"(?:(?<!\w)ở|(?<!\w)tại|sống|định cư|quê|nơi ở(?: hiện tại)?(?: là| ở)?|"
    r"chuyển(?: hẳn| luôn)?(?: sang| ra| vào| về| đến| tới)(?: sống)?(?: ở| tại)?)\s*$"
)
_LOC_WORK = re.compile(r"làm việc\s+(?:ở|tại)\s*$")
_LOC_NEGATIVE_PRE = re.compile(
    r"không còn|không sống|không ở|không phải|chứ không|lúc đầu|trước đó|trước đây|(?<!\w)từng|(?<!\w)cũ(?!\w)|"
    r"nhắc|đừng|họp|công tác|du lịch|đi chơi|bay ra|ghé|(?<!\w)từ\s*$"
)
_LOC_NEGATIVE_POST = re.compile(
    r"chỉ là|không phải nơi ở|đi họp|bay ra họp|công tác|du lịch|ví dụ cũ|trước đây|lúc trước"
)
_LOC_FALLBACK_CUE = re.compile(r"(?:sống(?:\s+(?:ở|tại))?|đang ở|hiện ở|vẫn ở|(?:mình|tôi|em) ở)\s+", re.IGNORECASE)


def _location_candidates(sentence: str) -> list[FactCandidate]:
    spans: list[tuple[int, int, str]] = []
    for name, start in find_known_locations(sentence):
        spans.append((start, start + len(name), name))
    # Địa danh ngoài danh sách cho sẵn: cụm viết hoa ngay sau động từ cư trú.
    for match in _LOC_FALLBACK_CUE.finditer(sentence):
        name = _capitalized_run(sentence[match.end():])
        start = match.end()
        if name and not any(s <= start < e for s, e, _ in spans):
            spans.append((start, start + len(name), name))
    spans.sort()

    lowered = _norm(sentence)
    out = []
    prev_end = 0
    for start, end, name in spans:
        pre = _clause_before(sentence, start, prev_end)
        whole_pre = sentence[:start].casefold()
        next_start = next((s for s, _, _ in spans if s > start), None)
        post = _clause_after(sentence, end, next_start)
        prev_end = end
        if _LOC_NEGATIVE_PRE.search(pre) or _LOC_NEGATIVE_POST.search(post):
            continue
        if _LOC_WORK.search(pre):
            conf, reason = 0.75, "work-place cue"
        elif _LOC_POSITIVE.search(pre):
            conf, reason = 0.9, "residence cue"
        elif re.search(r"(?<!\w)sang\s*$", pre) and "từ" in whole_pre and re.search(r"nơi ở|chuyển|cập nhật", lowered):
            conf, reason = 0.85, "từ X sang Y"
        else:
            continue
        if _HEDGE.search(lowered):
            conf, reason = 0.4, reason + " + hedge"
        elif _TEMPORARY.search(lowered):
            conf, reason = 0.45, reason + " + temporary"
        out.append(FactCandidate("location", name, conf, reason))
    return out


# --- profession -----------------------------------------------------------
_JOB_EN = re.compile(
    r"(?<![\w-])((?:[A-Za-z][A-Za-z0-9+#/.-]*\s+){0,2}(?:engineer|developer|manager|scientist|analyst|designer|"
    r"architect|researcher|consultant|intern|tester|administrator|specialist|officer|founder))s?(?!\w)",
    re.IGNORECASE,
)
_JOB_VI = re.compile(
    r"(?<!\w)(kỹ sư(?:\s+(?!cho|ở|tại|và|của|nhưng)[^\s,.;:!?]+){0,2}|lập trình viên|giáo viên|giảng viên|"
    r"bác sĩ|y tá|kế toán|luật sư|nhà báo|nhà thiết kế|kiến trúc sư|dược sĩ|sinh viên|nghiên cứu sinh)(?!\w)",
    re.IGNORECASE,
)
# Từ ASCII không phải bổ ngữ nghề (gồm từ tiếng Việt không dấu hay đứng trước chức danh).
_JOB_LEADING_STOP = {"a", "an", "the", "as", "is", "am", "my", "sang", "ra", "cho", "con", "nghe", "hay", "lam", "la", "va"}
_JOB_POSITIVE = re.compile(
    r"(?:(?<!\w)làm|(?<!\w)là|nghề(?: nghiệp)?(?: của (?:mình|tôi))?(?: hiện tại)?(?: thì)?(?: vẫn)?(?: là)?|"
    r"chuyển(?: hẳn)? sang(?: làm)?|công việc(?: hiện tại)?(?: là)?|work as|job là)\s*(?:một\s+)?$"
)
_JOB_NEGATIVE_PRE = re.compile(r"không còn|không phải|không làm|chứ không|đừng|trước đây|(?<!\w)từng|(?<!\w)cũ(?!\w)|đùa|giả sử")
_JOB_NEGATIVE_POST = re.compile(r"chỉ là|đùa|(?<!\w)nữa|thông tin cũ|(?<!\w)cũ")
_JOB_FUTURE = re.compile(r"(?<!\w)(?:sẽ|muốn|định|tính|cân nhắc)(?!\w)")


def _profession_candidates(sentence: str) -> list[FactCandidate]:
    matches = []
    for m in _JOB_EN.finditer(sentence):
        words = m.group(1).split()
        while len(words) > 1 and words[0].casefold() in _JOB_LEADING_STOP:
            words.pop(0)
        title = " ".join(words)
        matches.append((m.end(1) - len(title), m.end(1), title))
    for m in _JOB_VI.finditer(sentence):
        matches.append((m.start(1), m.end(1), m.group(1)))
    matches.sort()
    lowered = _norm(sentence)
    out = []
    prev_end = 0
    for index, (start, end, title) in enumerate(matches):
        pre = _clause_before(sentence, start, prev_end)
        next_start = matches[index + 1][0] if index + 1 < len(matches) else None
        post = _clause_after(sentence, end, next_start)
        prev_end = end
        if _JOB_NEGATIVE_PRE.search(pre) or _JOB_NEGATIVE_POST.search(post):
            continue
        if not _JOB_POSITIVE.search(pre):
            continue
        conf, reason = 0.9, "job cue"
        if _JOB_FUTURE.search(pre) or _HEDGE.search(lowered):
            conf, reason = 0.4, "job cue + hedge/future"
        out.append(FactCandidate("profession", title, conf, reason))
    return out


# --- response style ---------------------------------------------------------
_STYLE_CONTEXT = re.compile(r"trả lời|giải thích|style|trình bày|văn phong|format")
_STYLE_PREF = re.compile(r"muốn|thích|hãy|(?<!\w)nên|ưu tiên|giữ|cần|nhớ")
_STYLE_TRAITS = [
    (re.compile(r"(\d+)\s*bullet"), None),
    (re.compile(r"bullet"), "bullet"),
    (re.compile(r"ngắn gọn|(?<!\w)gọn(?!\w)|(?<!\w)ngắn(?!\w)|lan man"), "ngắn gọn"),
    (re.compile(r"rõ ý"), "rõ ý"),
    (re.compile(r"có cấu trúc"), "có cấu trúc"),
    (re.compile(r"ví dụ"), "có ví dụ thực tế"),
    (re.compile(r"trade-?off"), "nhấn trade-off"),
]
_STYLE_NEGATION = re.compile(r"(?:không cần|đừng(?: dùng)?|bỏ|không dùng)\s+$")


def _style_candidates(sentence: str) -> list[FactCandidate]:
    text = _norm(sentence)
    if not (_STYLE_CONTEXT.search(text) and _STYLE_PREF.search(text)):
        return []
    traits: list[str] = []
    for pattern, label in _STYLE_TRAITS:
        match = pattern.search(text)
        if not match:
            continue
        trait = f"{match.group(1)} bullet" if label is None else label
        if label == "bullet" and any(t.endswith(" bullet") for t in traits):
            continue
        negated = bool(_STYLE_NEGATION.search(text[: match.start()][-20:])) and trait != "ngắn gọn"
        traits.append(("không " + trait) if negated else trait)
    if not traits:
        return []
    return [FactCandidate("response_style", "; ".join(traits), 0.85, "style preference")]


# --- interests / drink / food / pet ----------------------------------------
_TECH_WORDS = {
    "python", "ai", "ml", "mlops", "llm", "llms", "rag", "agent", "agents", "devops", "java", "javascript",
    "typescript", "golang", "rust", "sql", "kubernetes", "docker", "cloud", "nlp", "react", "pytorch",
    "tensorflow", "machine learning", "deep learning", "data science", "backend", "frontend", "c++",
}
_NON_INTEREST = re.compile(r"cách giải thích|cách trình bày|câu trả lời|ví dụ|style")
_INTEREST_CUE = re.compile(
    r"(?<!không )(?<!giải )(?<!yêu )(?<!ưa )(?:thích|quan tâm(?: nhiều)?(?: đến| tới)?|đam mê|đang học(?: thêm)?(?: về)?|tìm hiểu(?: về)?)\s+(.+)$"
)
_DRINK_WORDS = r"cà phê|cafe|coffee|trà|nước ép|nước cam|nước dừa|sinh tố|matcha|latte|bia|rượu|sữa|soda|cacao|ca cao"
_DRINK_START = re.compile(rf"^(?:{_DRINK_WORDS})", re.IGNORECASE)
_DRINK_EXPLICIT = re.compile(
    r"(?:đồ|thức) uống (?:yêu thích|ưa thích|ruột|quen thuộc)(?: của (?:mình|tôi|em))?(?: vẫn)? là\s+", re.IGNORECASE
)
_DRINK_HABIT = re.compile(rf"(?:mình|tôi|em)(?:\s+(?:vẫn|thường|hay|rất|cực))*\s+(?:uống|ghiền|nghiện)\s+(?=(?:{_DRINK_WORDS}))", re.IGNORECASE)
_FOOD_EXPLICIT = re.compile(
    r"món(?: ăn)? (?:yêu thích|ưa thích|ruột|khoái khẩu)(?: của (?:mình|tôi|em))?(?: vẫn)? là\s+", re.IGNORECASE
)
_FOOD_LIKE = re.compile(r"(?:mình|tôi|em)(?:\s+(?:vẫn|rất|cực))*\s+thích ăn\s+", re.IGNORECASE)
_FOOD_RUOT = re.compile(r"(?<!\w)ăn\s+(?=.*món (?:ruột|yêu thích|khoái khẩu))", re.IGNORECASE)
_PET = re.compile(r"(?<!không )nuôi\s+(?:một\s+|1\s+|hai\s+|2\s+)?(?:bé\s+|con\s+|chú\s+|em\s+|cô\s+)?", re.IGNORECASE)


def _split_items(text: str) -> list[str]:
    segment = re.split(r"[.;!?]", text, maxsplit=1)[0]
    return [item.strip(" ,") for item in re.split(r",|(?<!\w)và(?!\w)", segment) if item.strip(" ,")]


def _is_tech(item: str) -> bool:
    lowered = _norm(item)
    if _NON_INTEREST.search(lowered) or len(item.split()) > 4:
        return False
    words = re.findall(r"[\w+#.-]+", item)
    return any(w.casefold() in _TECH_WORDS for w in words) or any(phrase in lowered for phrase in _TECH_WORDS if " " in phrase) or any(
        w.isascii() and any(c.isupper() for c in w) for w in words
    )


def _preference_candidates(sentence: str) -> list[FactCandidate]:
    out: list[FactCandidate] = []
    lowered = _norm(sentence)
    cue = _INTEREST_CUE.search(sentence)
    if cue and not re.search(r"không\s+$", sentence[: cue.start()].casefold()):
        items = _split_items(cue.group(1))
        tech = [i for i in items if _is_tech(i)]
        if tech:
            out.append(FactCandidate("interests", "; ".join(tech), 0.8, "interest list"))
        for item in items:
            if _DRINK_START.match(item) and "thích ăn" not in lowered:
                out.append(FactCandidate("favorite_drink", _phrase(item), 0.75, "liked drink in list"))
    if m := _DRINK_EXPLICIT.search(sentence):
        out.append(FactCandidate("favorite_drink", _phrase(sentence[m.end():], 5), 0.95, "explicit drink"))
    elif m := _DRINK_HABIT.search(sentence):
        out.append(FactCandidate("favorite_drink", _phrase(sentence[m.end():]), 0.8, "drink habit"))
    if m := _FOOD_EXPLICIT.search(sentence):
        out.append(FactCandidate("favorite_food", _phrase(sentence[m.end():], 5), 0.95, "explicit food"))
    elif m := _FOOD_LIKE.search(sentence):
        out.append(FactCandidate("favorite_food", _phrase(sentence[m.end():]), 0.8, "likes to eat"))
    elif m := _FOOD_RUOT.search(sentence):
        out.append(FactCandidate("favorite_food", _phrase(sentence[m.end():]), 0.8, "eats + favourite"))
    if m := _PET.search(sentence):
        rest = sentence[m.end():]
        animal = _phrase(re.split(r"(?<!\w)tên(?!\w)", rest, maxsplit=1)[0], 3)
        named = re.search(r"(?<!\w)tên\s+", rest)
        pet_name = _capitalized_run(rest[named.end():], 2) if named else ""
        if animal:
            value = f"{animal} tên {pet_name}" if pet_name else animal
            out.append(FactCandidate("pet", value, 0.9, "pet cue"))
    return out


def extract_profile_candidates(message: str) -> list[FactCandidate]:
    """Trả mọi fact ứng viên kèm confidence (chưa lọc ngưỡng), theo thứ tự xuất hiện.

    - Bỏ câu hỏi.
    - Location/profession: đọc cue trước/sau từng địa danh/nghề trong cùng mệnh đề để
      phân biệt fact mới với giá trị cũ ("không còn ở X"), nơi đi họp, câu đùa.
    - Câu rào đón ("hình như", "có lẽ", "sẽ", "hôm nay") hạ confidence → bonus B1.
    """

    out: list[FactCandidate] = []
    for sentence in split_sentences(message or ""):
        if is_question(sentence):
            continue
        out += _name_candidates(sentence)
        out += _location_candidates(sentence)
        out += _profession_candidates(sentence)
        out += _style_candidates(sentence)
        out += _preference_candidates(sentence)
    return out


def select_updates(candidates: list[FactCandidate], threshold: float) -> dict[str, tuple[str, float]]:
    """Lọc theo ngưỡng confidence; field đơn trị lấy ứng viên cuối, field đa trị gộp lại."""

    selected: dict[str, tuple[str, float]] = {}
    for cand in candidates:
        if cand.confidence < threshold:
            continue
        if cand.field in selected and cand.field in MULTI_VALUE_FIELDS:
            old_value, old_conf = selected[cand.field]
            selected[cand.field] = (merge_fact_value(cand.field, old_value, cand.value), max(old_conf, cand.confidence))
        else:
            selected[cand.field] = (cand.value, cand.confidence)
    return selected


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển câu người dùng thành fact ổn định `{field: value}` (confidence ≥ ngưỡng mặc định)."""

    return {k: v for k, (v, _) in select_updates(extract_profile_candidates(message), DEFAULT_CONFIDENCE_THRESHOLD).items()}


# ---------------------------------------------------------------------------
# Trả lời offline từ fact (dùng chung cho Baseline và Advanced)
# ---------------------------------------------------------------------------

_FIELD_QUERIES = {
    "name": re.compile(r"(?<!\w)tên(?!\w)|là ai|về mình"),
    "location": re.compile(r"ở đâu|nơi ở|đang ở|còn ở|sống|địa chỉ"),
    "profession": re.compile(r"nghề|làm gì|công việc|(?<!\w)job"),
    "response_style": re.compile(r"style|kiểu trả lời|cách trả lời|trả lời như thế nào|văn phong"),
    "interests": re.compile(r"quan tâm|sở thích|thích gì|là ai"),
    "favorite_drink": re.compile(r"đồ uống|uống gì|thức uống"),
    "favorite_food": re.compile(r"món ăn|ăn gì|(?<!\w)món(?!\w)"),
    "pet": re.compile(r"nuôi|thú cưng|con gì|(?<!\w)pet"),
}
_RECALL_REQUEST = re.compile(r"nhắc lại (?:giúp|tên|style|cho)|hãy nhắc|tóm tắt (?:ngắn )?về mình|nhớ lại xem")


def is_recall_request(message: str) -> bool:
    text = _norm(message)
    return any(is_question(s) for s in split_sentences(message or "")) or bool(_RECALL_REQUEST.search(text))


def requested_fields(message: str) -> list[str]:
    text = _norm(message)
    return [key for key, pattern in _FIELD_QUERIES.items() if pattern.search(text)]


def facts_from_messages(messages: list[dict[str, str]], threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> dict[str, str]:
    """Fact suy ra từ lịch sử (theo thứ tự thời gian, fact sau ghi đè fact trước)."""

    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "user":
            continue
        for key, (value, _) in select_updates(extract_profile_candidates(message.get("content", "")), threshold).items():
            facts[key] = merge_fact_value(key, facts.get(key), value)
    return facts


def compose_answer(message: str, facts: dict[str, str]) -> str:
    """Câu trả lời xác định: liệt kê đúng giá trị hiện tại của các field được hỏi."""

    fields = requested_fields(message)
    if not fields:
        fields = [k for k in ("name", "profession") if k in facts]
        if not fields:
            return "Mình chưa có thông tin đã lưu để trả lời câu này."
    lines = []
    for key in fields:
        value = facts.get(key)
        lines.append(f"- {PROFILE_FIELDS[key]}: {value}" if value else f"- {PROFILE_FIELDS[key]}: mình chưa có thông tin.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CP1 — summary + compact memory
# ---------------------------------------------------------------------------

_SUMMARY_HEADER = re.compile(r"^\[Tóm tắt (\d+) tin nhắn cũ\]$")
_NOTE_CHARS = 56


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str], int]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    count = 0
    for line in (summary or "").splitlines():
        if m := _SUMMARY_HEADER.match(line):
            count = int(m.group(1))
        elif line.startswith("Fact: "):
            for pair in line[6:].split(" | "):
                if "=" in pair:
                    key, value = pair.split("=", 1)
                    facts[key.strip()] = value.strip()
        elif line.startswith("Ý chính: "):
            notes = [n for n in line[9:].split(" / ") if n]
    return facts, notes, count


def _note_for(content: str) -> str:
    for sentence in split_sentences(content):
        if is_question(sentence):
            continue
        sentence = sentence.replace(" / ", " - ").replace("|", "-")
        if len(sentence) <= _NOTE_CHARS:
            return sentence
        cut = sentence[:_NOTE_CHARS].rsplit(" ", 1)[0]
        return cut + "…"
    return ""


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Summary heuristic có cấu trúc, kế thừa summary trước.

    - Message role `summary` (summary cũ) được parse lại để giữ fact + ý chính.
    - Fact được trích bằng cùng extractor của User.md, nên correction mới ghi đè fact cũ.
    - Message không chứa fact được giữ thành một "ý chính" ngắn (cắt ~56 ký tự),
      tối đa `max_items` ý gần nhất.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    count = 0
    for message in messages:
        role, content = message.get("role", ""), message.get("content", "")
        if role == "summary":
            prior_facts, prior_notes, prior_count = _parse_summary(content)
            facts.update(prior_facts)
            notes += prior_notes
            count += prior_count
            continue
        count += 1
        if role != "user":
            continue
        updates = extract_profile_updates(content)
        for key, value in updates.items():
            facts[key] = merge_fact_value(key, facts.get(key), value)
        if not updates and (note := _note_for(content)):
            notes.append(note)
    lines = [f"[Tóm tắt {count} tin nhắn cũ]"]
    if facts:
        ordered = [k for k in PROFILE_FIELDS if k in facts]
        lines.append("Fact: " + " | ".join(f"{k}={facts[k].replace('|', '-')}" for k in ordered))
    if notes[-max_items:]:
        lines.append("Ý chính: " + " / ".join(notes[-max_items:]))
    return "\n".join(lines)


def summary_facts(summary: str) -> dict[str, str]:
    return _parse_summary(summary)[0]


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài.

    - Giữ nguyên `keep_messages` message gần nhất.
    - Khi tổng token (summary + messages) vượt `threshold_tokens` và có message cũ hơn phần
      recent, nén phần cũ (kèm summary trước) thành summary mới và tăng counter của thread.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return estimate_tokens(thread["summary"]) + sum(estimate_tokens(m["content"]) for m in thread["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        thread["messages"].append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if len(thread["messages"]) > keep and self.context_tokens(thread_id) > self.threshold_tokens:
            cut = len(thread["messages"]) - keep
            old, recent = thread["messages"][:cut], thread["messages"][cut:]
            prior = [{"role": "summary", "content": thread["summary"]}] if thread["summary"] else []
            thread["summary"] = summarize_messages(prior + old)
            thread["messages"] = recent
            thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id) or {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0

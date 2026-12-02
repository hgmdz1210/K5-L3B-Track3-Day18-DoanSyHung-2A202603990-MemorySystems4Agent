# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Đoàn Sỹ Hưng
- MSSV: 2A202603990
- Link repo và commit code đã chạy: https://github.com/hgmdz1210/K5-L3B-Track3-Day18-DoanSyHung-2A202603990-MemorySystems4Agent. Commit gốc trước khi làm bài là `fab9df1`; các log trong `lab/results/` được chạy từ code trong commit nộp bài (commit hash: `346a6568a0422d39e5322c3c88fa24bd5522316d`).
- Môi trường: Windows 11, Python 3.12.10, venv `.venv`, chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv 1.0.1, tabulate 0.9.0). Không dùng API key.
- Lệnh chạy (từ root):

```bash
python -m venv .venv && .venv/Scripts/python.exe -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py                 # FROZEN OK: 39/39
python lab/tools/test_lab.py lab/tests/autograder -q   # 27 passed
python lab/tools/test_lab.py lab/tests/student -q      # 16 passed
python lab/tools/test_lab.py -q                        # 63 passed
python lab/src/benchmark.py                            # 2 bảng CP4
python lab/src/benchmark.py --bonus                    # đối chứng B1/B2
python lab/src/benchmark.py --live                     # B3, cần .env có API key
```

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt.**

| Lớp | Nơi lưu | Vai trò | Code |
|---|---|---|---|
| Short-term | `CompactMemoryManager.state[user␟thread]["messages"]` (RAM) | `keep_messages` message gần nhất, giữ nguyên văn | [memory_store.py](../../lab/src/memory_store.py) `CompactMemoryManager.append/context` |
| Persistent | `state/profiles/<user>/User.md` (đĩa) | fact ổn định của user, đọc lại sau khi tạo instance mới | `UserProfileStore`, `upsert_facts`, `parse_profile/render_profile` |
| Compact | `state[...]["summary"]` (RAM, theo thread) | tóm tắt phần lịch sử cũ khi vượt ngưỡng | `summarize_messages` |

**Estimator** (`estimate_tokens`): chuẩn hóa NFC, `strip()`, rỗng → 0, còn lại `max(1, ceil(len/4))`. Hai agent và benchmark dùng chung hàm này (và `estimate_context_tokens` = tổng theo từng phần context), nên các cột token so được với nhau.

**Định dạng `User.md`.** Markdown đọc được bằng mắt, mỗi fact một dòng kèm metadata trong comment HTML:

```markdown
# User.md — dungct

<!-- memory-clock: 115 -->

## Hồ sơ ổn định
- Tên: DũngCT <!-- key=name conf=0.95 at=1 hits=1 -->
- Nơi ở hiện tại: Huế <!-- key=location conf=0.90 at=87 hits=3 -->
- Nghề nghiệp hiện tại: MLOps engineer <!-- key=profession conf=0.90 at=98 hits=2 -->
...
```

`memory-clock` là đồng hồ logic (số lượt user đã nói với Advanced), `at` là lượt fact được ghi/xác nhận gần nhất, `hits` là số lần xác nhận lại — dùng cho bonus decay. Nội dung tự do không theo schema được giữ ở mục `## Ghi chú khác` nên không mất khi ghi lại hồ sơ. Khi đưa vào prompt, `render_profile_view` bỏ metadata và chỉ giữ fact còn hiệu lực.

**Trích fact và correction** (`extract_profile_candidates` → `select_updates` → `extract_profile_updates`):

- Tách câu bằng `split_sentences`; bỏ câu hỏi (`?` hoặc đuôi "là gì/ở đâu/có … không").
- Mỗi field có một extractor riêng, trả `FactCandidate(field, value, confidence, reason)`.
- Với nơi ở và nghề, tôi không lấy "địa danh/nghề xuất hiện cuối cùng" mà đọc **mệnh đề quanh từng ứng viên**: phần đứng trước (từ dấu phẩy/ứng viên trước đó) và phần đứng sau (đến ứng viên kế tiếp).
  - Cue dương bám sát ngay trước ứng viên: "ở/sống ở/chuyển (hẳn) ra/nơi ở hiện tại là" cho nơi ở; "làm/là/nghề/chuyển sang" cho nghề.
  - Cue âm: "không còn/chứ không/lúc đầu/trước đó/từ X (sang)", "chỉ là nơi đi họp", "đùa", "đừng nói … nữa", "thông tin cũ".
  - Ví dụ: "giờ mình đang ở **Huế** chứ không còn ở Đà Nẵng" → chỉ Huế. "Hà Nội chỉ là nơi đi họp" → bỏ. "Product manager chỉ là câu đùa, nghề của mình vẫn là **backend engineer**" → chỉ backend engineer.
- Field đơn trị (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng): giá trị mới **thay** giá trị cũ, nên hồ sơ không giữ fact đã hết hiệu lực. Field đa trị (style, mối quan tâm): **gộp** có khử trùng (ví dụ "3 bullet" thay "bullet"; style có "không cần bullet" thì gỡ trait đó).
- Địa danh ngoài `KNOWN_LOCATIONS` vẫn bắt được bằng cụm viết hoa sau động từ cư trú (ví dụ "Quảng Ngãi", có test). Tên pet ("corgi tên Bơ") không bị nhầm thành tên user vì cue tên đòi chủ ngữ "mình/tôi tên".

**Tách user/thread.** Advanced dùng khóa `user␟thread` cho compact memory, Baseline dùng cùng cách cho session, nên hai user dùng chung `thread_id` vẫn không thấy lịch sử của nhau. Counter theo `thread_id` cộng trên mọi user của thread đó, đúng interface.

**Bảo vệ đường dẫn** (`path_for`): user ID phải khớp `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`, không chứa `..`, không là tên thiết bị Windows (`CON`, `NUL`…), nếu không thì `ValueError`. Sau đó kiểm tra lại `resolve().is_relative_to(root)`. Vì Windows không phân biệt hoa thường, ID có chữ hoa được thêm hậu tố hash (`Minh` → `minh-xxxxxxxx`), nên `Minh` và `minh` không bao giờ chung file. File được ghi bằng bytes UTF-8 để Windows không đổi `\n` thành `\r\n`, nhờ vậy `file_size` khớp đúng số byte.

**Compact** (`CompactMemoryManager.append`): nén khi số message > `keep_messages` **và** `tokens(summary) + Σ tokens(messages) > threshold`. Phần cũ cùng summary trước (đưa vào dưới dạng message role `summary`) được gom thành summary mới, rồi counter của đúng thread tăng 1. `summarize_messages` sinh:

```
[Tóm tắt 28 tin nhắn cũ]
Fact: name=DũngCT Stress | location=Đà Nẵng | profession=MLOps engineer | response_style=... | interests=...
Ý chính: Tin thứ ba là cảnh báo khí hậu của WMO công bố đầu… / ...
```

Dòng `Fact:` dùng cùng extractor với `User.md` và được parse lại ở lần nén sau, nên fact cũ không mất và correction mới vẫn ghi đè. "Ý chính" chỉ lấy từ message không chứa fact, cắt khoảng 56 ký tự, giữ 6 ý gần nhất, để tránh summary vô tình giữ fact cũ.

**Pipeline Advanced** (`AdvancedAgent._reply_offline`), theo đúng thứ tự CP3:

1. `_learn`: trích fact, lọc theo `confidence_threshold`, `upsert_facts` vào `User.md`.
2. Append message user vào compact memory.
3. `_estimate_prompt_context_tokens` = system + instructions + profile view + summary + recent (đã gồm message hiện tại đúng một lần).
4. `_offline_response`: hồ sơ là nguồn chính; fact từ summary/recent của thread chỉ lấp field còn trống. Câu trả lời liệt kê **giá trị hiện tại** của đúng các field được hỏi, không lặp lại từ khóa trong câu hỏi (nên câu "Nếu ai nhắc Huế, Hà Nội…" không bị lọt "Huế" vào câu trả lời).
5. Append câu trả lời của assistant, cộng `token_usage` (user + assistant) và `prompt_token_usage`.

**Baseline** không có `User.md` và summary. Prompt mỗi lượt gồm system cộng toàn bộ lịch sử thread. Câu trả lời recall chỉ dùng fact suy ra từ lịch sử của chính thread đó (cùng hàm `compose_answer`), nên phép so sánh chỉ khác ở lớp memory, không khác ở khả năng trả lời.

## Hai bảng benchmark CP4

Log: [lab/results/benchmark.txt](../../lab/results/benchmark.txt). Lần chạy thứ hai: [benchmark-run2.txt](../../lab/results/benchmark-run2.txt); `diff` hai file không có khác biệt. Cấu hình mặc định: `compact_threshold_tokens=600`, `compact_keep_messages=4`, `confidence_threshold=0.7`.

**Standard** (10 conversation · 101 lượt · 14 câu recall)

| Agent    | Agent tokens only   | Prompt tokens processed   | Cross-session recall   | Response quality   | Memory growth (bytes)   | Compactions   |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline | 2766                | 14470                     | 0.000                  | 1.00               | 0                       | 0             |
| Advanced | 2662                | 27199                     | 1.000                  | 5.00               | 847                     | 0             |

**Long-Context Stress** (1 conversation · 16 lượt · 3 câu recall)

| Agent    | Agent tokens only   | Prompt tokens processed   | Cross-session recall   | Response quality   | Memory growth (bytes)   | Compactions   |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline | 2639                | 22224                     | 0.000                  | 1.00               | 0                       | 0             |
| Advanced | 2720                | 9630                      | 1.000                  | 5.00               | 597                     | 8             |

**Công thức và phạm vi đo** (`benchmark.py`):

- **Recall** (`recall_points`): chuẩn hóa NFC + `casefold()` cho cả câu trả lời và chuỗi kỳ vọng. Có đủ mọi chuỗi = 1, có một phần = 0.5, không có chuỗi nào hoặc expected rỗng = 0. Recall của suite là trung bình theo câu hỏi.
- **Quality 0–5** (`heuristic_quality`) = `3 × coverage + 1 × concise + 1 × decisive`, với:
  - `coverage` = tỉ lệ chuỗi kỳ vọng xuất hiện (liên tục, mịn hơn recall);
  - `concise` = 1 nếu `0 < tokens ≤ 80`;
  - `decisive` = 1 nếu không có cụm "chưa có thông tin/không biết";
  - câu trả lời rỗng = 0.

  Đây là heuristic chuỗi, **không** phải đánh giá ngữ nghĩa của model thật. Nó không phạt việc liệt kê thêm fact cũ; phần đó do test correction kiểm tra riêng.
- **Agent tokens only**: Σ (user + assistant) của mọi lượt train và recall, mỗi message đếm một lần.
- **Prompt tokens processed**: Σ context thực sự dùng ở mỗi lượt (xem pipeline ở trên).
- **Memory growth**: Σ kích thước `User.md` của các user trong suite, sau trừ trước. Baseline = 0.
- **Compactions**: Σ trên mọi training thread và recall thread.

**Giao thức** (`_evaluate`, `_run_suite`):

- Mỗi suite và mỗi agent dùng agent mới cùng một `TemporaryDirectory` mới (thông qua `dataclasses.replace(config, state_dir=...)`). State tự dọn sau khi chạy, nên lần chạy sau luôn bắt đầu sạch. Thư mục `state/` thật không bị dùng hay xóa.
- Các conversation chạy theo thứ tự trong file. Mỗi conversation có một training thread riêng; ngay sau đó, mỗi câu recall được hỏi trong một thread mới riêng.
- Agent chỉ nhận `question`; `expected_contains` chỉ đi vào hàm chấm. Test spy của autograder (`test_benchmark_protocol_uses_fresh_recall_and_counts_all_threads`) xác nhận điều này.

## Phân tích và test CP5

**Recall qua instance mới.** Baseline có recall 0 ở cả hai suite: thread recall mới nên lịch sử rỗng, và nó trả "mình chưa có thông tin". Advanced đạt 1.000 vì mọi câu trả lời đọc từ `User.md` trên đĩa. Test `test_advanced_recalls_after_instance_restart` và test cá nhân `test_cross_session_recall` tạo lại instance từ cùng `state_dir` để chứng minh fact không chỉ nằm trong RAM. Các câu trả lời correction đều chỉ có giá trị mới: Huế (không có Đà Nẵng) ở Standard, Đà Nẵng (không có Huế/Hà Nội) ở Stress, MLOps engineer (không có backend/product manager).

**Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard: 27199 so với 14470, +88%).** Mỗi lượt Advanced mang thêm một phần cố định: system + instructions (khoảng 58 token) và profile view (khoảng 60 token khi hồ sơ đầy). Câu trả lời "Đã lưu vào hồ sơ: …" cũng dài hơn "Đã ghi nhận". Các thread Standard chỉ khoảng 10 lượt câu ngắn, chưa chạm ngưỡng 600 nên **0 compaction**: Advanced chưa được lợi gì từ nén mà vẫn phải trả phần cố định. Ở conv-01, prompt từng lượt của Advanced là 74→340, còn Baseline 31→209. Hai đường này chỉ giao nhau khi lịch sử Baseline vượt khoảng 120 token chi phí cố định cộng ngưỡng compact. Ở hội thoại ngắn, Baseline rẻ hơn nhưng không nhớ qua phiên.

**Compact ở thread dài (Stress: 22224 → 9630, −57%).** Prompt từng lượt của Baseline tăng tuyến tính (210, 369, … 2496), nên tổng tăng bậc hai theo số lượt. Advanced dao động trong khoảng 466–709 vì sau 8 lần compact chỉ còn summary cộng 4 recent. Recall vẫn 1.000 vì fact nằm trong `User.md` và dòng `Fact:` của summary, không phụ thuộc phần lịch sử đã bị nén. *Token hội thoại* (2639 so với 2720) gần như bằng nhau ở cả hai agent: compact không làm người dùng nói ít đi mà chỉ giảm lượng context bị **xử lý lặp lại**.

**Memory growth.** `User.md` tăng 847 byte sau 101 lượt (8 fact cùng metadata) và 597 byte ở stress. Hồ sơ tăng theo số *field*, không theo số lượt, vì field đơn trị bị thay thế. Danh sách `interests` có giới hạn 8 mục. Rủi ro còn lại: style là field đa trị nên chỉ tăng thêm (6 trait sau Standard). Nếu người dùng đổi ý mà không nói rõ "không cần X", trait cũ vẫn ở lại.

**Rủi ro fact sai và summary mất thông tin.**

- Extractor là heuristic theo cue tiếng Việt. Một câu như "Mình ở Đà Lạt cả tuần" (không có từ chỉ tạm thời trong danh sách) vẫn sẽ ghi đè nơi ở. Câu phủ định viết khác mẫu cũng có thể lọt.
- Summary chỉ giữ 6 "ý chính" gần nhất. Trong stress, summary cuối không còn ý về Artemis III và X-59 (xem dump ở phần test), dù dòng `Fact:` vẫn đúng. Một LLM thật đọc summary này sẽ mất hai chủ đề đầu.
- Ý chính được cắt khoảng 56 ký tự nên mất chi tiết số liệu.
- Recall so khớp chuỗi: một câu trả lời liệt kê cả nơi cũ và nơi mới vẫn đạt 1. Vì vậy test correction của tôi kiểm tra thêm `not in` cho giá trị cũ.

**Bốn test cá nhân** ([test_agents.py](../../lab/tests/student/test_agents.py), log [pytest-student.txt](../../lab/results/pytest-student.txt)):

1. `test_user_markdown_read_write_edit`: user chưa có file trả `""`/0 byte. Edit chỉ thay lần đầu (`"Cần Thơ, Cần Thơ"` → `"Vinh, Cần Thơ"`); chuỗi không có thì trả False và nội dung giữ nguyên. Size khớp số byte UTF-8. `Minh`/`minh` không chung file. `../x`, `a/b`, `..`, `""`, `CON` đều bị `ValueError`.
2. `test_compact_trigger`: sau ít nhất 2 lần compact, recent giữ đúng 2 message cuối theo thứ tự. Summary vẫn chứa tên và nơi ở nói ở message **đầu tiên**, và ngắn hơn phần lịch sử bị thay. Thread khác có counter 0 và state rỗng.
3. `test_cross_session_recall` (ca ngoài dataset: Quốc Bảo/Quy Nhơn → Hải Phòng, Đà Lạt là nơi du lịch): Baseline nhớ trong thread cũ, quên ở thread mới. Advanced sau restart trả đúng Hải Phòng + QA engineer, không có Quy Nhơn/Đà Lạt. User khác không thấy hồ sơ.
4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài; Advanced có compaction và prompt < ½ Baseline. Sau compact vẫn trả lời được tên đã nói ở lượt 1.

Test thêm ([test_bonus.py](../../lab/tests/student/test_bonus.py)): địa danh ngoài danh sách, nghề tiếng Việt ("giáo viên"), tên pet không thành tên user, câu hỏi chứa địa danh không ghi đè, cùng các test bonus.

**Kiểm tra test có bắt lỗi (mutation test).** Tôi chạy 4 test cá nhân trên 5 biến thể sai, bằng một plugin pytest monkeypatch trong thư mục tạm, không sửa code thật:

| Biến thể sai | Kết quả |
|---|---|
| Baseline dùng chung lịch sử mọi thread | 1 failed |
| Advanced không đọc hồ sơ | 1 failed |
| Compact làm mất summary cũ | 1 failed |
| `edit_text` thay mọi lần xuất hiện | 1 failed |
| Không compact | 2 failed |

**Lỗi đã tìm và sửa.** Khi in các fact trích được trên từng lượt của dataset, tôi thấy conv-06 "…giờ chuyển sang MLOps engineer" và conv-09 "mình làm MLOps engineer chứ không còn là backend engineer nữa" **không trích được nghề nào**. Có hai nguyên nhân:

1. Regex chức danh cho phép 2 từ ASCII đứng trước, nên bắt luôn chữ "sang" ("sang MLOps engineer"), làm cue "chuyển sang" bị đẩy ra ngoài.
2. Mệnh đề phía sau MLOps kéo dài tới "…backend engineer nữa", nên chữ "nữa" bị hiểu là phủ định MLOps.

Cách sửa: thêm danh sách từ ASCII không phải bổ ngữ nghề (`sang`, `ra`, `cho`…), và cắt mệnh đề phía sau tại ứng viên kế tiếp. Kiểm lại: hai câu trên giờ cho `profession=MLOps engineer`, và câu "đừng nói backend engineer nữa" vẫn không cho gì.

Các lỗi khác tìm cùng cách:

- `định` trong danh sách từ rào đón khớp nhầm với "định cư";
- `cũ` khớp nhầm bên trong "cũng";
- `thích` khớp bên trong "giải thích"/"yêu thích";
- regex món ăn non-greedy chỉ bắt được "mì".

Tất cả đã sửa và có ca kiểm trong test hoặc bảng trích fact.

## Bonus và tự đánh giá

**B1 — Confidence threshold có tác dụng** (log [bonus-b1-b2.txt](../../lab/results/bonus-b1-b2.txt), test `test_confidence_threshold_before_after`, `test_hedged_statements_get_low_confidence`, `test_threshold_does_not_block_confident_correction`).

Mỗi ứng viên fact có confidence:

- cue rõ: 0.85–0.95;
- "làm việc ở": 0.75;
- câu rào đón ("hình như/có lẽ/sẽ/định/chưa chắc"): 0.4;
- câu tạm thời ("hôm nay/tối nay/cuối tuần"): 0.45.

Agent chỉ ghi fact có confidence ≥ `config.confidence_threshold`. Đối chứng trên suite ngoài dataset (Cần Thơ/data analyst, sau đó "hình như sẽ ra Hà Nội", "có lẽ sẽ làm product manager", "hôm nay làm việc ở Đà Lạt", rồi một correction thật sang Hải Phòng):

| threshold | recall | stale-fact rate | standard recall |
|---|---|---|---|
| 0.00 (trước) | 0.500 | 0.50 — trả "Đà Lạt", "product manager" | 1.000 |
| 0.70 (sau) | 1.000 | 0.00 | 1.000 |

Ngưỡng không chặn correction thật ("đã chuyển hẳn ra Hải Phòng" vẫn được ghi) và không làm giảm recall của Standard. Rủi ro: một fact thật nhưng nói kiểu rào đón ("chắc là mình sẽ ở Huế lâu dài") sẽ không được lưu.

**B2 — Memory decay có kiểm soát** (test `test_decay_*`, `test_reconfirmation_refreshes_decayed_fact`).

- Công thức: `strength = confidence × 0.5^(tuổi / (half_life × hits))`, với tuổi tính bằng số lượt của user từ lần xác nhận gần nhất (đồng hồ logic, xác định, không phụ thuộc giờ máy).
- Fact có `strength < 0.35` bị ẩn khỏi prompt và câu trả lời nhưng **vẫn nằm trên đĩa**. Người dùng nhắc lại thì fact sống lại (`at` và `hits` được cập nhật).
- `name` được pin, không decay. Mặc định tắt; bật bằng `agent.decay_half_life` hoặc env `PROFILE_DECAY_HALF_LIFE`.

| half-life | decay-suite recall | standard recall | stress recall |
|---|---|---|---|
| tắt | 1.000 | 1.000 | 1.000 |
| 50 lượt | 1.000 | 0.964 | 1.000 |
| 3 lượt | 0.750 | 0.607 | 1.000 |

Tác động lên recall: decay làm **quên cả fact còn đúng**. Ví dụ ở Standard với half-life 50, thú cưng nói ở conv-04 và không được nhắc lại cho tới conv-10 đã bị ẩn. Với half-life 3, nơi ở/nghề Vũng Tàu bị ẩn sau 12 lượt không liên quan, dù người dùng chưa từng đổi. Stress không bị ảnh hưởng vì fact được nhắc lại liên tục. Kết luận: decay chỉ nên dùng cho field dễ thay đổi, với half-life đủ dài. Fact đúng nhưng ít được nhắc là nạn nhân chính, nên tôi chọn decay "mềm" (ẩn, không xóa).

**B3 — Live mode** (đã chạy với OpenAI `gpt-4o-mini`, log [bonus-b3-live.txt](../../lab/results/bonus-b3-live.txt)).

- Code: cả hai agent build model bằng `build_chat_model(self.config.model)` khi `config.live_mode` và không `force_offline`.
- Advanced giữ nguyên pipeline memory: User.md, summary và recent được đưa vào system/human/ai messages. Prompt tokens lấy từ `usage_metadata` của provider nếu có.
- Lỗi mạng/quota thì trả lời offline trong cùng lượt và không ghi trùng state.
- Test bằng fake chat model, không gọi mạng: `test_live_path_injects_profile_and_uses_provider_usage`, `test_live_failure_falls_back_without_duplicating_state`.
- `python lab/src/benchmark.py --live` in bảng offline/live cạnh nhau và chỉ in provider/model, không in key.
- Cách chạy: copy `lab/config/env.example` thành `.env` (không commit), đặt `LAB_FORCE_OFFLINE=0`, `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini` và key, cài `requirements-live.txt`, rồi chạy `python lab/src/benchmark.py --live`. Log đã được kiểm tra: không chứa key, chỉ in provider/model.

**So sánh offline/live** (cùng dataset, cùng giao thức, mỗi agent một state tạm mới):

| Suite | Agent | Recall offline → live | Quality offline → live | Prompt tokens offline → live* | Compactions offline → live | Thời gian live |
|---|---|---|---|---|---|---|
| Standard | Baseline | 0.000 → 0.071 | 1.00 → 1.77 | 14470 → 46200 | 0 → 0 | 470.5 s (cả 2 agent) |
| Standard | Advanced | 1.000 → 0.964 | 5.00 → 4.95 | 27199 → 62788 | 0 → 39 | |
| Stress | Baseline | 0.000 → 0.000 | 1.00 → 2.00 | 22224 → 48791 | 0 → 0 | 132.8 s (cả 2 agent) |
| Stress | Advanced | 1.000 → 1.000 | 5.00 → 5.00 | 9630 → 15739 | 8 → 28 | |

\* Prompt tokens ở live lấy từ `usage_metadata` (tokenizer thật của provider, gồm cả định dạng message), nên không cùng thang với estimator `len/4` ở offline. Chỉ nên so sánh tương đối giữa hai agent trong cùng một chế độ.

**Nhận xét:**

- **Kết luận chính giữ nguyên ở live.** Advanced vẫn nhớ qua phiên (recall 0.964 và 1.000), còn Baseline gần như không (0.071 và 0). Ở Stress, Advanced vẫn giảm prompt khoảng 68% so với Baseline (15739 so với 48791), mức giảm còn lớn hơn offline (−57%).
- **Model thật trả lời dài hơn** offline: Agent tokens tăng khoảng 2–5 lần. Câu trả lời dài làm thread nhanh vượt ngưỡng 600, nên compaction tăng (Standard 0 → 39, Stress 8 → 28). Hệ quả là ở live, Advanced bắt đầu cần compact ngay cả trên hội thoại ngắn.
- **Baseline live bịa thông tin.** Ở Stress, Baseline trả lời "có thể bạn đang sống ở Hà Nội và làm nghề product manager", tức là đúng những giá trị nhiễu đã xuất hiện trong câu hỏi. Lỗi này nguy hiểm hơn việc nói "không biết" như ở offline. Quality của Baseline tăng ở live (1.00 → 1.77/2.00) chỉ vì heuristic không có cụm "chưa có thông tin" chứ không phải vì trả lời đúng. Đây là một giới hạn của công thức quality.
- **Advanced live nhắc lại giá trị cũ.** Có câu trả lời ghi "Huế và Hà Nội không phải là nơi ở của bạn". Ý nghĩa vẫn đúng nhưng câu trả lời chứa chuỗi giá trị cũ. Đây là ví dụ thật cho rủi ro mà đề nêu: so khớp chuỗi một mình không đủ, một bộ chấm kiểu "không được chứa giá trị cũ" sẽ đánh trượt câu này.
- **Kết quả không còn xác định.** Recall của Advanced trên Standard giảm từ 1.000 xuống 0.964, tức có một câu chỉ đạt 0.5 điểm vì model diễn đạt lại thay vì giữ đúng chuỗi. Chạy lại có thể ra số khác, trong khi offline lặp lại byte-identical.

**Chi phí và rủi ro:**

- Lần chạy này dùng khoảng 174k input token theo `usage_metadata` (46200 + 62788 + 48791 + 15739), cộng output token, với khoảng 270 lần gọi tuần tự trong khoảng 10 phút. Chi phí thực tế xem trên trang billing của provider; tôi không tự ước tính hóa đơn.
- Dữ liệu hồ sơ được gửi tới provider bên ngoài, nên chỉ dùng dữ liệu giả như dataset của lab.
- Cần giữ key ngoài Git: `.env` đã nằm trong `.gitignore`, và log đã được rà để không có secret.
- Người chấm không cần API key: core và mọi test chạy offline. Live chỉ là phần mở rộng.

**Tự chấm** (TA quyết định điểm cuối):

| Mã | Tự chấm | Ghi chú |
|---|---:|---|
| C1 | 5/5 | estimator NFC, ổn định |
| C2 | 10/10 | CRUD, edit một lần, chặn path, hoa/thường |
| C3 | 15/15 | giữ recent, summary kế thừa, counter theo thread, stress −57% prompt |
| C4 | 10/10 | quên thread mới, không có User.md |
| C5 | 15/15 | restart instance, prompt gồm profile + summary + recent |
| C6 | 10/10 | correction/nhiễu/câu hỏi/tách user |
| C7 | 10/10 | công thức ở trên |
| C8 | 10/10 | state tạm, recall thread mới, 2 lần chạy giống nhau |
| C9 | 5/5 | 4 test có assertion và đã qua mutation test |
| C10 | 10/10 | báo cáo này + log |
| **Bắt buộc** | **100/100** | |
| B1 | +3 | có đối chứng trước/sau |
| B2 | +3 | test xác định + phân tích quên fact đúng |
| B3 | +4 | code dùng provider config, log live đã bỏ secret, so sánh offline/live, nêu chi phí/rủi ro |
| **Bonus** | **10/10** | |

Phần còn thiếu: live mới chạy một lần (chưa đo độ dao động giữa các lần chạy live); extractor vẫn là heuristic theo cue, chưa có đánh giá ngữ nghĩa.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI:** Claude Code được dùng để đọc đề, lên kế hoạch, code nháp trong `lab/src/`, test cá nhân/bonus. Tôi kiểm chứng bằng cách chạy autograder, test cá nhân, benchmark hai lần, mutation test, và đọc trực tiếp `User.md`, summary và từng câu trả lời recall (đã đối chiếu không còn giá trị cũ). Tôi đã đọc lại code để có thể giải thích từng quyết định ở trên.
- **Nguồn:** tài liệu trong repo (`docs/contracts.md`, `docs/student_guide.md`, `docs/CHECKPOINTS.md`, `docs/RUBRIC.md`); helper `vi_text.py`, `model_provider.py` cho sẵn.
- **Khó khăn:**
  - Phân biệt fact hiện tại với giá trị cũ hoặc nhiễu trong cùng một câu tiếng Việt. Cách giải: đọc cue theo mệnh đề quanh từng ứng viên thay vì lấy giá trị cuối.
  - Cân bằng summary đủ ngắn để giảm prompt nhưng vẫn giữ fact. Cách giải: tách dòng `Fact:` có cấu trúc, kế thừa qua các lần nén, khỏi phần "ý chính" bị cắt ngắn.
  - Chấp nhận Advanced tốn hơn ở hội thoại ngắn: chi phí cố định của profile là cái giá của khả năng nhớ qua phiên.

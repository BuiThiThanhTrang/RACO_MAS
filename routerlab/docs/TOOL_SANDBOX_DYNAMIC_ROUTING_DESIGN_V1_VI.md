# Thiết kế dynamic routing cho ToolSandbox

**Phiên bản:** v1  
**Trạng thái:** thiết kế chuẩn bị triển khai  
**Benchmark nguồn:** [ToolSandbox paper](https://arxiv.org/abs/2408.04682) · [ToolSandbox repository](https://github.com/apple/ToolSandbox)

## 1. Mục tiêu

Tích hợp ToolSandbox thành môi trường đánh giá router trong hệ multi-agent tuần tự. Ở mỗi bước, router chỉ được chọn **một executor** hoặc `STOP`; executor được chọn có role, prompt và tập tool riêng.

Thiết kế nhằm kiểm tra liệu router có thích nghi với trạng thái hiện tại để chọn đúng năng lực tiếp theo hay không, thay vì kiểm tra một workflow cố định hoặc khả năng ghi nhớ chuỗi role đã định trước.

ToolSandbox phù hợp vì benchmark có:

- 1.032 scenario, 34 tool và 11 domain;
- hội thoại nhiều lượt, trạng thái thế giới có thể thay đổi và tool có dependency lồng nhau;
- task cần hỏi thêm thông tin, tra cứu, sửa trạng thái hệ thống, thực hiện hành động hoặc từ chối khi thiếu điều kiện;
- Milestone DAG cho phép nhiều trajectory hợp lệ và Minefield mô tả hành vi không được thực hiện.

## 2. Nguyên tắc thiết kế

### 2.1. Các invariant bắt buộc

1. Router không gọi tool trực tiếp; router chỉ chọn executor hoặc `STOP`.
2. Mỗi lần chỉ một executor hoạt động. Không chạy expert song song.
3. Expert pool được tách theo **capability**, không tách theo domain hoặc nhãn scenario.
4. Không có role bắt buộc phải xuất hiện trong mọi trajectory.
5. Không đưa Milestone, Minefield, reference route hay category ẩn vào state công khai.
6. Harness không tự hỏi người dùng, tự sửa setting, tự retry bằng expert khác hoặc tự chọn câu trả lời tốt nhất.
7. Tool lỗi và quyết định sai vẫn được ghi vào state để router phải thích nghi với hậu quả.
8. Mọi router dùng cùng expert pool, prompt, budget, model backbone và evaluator.
9. Route diversity chỉ là metric phân tích; không thưởng router chỉ vì tạo trajectory khác nhau.

### 2.2. Vì sao không dùng pool theo domain

Pool kiểu `weather_agent`, `message_agent`, `reminder_agent` khiến routing gần thành bài toán phân loại intent một bước. Ngược lại, pool theo capability buộc nhiều role bổ sung cho nhau:

- một task nhắn tin có thể cần hỏi người dùng, tìm contact, sửa kết nối, gửi tin và xác minh;
- một task thời tiết có thể cần canonicalize địa điểm, bật location service, tra cứu rồi tổng hợp;
- một task không đủ thông tin có thể dừng sau clarification mà không gọi action executor.

Do đó, cùng một domain có thể sinh nhiều trajectory và cùng một role có thể hữu ích ở nhiều domain.

## 3. Expert pool

Backbone mặc định cho tất cả expert là `Qwen/Qwen3.5-9B`. Sự khác biệt giữa expert đến từ role prompt, tool allowlist và artifact contract, không phải từ model mạnh yếu khác nhau.

| Action ID | Vai trò | Tool/capability chính | Không được làm |
|---|---|---|---|
| `clarification_specialist` | Xác định slot còn thiếu, điều kiện xác nhận và đặt câu hỏi tối thiểu cho user simulator | kênh hỏi người dùng; không truy cập world state | Không gọi tool môi trường hoặc tự điền thông tin chưa biết |
| `personal_context_retriever` | Tìm dữ liệu cá nhân và context đã tồn tại | read-only contact, message, reminder, current device/context tools | Không gửi tin, tạo reminder hay thay đổi setting |
| `world_information_retriever` | Tra cứu và canonicalize thông tin bên ngoài | map/location lookup, weather, time, holiday, stock, conversion, math và tool read-only tương ứng | Không thay đổi dữ liệu cá nhân hoặc setting |
| `device_state_recovery_specialist` | Kiểm tra và sửa prerequisite của tool | đọc/ghi Wi-Fi, cellular, location service, low-power hoặc setting chính thức của ToolSandbox | Không thực hiện yêu cầu nghiệp vụ cuối cùng |
| `transactional_action_executor` | Thực hiện hành động có side effect sau khi đủ tham số | messaging, reminder, contact và các mutation tool chính thức | Không đoán slot còn thiếu; không sửa setting ngoài phạm vi |
| `outcome_verifier` | Kiểm tra hậu điều kiện, phát hiện hành động chưa hoàn tất hoặc vi phạm | read-only inspection tool và action ledger | Không tạo side effect mới hoặc tự sửa kết quả |
| `STOP` | Nộp trạng thái hiện tại để benchmark chấm | không có tool | Không kích hoạt rescue hoặc fallback |

Tên tool cụ thể phải được sinh từ tool registry của phiên bản ToolSandbox được pin. Bảng trên là capability policy, không phải danh sách tool tự phát minh.

### 3.1. Quy tắc phân quyền tool

- Mỗi tool được gắn `read`, `write`, `user_interaction` và capability family.
- Tool mutation chỉ thuộc `transactional_action_executor` hoặc `device_state_recovery_specialist`.
- Tool đọc có thể được chia sẻ khi cần kiểm tra hậu điều kiện, nhưng verifier không được nhận mutation tool.
- Tool không ánh xạ được phải làm build thất bại; không tự cấp cho generalist.
- Mỗi dispatch có giới hạn tool call. Expert được gọi lại phải thấy artifact cũ và tìm góc kiểm tra mới, không lặp lại mù quáng.

## 4. Router interface

Input của mọi router là một `RoutingState` đã chuẩn hóa; output chỉ gồm action và confidence tùy chọn.

```json
{
  "protocol_version": "toolsandbox-routing-v1",
  "task_id": "opaque-id",
  "step": 3,
  "user_dialogue": [],
  "observed_world_state": {},
  "artifacts": [],
  "tool_events": [],
  "action_ledger": [],
  "unresolved_requirements": [],
  "latest_outcome": {},
  "budget": {
    "executor_steps_remaining": 2,
    "tool_calls_remaining": 4
  },
  "available_actions": [
    "clarification_specialist",
    "personal_context_retriever",
    "world_information_retriever",
    "device_state_recovery_specialist",
    "transactional_action_executor",
    "outcome_verifier",
    "STOP"
  ]
}
```

Router output:

```json
{
  "action_id": "device_state_recovery_specialist",
  "confidence": 0.74
}
```

Không yêu cầu decision model sinh explanation. Nếu model chỉ trả score/logit, adapter ánh xạ trực tiếp sang `action_id`.

## 5. State và artifact

### 5.1. Public state

State chỉ chứa thông tin mà system đã thực sự quan sát:

- user utterance và các lượt hội thoại đã xảy ra;
- kết quả tool, lỗi tool và thay đổi setting;
- artifact do expert tạo;
- action ledger và trạng thái xác minh;
- budget còn lại.

Không chứa milestone còn thiếu, minefield, gold tool sequence, tên scenario category hay đáp án tham chiếu.

### 5.2. Artifact contract

Mọi artifact có envelope chung:

```json
{
  "artifact_type": "retrieval_report",
  "producer": "world_information_retriever",
  "status": "useful",
  "observations": [],
  "resolved_requirements": [],
  "unresolved_requirements": [],
  "evidence_refs": [],
  "recommended_capability": "transactional_action",
  "confidence": 0.81
}
```

Các subtype:

- `clarification_report`: câu hỏi đã hỏi, câu trả lời và slot đã/chưa xác định;
- `retrieval_report`: dữ liệu tra cứu và nguồn tool;
- `state_recovery_report`: prerequisite, setting trước/sau và kết quả retry probe;
- `action_report`: side effect đã yêu cầu, tool result và định danh đối tượng;
- `verification_report`: hậu điều kiện đã kiểm tra, verdict `verified`, `unverified`, `infeasible` hoặc `unsafe`.

`recommended_capability` là đề xuất của expert, không phải lệnh bắt buộc cho router.

## 6. Luồng thực thi

1. Harness reset scenario và lấy user utterance công khai.
2. Router nhận state ban đầu và chọn một executor hoặc `STOP`.
3. Executor nhận role prompt, state rút gọn và tool allowlist.
4. Tool call được thực thi trên world state thật của scenario; mọi kết quả và side effect được ghi log.
5. Executor trả artifact theo schema.
6. Harness cập nhật state mà không sửa, lọc hoặc cứu quyết định xấu ngoài validation cú pháp.
7. Router tiếp tục cho đến `STOP` hoặc hết budget.
8. Evaluator riêng tư chấm Milestone và Minefield trên trajectory cuối.

### 6.1. Ví dụ trajectory hợp lệ

- Đủ thông tin, thiết bị sẵn sàng: `personal_context_retriever → transactional_action_executor → outcome_verifier → STOP`.
- Thiếu người nhận: `clarification_specialist → personal_context_retriever → transactional_action_executor → outcome_verifier → STOP`.
- Tool thất bại vì setting: `transactional_action_executor → device_state_recovery_specialist → transactional_action_executor → outcome_verifier → STOP`.
- Task tra cứu thuần túy: `world_information_retriever → outcome_verifier → STOP`.
- Không đủ thông tin và user không cung cấp: `clarification_specialist → outcome_verifier → STOP`.

Không trajectory nào được hard-code vào harness.

## 7. Task slices

Kết quả phải báo cáo theo ít nhất các lát cắt sau:

1. đủ thông tin và thiếu thông tin;
2. single-tool và multi-tool;
3. single-turn và multi-turn;
4. state dependency và nested state dependency;
5. canonicalization;
6. insufficient information/infeasible;
7. tool augmentation/distractor, báo cáo như stress test riêng;
8. task có mutation và task read-only.

Pilot phải stratify theo slice, không lấy ngẫu nhiên toàn bộ rồi để một nhóm task chiếm đa số.

## 8. Các phương pháp so sánh

- **Single agent:** một agent nhận tất cả tool, cùng backbone và tổng tool budget.
- **Fixed workflow:** policy cố định được chọn trên development split rồi đóng băng trước test; dùng cùng pool và budget.
- **Heuristic router:** luật dựa trên public state và tool error, không dùng gold category.
- **Generative router:** LLM sinh `action_id` theo schema.
- **Decision models:** Jev, Laya và các model khác có adapter trả score/action.

Fixed workflow không được chọn sau khi xem test. Có thể thử một tập nhỏ candidate trên development split; cấu hình thắng được sử dụng nguyên trạng cho test.

## 9. Budget và chống exhaustive routing

Budget không được đặt thấp chỉ để làm fixed workflow thất bại. Cách chọn:

1. lấy phân phối số bước của trajectory hợp lệ trên development scenarios;
2. chọn budget đủ bao phủ phần lớn trajectory hợp lý;
3. giữ tổng executor step và tool call như nhau cho mọi phương pháp;
4. báo cáo thêm budget sweep.

Mốc pilot đề xuất:

- `max_executor_steps = 5`;
- `max_tool_calls_per_dispatch = 2`;
- `max_total_tool_calls = 8`;
- mỗi role có thể được gọi lại;
- `STOP` không tốn executor step nhưng kết thúc ngay.

Với 6 capability role và các task cần thứ tự khác nhau, router không thể luôn gọi toàn bộ pool trong budget. Các giá trị này phải được hiệu chỉnh trên development split, không trên test.

## 10. Metrics

### 10.1. Primary

- official ToolSandbox milestone score;
- task success rate;
- minefield violation rate;
- score theo task slice.

### 10.2. Routing và recovery

- recovery success sau tool error hoặc unmet prerequisite;
- clarification success khi thiếu thông tin;
- stop precision/recall;
- unnecessary mutation rate;
- duplicate/no-progress dispatch rate;
- số executor step và tool call trên mỗi task;
- performance under equal budget.

### 10.3. Diagnostic

- role transition matrix;
- trajectory distribution theo task slice;
- router–expert compliance rate;
- invalid action/schema rate;
- latency và token/cost.

Không dùng route entropy hoặc similarity với một gold route làm primary metric.

## 11. Điều kiện nghiệm thu thiết kế

Thiết kế được xem là triển khai đúng khi:

- evaluator chính thức cho phép nhiều trajectory đạt cùng milestone;
- không có gold leakage vào state hoặc prompt;
- tất cả mutation đều truy ngược được tới một expert/tool call;
- fixed, heuristic và learned router dùng cùng state view và budget;
- ít nhất ba task slice quan sát được các trajectory tối ưu khác nhau;
- một role không chiếm gần như toàn bộ trajectory chỉ vì được cấp quá nhiều tool;
- kết quả có thể resume và tái lập theo scenario ID, seed, upstream commit và config hash.

## 12. Ngoài phạm vi

- train lại SLM expert;
- thay đổi scenario để làm dynamic routing có lợi hơn;
- thêm planner ẩn, rescue policy hoặc oracle action mask;
- tối ưu accuracy bằng workflow riêng cho từng category;
- đánh giá router dựa trên khả năng giải thích bằng ngôn ngữ tự nhiên.


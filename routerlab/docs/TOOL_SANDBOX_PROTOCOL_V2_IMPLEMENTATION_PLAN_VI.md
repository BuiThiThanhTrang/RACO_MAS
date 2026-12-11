# Implementation plan — ToolSandbox protocol v2

**Trạng thái:** đã triển khai và kiểm thử ngày 07/12/2026.

## Mục tiêu

Nâng protocol ToolSandbox để router nhận được capability interface, lỗi tool và
evidence khách quan đủ rõ cho dynamic recovery, nhưng không được cung cấp gold
workflow hay handoff recommendation do executor sinh.

## Thay đổi

1. **Capability contract**
   - Viết lại role card theo bốn phần: expected input, expected output, can, cannot.
   - Không mô tả thứ tự thao tác hay cách sửa một lỗi cụ thể.

2. **State contract**
   - Bỏ `recommended_capability` khỏi executor schema và public artifact.
   - Thêm `latest_failure` được suy ra trực tiếp từ tool event gần nhất.
   - Thêm `step_evidence` gồm số tool call thành công/thất bại, mutation và evidence refs.
   - Truyền cùng public state cho router và executor tiếp theo.

3. **Budget**
   - `max_executor_steps: 8`.
   - `max_tool_calls: 12`.
   - `max_tool_calls_per_dispatch: 4`.
   - Giữ `wall_time_seconds: 600`.

4. **Retry episode**
   - Retry toàn episode đúng một lần khi `termination_reason=executor_error`.
   - Mỗi attempt tạo lại official environment từ đầu.
   - Chỉ ghi attempt cuối vào JSONL; không tạo run mới và không đếm trùng sample.
   - Ghi `attempt_count`, `retry_reason`, `first_attempt_error` để audit.

5. **Baseline/config**
   - Single, Fixed và mọi router dùng cùng budget/retry policy.
   - Fixed workflow đi qua đủ sáu capability theo một thứ tự tĩnh.
   - Đổi protocol/run name sang v2; không resume run v1 bằng config v2.

## Kiểm thử chấp nhận

- Config v2 load và preflight thành công.
- Router request không còn `recommended_capability`.
- Tool error xuất hiện trong `latest_failure` của step kế tiếp.
- Evidence summary chỉ dựa trên event thật, không dựa trên claim của model.
- Một `executor_error` tạo tối đa hai attempt và chỉ một result row.
- Official ToolSandbox evaluator và tool trace tiếp tục hoạt động.
- Pilot Single, Fixed và Jev dùng chung manifest, budget và retry policy.

## Điểm triển khai chính

- Protocol và public state: `src/routerlab/toolsandbox/contracts.py`.
- Role contract và executor schema: `src/routerlab/toolsandbox/prompts.py`.
- Retry/reset environment và evidence: `src/routerlab/toolsandbox/workflow.py`.
- Budget/retry validation: `src/routerlab/toolsandbox/config.py`.
- Config pilot: `configs/toolsandbox/pilot_{jev,single,fixed}.yaml`.
- Kiểm thử hồi quy: `tests/test_toolsandbox.py`.

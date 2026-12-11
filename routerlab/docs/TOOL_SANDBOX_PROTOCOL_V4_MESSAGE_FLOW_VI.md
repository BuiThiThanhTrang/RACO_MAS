# ToolSandbox protocol v4 — message flow và capability availability

## User-visible message

- `clarification_specialist` hoặc `single_agent` với `status=needs_input` được gửi câu hỏi ngay và kích hoạt user simulator.
- Message của mọi executor khác được giữ như candidate nội bộ trong artifact.
- Khi router chọn `STOP`, harness phát candidate mới nhất hợp lệ đúng một lần.
- Nếu không có candidate, harness không tự tạo câu trả lời thay agent.

Public trace ghi `message_delivery` ở mỗi executor step và `finalization` tại STOP.

## Router capability state

Router nhận `available_capabilities_by_role`, được suy ra từ tool thực sự đang khả dụng trong scenario:

- `personal_data_read`;
- `temporal_resolution`;
- `location_resolution`;
- `external_information`;
- `calculation`;
- `device_state_read`;
- `device_state_write`;
- `transaction_mutation`;
- `user_clarification`.

Router không nhận tool argument schema hoặc hướng dẫn chọn tool. Executor vẫn chịu trách nhiệm chọn và gọi tool cụ thể.

## Phần giữ nguyên

- Expert pool v3.
- Budget 8 executor steps, 12 tool calls, tối đa 4 tool calls mỗi routed dispatch.
- Một episode retry khi `executor_error`.
- Bốn metric gốc của ToolSandbox.

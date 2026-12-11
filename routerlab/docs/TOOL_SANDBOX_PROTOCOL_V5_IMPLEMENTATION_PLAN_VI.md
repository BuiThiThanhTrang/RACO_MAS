# Implementation plan — ToolSandbox protocol v5

## Mục tiêu

Triển khai state contract tối thiểu nhưng đủ dùng, giữ nguyên dataset, evaluator, pool và budget để pilot v5 có thể đối chiếu với v4.

## Công việc

1. Đổi protocol identifier và run namespace từ v4 sang v5.
2. Chuẩn hoá router state thành `current_state`, `recent_events`, `coordination`, budget và action space.
3. Chiếu successful tool results thành evidence; chiếu unresolved tool failures thành active issues.
4. Tính progress/no-progress từ tool consequence và dialogue delta, không dùng executor claim làm ground truth.
5. Tạo executor-specific context và tiếp tục cung cấp exact tool schemas chỉ cho executor.
6. Sửa STOP card: STOP phát candidate mới nhất rồi kết thúc; candidate-ready không đồng nghĩa correctness.
7. Cập nhật heuristic baseline, typed-router probe, config và run guide theo schema v5.
8. Thêm regression tests cho public/private boundary, issue supersession, compact state, router/executor views và finalization.
9. Chạy unit tests, offline preflight, sau đó smoke/pilot bằng cùng manifest seed 42.

## Acceptance criteria

- Router state không còn các top-level field v4 bị trùng lặp.
- Router không thấy `message_to_user_sent`, raw executor output hay evaluator data.
- Tool failure xuất hiện trong `active_issues` và biến mất sau success cùng tool.
- No-tool claim không được tính là observable progress.
- Router và executor nhận hai view khác nhau.
- Clarification và STOP message flow không thay đổi về hành vi bên ngoài.
- Tất cả config ToolSandbox load được với protocol v5.
- Test suite ToolSandbox và offline preflight pass.

## Thí nghiệm

Chạy lại cùng pilot 30 cho Jev, single agent và fixed workflow với run ID v5 mới. Không resume hoặc nối dữ liệu từ run v4.


# Implementation plan — Giữ context cho executor trong ToolSandbox

## Mục tiêu

Executor tiếp nối được thao tác còn dang dở sau khi router chuyển role. Thí nghiệm dùng ToolSandbox v5 và bật riêng `workflow.executor_context: journal_v1`. Router tiếp tục nhận state `evidence_only` cùng capability availability. Task, model, tool pool, điều kiện STOP và evaluator dùng cấu hình hiện hành.

## Triển khai

1. Tái sử dụng `EpisodeState.tool_events` làm journal theo thứ tự thực thi. Gắn step vào event và chiếu cả lần thành công lẫn thất bại, kèm role, tool, arguments, kết quả và mã event. Giữ 12 event mới nhất. Ghim nguồn trạng thái thiết bị, lần thử transaction gần nhất, lần mutation thành công gần nhất, kết quả tra cứu gần nhất và tối đa 4 event của lần dispatch trước của cùng role. Giới hạn độ dài kết quả và đánh dấu nội dung đã rút gọn.
2. Chiếu trạng thái thiết bị từ các lần đọc thành công và hậu quả có tài liệu của các lần ghi thành công. Mỗi trường có giá trị, loại nguồn và mã event. Trạng thái chưa biết có giá trị `null`. Dùng thứ tự event để xử lý bật rồi tắt. Khi bật chế độ pin yếu thành công, cập nhật Wi-Fi, cellular và location theo hành vi của tool upstream.
3. Tạo context riêng cho mỗi lần dispatch gồm hội thoại người dùng, trạng thái thiết bị, journal, điểm tiếp tục của cùng role và báo cáo agent có gắn nguồn. Giữ yêu cầu mở đầu khi cửa sổ hội thoại trượt. Báo cáo của agent chỉ là nhận định. Prompt yêu cầu đọc lần quan sát mới nhất, dựa vào giao dịch đã được ghi nhận và tiếp nối bằng các tool được cấp cho role hiện tại.
4. Đặt chế độ mới sau cờ cấu hình. Giữ request của router theo schema v5 evidence-only. Ghi lựa chọn executor context trong trace để kiểm tra lại thí nghiệm.

## Kiểm thử và chạy

- Kiểm thử thứ tự và nguồn của các event, thao tác ghi lỗi, bật rồi tắt cellular, tác dụng phụ của chế độ pin yếu, giới hạn cửa sổ, giữ tham chiếu cần thiết và cách biệt router/executor.
- Kiểm tra context đi qua entry point dispatch, gồm trường hợp quay lại role sau khi role khác sửa thiết bị.
- Chạy cùng 24 task `STATE_DEPENDENCY`, seed 42, Jev evidence-only, 12 executor step, 12 tool call tổng, 7 tool call mỗi dispatch và 600 giây mỗi attempt.
- Đối chiếu theo `task_id` với run evidence-only 8 step. Kết quả toàn tập thay đổi cả context và step budget. Nhóm 8 task từng chạm giới hạn có thêm đối chiếu với run 12 step dùng context cũ.

```powershell
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\state_dependency24_jev_cap7_evidence_only_step12_journal.yaml --run-id state24-jev-v5-cap7-evidence-only-step12-journal-s42
```

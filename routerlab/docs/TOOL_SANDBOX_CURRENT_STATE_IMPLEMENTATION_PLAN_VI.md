# Implementation plan — State hiện hành của ToolSandbox

## Phạm vi

Thêm `workflow.state_contract: current_state_v1` làm cấu hình thử nghiệm. Router tiếp tục chọn một role hoặc `STOP`. Dùng tool, evaluator và budget của cấu hình benchmark tương ứng. Hợp đồng mới áp dụng cho cả request router lẫn executor. Các cấu hình v5 và journal hiện có tiếp tục tái lập được.

```yaml
workflow:
  method: e3
  router: decision_model
  router_state: evidence_only
  state_contract: current_state_v1
```

## Luồng state

1. Dựng một state có cấu trúc từ tool event và hội thoại thật. Giữ trạng thái thiết bị mới nhất kèm nguồn, kết quả tra cứu, kết quả thao tác gần nhất, transaction đã thử và blocker còn hiệu lực. Giữ lịch sử đầy đủ và báo cáo agent trong trace để audit.
2. Dựng lại projection ngay trước từng request executor, gồm cả request tiếp theo trong cùng dispatch. Cập nhật tool budget theo số call đã thực thi. Request router và role kế tiếp dùng cùng projection.
3. Khóa lần thử theo tool và arguments. Lỗi thiết bị hết hiệu lực khi có evidence mới sửa đúng điều kiện. Một lần sửa điều kiện không đổi trạng thái giao dịch đã thất bại thành thành công. Một lần gọi khác tham số cũng không xóa lỗi của lần thử trước. Tiến độ phân biệt thay đổi trạng thái thiết bị, bằng chứng mới và lỗi.
4. Giữ phản hồi cuối trong trường riêng của episode. Chỉ phản hồi terminal đủ điều kiện mới đi vào hàng chờ gửi. Câu hỏi làm rõ đi theo luồng hội thoại. Cập nhật state hoặc hội thoại làm thay đổi phiên bản phản hồi. Cờ readiness và `STOP` đọc cùng một bộ chọn.

## Kiểm thử cục bộ

- Gây lỗi Wi-Fi rồi bật thành công. Kiểm tra lượt gọi tiếp theo trong cùng dispatch và role kế tiếp đều nhận `wifi=true`, blocker biến mất và số tool call còn lại được cập nhật. Thử thêm trường hợp lỗi cũ và lỗi mới có tham số khác nhau.
- Bật rồi tắt Wi-Fi trong cùng dispatch. So sánh state cuối với trước đó và kiểm tra progress. Ghi hai mutation để audit.
- Làm thất bại thao tác gửi tin, sau đó bật cellular. Cả router và transaction executor phải thấy cellular bật trong khi việc gửi vẫn thất bại. Chỉ tool gửi thành công mới đổi kết quả thao tác.
- Tạo một câu trả lời, gửi câu hỏi làm rõ rồi nhận thông tin mới. Kiểm tra cờ readiness và `STOP` cùng loại câu cũ. Với câu mới đủ điều kiện, chỉ phát một lần. Xác nhận các bản nháp và claim không xuất hiện trong payload bàn giao.
- Chạy test qua entry point workflow bằng client, policy và môi trường giả lập. Kiểm tra thêm lỗi cellular và kết quả gửi tin bằng tool upstream trong môi trường mô phỏng cục bộ. Chạy lại bộ test ToolSandbox để kiểm tra tương thích.

```powershell
python -m pytest tests\test_toolsandbox_current_state.py tests\test_toolsandbox.py -q
```

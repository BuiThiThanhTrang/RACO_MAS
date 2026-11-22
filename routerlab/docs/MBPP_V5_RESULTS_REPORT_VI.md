# Báo cáo kết quả so sánh các phương pháp trên MBPP+ — Protocol v5

## 1. Mục tiêu

Thí nghiệm đánh giá khả năng điều phối của các decision model trong hệ multi-agent sinh mã nguồn. Các phương pháp được so sánh gồm:

- Single Agent;
- Fixed Workflow;
- JEV;
- Luna;
- Laya.

Mục tiêu chính là xác định dynamic routing có cải thiện end-task accuracy, recovery và hiệu quả sử dụng tài nguyên so với các baseline không sử dụng router hay không.

## 2. Thiết lập thực nghiệm

Tất cả phương pháp được chạy trong cùng điều kiện:

- Dataset: toàn bộ 378 task MBPP+.
- Seed: 42.
- Expert backbone: `Qwen/Qwen2.5-Coder-3B-Instruct`.
- Temperature: 0.
- Expert output cap: 1024 token.
- Protocol: `v5-capability-cards-current-code`.
- Ngân sách: tối đa 7 executor steps.
- Giới hạn: 20 Base executions và 900 giây mỗi episode.
- Base Tests tự động chạy sau mỗi lần code thay đổi.
- Plus Tests chỉ được chạy một lần trong final evaluation.
- Router và executor không được truy cập Plus Test.
- Không run nào gặp infrastructure error.

Các role trong expert pool dùng chung một backbone và khác nhau chủ yếu qua role prompt. Vì vậy, thí nghiệm tập trung đánh giá khả năng routing trong một homogeneous executor pool.

## 3. Kết quả end-to-end

| Phương pháp | Final Base | Final Plus | Model calls/task | Token/task | Tổng chi phí router |
|---|---:|---:|---:|---:|---:|
| Single Agent | 77.25% | 64.81% | 2.39 | 1,039 | $0 |
| Fixed Workflow | **78.04%** | **66.67%** | **2.38** | 1,204 | $0 |
| JEV | **78.04%** | 66.14% | 5.76 | 4,609 | $0.055 |
| Luna | 77.78% | 66.14% | 6.68 | 4,174 | $0.109 |
| Laya | 2.38% | 2.38% | 2.44 | 1,068 | $0 |

Fixed Workflow đạt Final Plus cao nhất với 66.67%. JEV và Luna cùng đạt 66.14%, thấp hơn Fixed Workflow khoảng 0.53 điểm phần trăm nhưng sử dụng nhiều model call và token hơn đáng kể.

So với Single Agent:

- Fixed Workflow tăng Final Plus 1.86 điểm phần trăm.
- JEV và Luna tăng 1.32 điểm phần trăm.
- Chênh lệch chỉ tương đương khoảng 5–7 task trên tổng số 378 task.

Do chưa có nhiều seed và chưa thực hiện kiểm định paired significance, các chênh lệch nhỏ này không nên được diễn giải thành thứ hạng chắc chắn. Tuy nhiên, kết quả cho thấy dynamic routing chưa tạo ra lợi ích rõ ràng so với Fixed Workflow.

## 4. Phân tích Base recovery

Protocol v5 chưa tổng hợp sẵn Base recovery trong `metrics.json`, nhưng `private_eval.jsonl` lưu cả initial và final Base evaluation. Base recovery được hậu xử lý theo định nghĩa:

```text
initial Base fail → final Base pass
```

| Phương pháp | Initial Base-fail | Base recovery | Recovery rate | Regression |
|---|---:|---:|---:|---:|
| Single Agent | 94 | 8 | 8.51% | 0 |
| Fixed Workflow | 91 | 8 | **8.79%** | 0 |
| JEV | 91 | 8 | **8.79%** | 0 |
| Luna | 91 | 7 | 7.69% | 0 |

JEV không cải thiện recovery so với Fixed Workflow. Luna có recovery rate thấp hơn cả Fixed Workflow và Single Agent. Như vậy, khả năng đưa ra quyết định theo từng bước của decision router chưa chuyển thành lợi thế recovery trong protocol này.

Các mẫu số recovery khác nhau vì mỗi phương pháp tự sinh initial candidate. Đây là end-to-end recovery, không phải controlled recovery từ cùng một frozen candidate.

## 5. Phân tích routing

JEV và Luna không tạo invalid router decision, cho thấy hai model có thể tuân thủ action space của hệ thống. Tuy nhiên, hành vi routing của chúng có một số hạn chế:

- JEV sử dụng trung bình 5.76 model calls/task.
- Luna sử dụng trung bình 6.68 model calls/task.
- JEV và Luna phát sinh lần lượt 84 và 85 quyết định chọn executor khi step budget đã hết.
- Các quyết định này không làm thay đổi final code nhưng làm tăng chi phí router và model-call count.

Laya biểu hiện policy collapse:

- Final Plus chỉ đạt 2.38%.
- `no_submission_rate` đạt 97.09%.
- `premature_stop_rate` đạt 96.83%.
- 366/378 task kết thúc mà không tạo submission.

Kết quả Laya phản ánh failure mode ở tầng routing: router thường dừng trước khi gọi Coder. Không nên diễn giải kết quả này thành hạn chế của expert backbone.

## 6. Thảo luận

Kết quả v5 cho thấy System-1 decision models có thể thực hiện routing nhiều bước và tuân thủ action contract, nhưng chưa tạo ra cải thiện nhất quán về end-task accuracy hoặc recovery.

Một số nguyên nhân tiềm năng gồm:

1. **Task horizon ngắn:** phần lớn bài MBPP+ chỉ yêu cầu sinh một hàm nhỏ, nên giá trị của việc điều phối nhiều bước bị hạn chế.
2. **Homogeneous executor pool:** các role dùng chung một SLM backbone; sự khác biệt chủ yếu đến từ prompt, không phải năng lực chuyên môn thực sự khác nhau.
3. **Feedback còn hạn chế:** Base feedback chủ yếu gồm trạng thái và số test pass; reviewer findings chưa có schema chi tiết.
4. **Năng lực backbone chung:** nếu backbone không xác định được lỗi hoặc không tạo được phương án sửa khác biệt, router không thể bù đắp chỉ bằng cách thay đổi role.
5. **Chi phí orchestration:** router động sử dụng nhiều model calls và token hơn nhưng không tạo mức tăng accuracy tương ứng.

Các nguyên nhân trên mới là giả thuyết phù hợp với kết quả, chưa được cô lập bằng ablation riêng.

## 7. Hạn chế

- Thí nghiệm hiện sử dụng một seed.
- Các phương pháp tự sinh initial candidate nên recovery denominator không hoàn toàn đồng nhất.
- Protocol v5 chưa có structured finding schema, artifact freshness và semantic-progress metrics.
- Decision router được truy cập qua remote provider nên vẫn có khả năng tồn tại provider-side nondeterminism.
- Chưa có benchmark long-horizon hoặc heterogeneous expert pool để kiểm tra tính khái quát.
- Chưa có controlled recovery benchmark trong đó mọi phương pháp bắt đầu từ cùng candidate và failure evidence.

## 8. Kết luận

Trên toàn bộ MBPP+ với homogeneous Qwen-3B executor pool, dynamic routing bằng JEV và Luna không vượt Fixed Workflow về Final Plus hoặc Base recovery, đồng thời sử dụng nhiều model call và token hơn.

Kết quả hỗ trợ kết luận:

> Trong short-function code generation với các role dùng chung một SLM backbone, khả năng routing nhiều bước của System-1 decision models chưa chuyển thành cải thiện rõ ràng về end-task accuracy, recovery hoặc efficiency. Fixed Workflow đạt hiệu quả tương đương hoặc tốt hơn với chi phí thấp hơn.

Protocol v5 đủ điều kiện làm kết quả end-to-end chính. Protocol v6 extended nên được trình bày như thí nghiệm bổ sung nhằm kiểm tra liệu structured feedback chi tiết hơn có cải thiện recovery hay không, thay vì dùng để thay thế hoặc diễn giải lại kết quả v5.

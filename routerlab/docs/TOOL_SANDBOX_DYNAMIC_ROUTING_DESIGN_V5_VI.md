# ToolSandbox dynamic routing — thiết kế protocol v5

## 1. Mục tiêu

Protocol v5 đánh giá khả năng router chọn một role hoặc `STOP` từ trạng thái quan sát được trong ToolSandbox. Thiết kế phải cung cấp đủ thông tin để router chọn role và executor thực hiện action, nhưng không cung cấp gold route, phase suy diễn, recommended role hay dữ liệu evaluator.

Thiết kế kế thừa các nguyên tắc hữu ích từ RoleRouteBench:

- tách public state khỏi evaluator state;
- lưu hậu quả quan sát được thay vì tin hoàn toàn vào claim của executor;
- tách raw executor output khỏi router state;
- biểu diễn failure và no-progress rõ ràng;
- giữ toàn bộ role pool và `STOP` ở mỗi bước.

## 2. Phạm vi cố định

- Dataset, manifest pilot 30, seed 42 và evaluator gốc của ToolSandbox không đổi.
- Pool gồm sáu routed role và một single-agent baseline không đổi.
- Backbone executor/user simulator: `Qwen/Qwen3.5-9B`.
- Budget không đổi: 8 executor steps, 12 tool calls, tối đa 4 tool calls cho một routed dispatch.
- Router chỉ chọn role hoặc `STOP`; executor chọn và gọi tool.

## 3. Router-visible state

```json
{
  "protocol_version": "toolsandbox-routing-v5",
  "task_id": "...",
  "user_dialogue": [],
  "current_state": {
    "open_requirements": [],
    "evidence": [],
    "artifacts": [],
    "active_issues": []
  },
  "recent_events": [],
  "coordination": {
    "last_selected_role": null,
    "same_role_streak": 0,
    "no_progress_streak": 0,
    "final_response_ready": false,
    "final_response_artifact_id": null
  },
  "available_capabilities_by_role": {},
  "agent_profiles": {},
  "allowed_actions": [],
  "budget": {}
}
```

### `current_state.evidence`

Chỉ chứa tool calls thành công gần nhất: tool, arguments, observable result, mutation flag và evidence ID. Result bị giới hạn độ dài để state không tăng vô hạn. Không dùng LLM để tóm tắt tool result thành fact.

### `current_state.artifacts`

Chứa structured report của executor. Các trường `reported_status`, observations và confidence là claim của agent, không phải bằng chứng môi trường. Candidate response được ghi là `final_response_candidate`.

### `current_state.active_issues`

Chứa tool failure chưa được supersede. Một lần gọi thành công sau đó tới cùng tool sẽ xoá failure cũ khỏi active state. Không tạo `recommended_capability`.

### `recent_events`

Mỗi event ghi role, execution status, progress, state delta, evidence refs và issue refs. Không chứa raw model response.

### `coordination`

Chỉ chứa thống kê quan sát được để nhận biết loop/no-progress. `final_response_ready=true` chỉ có nghĩa candidate tồn tại, không có nghĩa candidate đúng.

## 4. Progress semantics

Harness tính progress theo hậu quả thực thi:

- `state_changed`: có tool evidence mới, mutation thành công hoặc dialogue thực sự được cập nhật;
- `failed`: có tool failure và không có thay đổi quan sát được;
- `no_state_change`: executor trả về nhưng không có hậu quả quan sát được.

Việc executor tự báo `useful` hoặc `complete` không tự động tạo progress.

## 5. Executor context

Executor nhận:

- user dialogue;
- current public state;
- recent structured events;
- selected role;
- exact tool schemas của role đó;
- dispatch budget.

Executor không nhận toàn bộ action space và không chọn agent tiếp theo. Raw response được giữ trong audit trace nhưng không quay lại router state.

## 6. Message và STOP

- `needs_input` của clarification specialist hoặc single agent được gửi ngay và user simulator trả lời.
- Các response khác là candidate nội bộ.
- Khi router chọn `STOP`, harness phát candidate mới nhất chưa gửi đúng một lần rồi kết thúc.
- `STOP` không phải alias của budget exhaustion.
- Invalid action, tool failure và no-progress được giữ trong trajectory; harness không tự sửa route.

## 7. Thông tin cố ý không công bố

- task category dùng bởi evaluator;
- milestone/minefield và similarity;
- valid action, gold route hoặc reference trajectory;
- inferred workflow phase;
- recommended role/capability;
- full tool schemas cho router;
- raw chain-of-thought hoặc raw executor response trong router state.

## 8. So sánh với v4

V5 thay các top-level log trùng lặp `tool_events`, `action_ledger`, `step_evidence`, `latest_failure`, `latest_outcome` và `role_progress` bằng `current_state`, `recent_events` và `coordination`. V5 cũng bỏ `message_to_user_sent` khỏi router state và mô tả rõ rằng `STOP` phát candidate cuối.


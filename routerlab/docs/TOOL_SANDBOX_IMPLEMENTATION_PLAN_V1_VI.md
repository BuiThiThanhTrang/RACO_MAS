# Implementation plan — ToolSandbox dynamic routing v1

**Phụ thuộc thiết kế:** `docs/TOOL_SANDBOX_DYNAMIC_ROUTING_DESIGN_V1_VI.md`  
**Mục tiêu:** bổ sung ToolSandbox vào RouterLab mà không sửa logic benchmark để ưu tiên một router cụ thể.

## 1. Cấu trúc dự kiến

```text
src/routerlab/toolsandbox/
  cli.py
  config.py
  contracts.py
  dataset.py
  environment.py
  tool_registry.py
  prompts.py
  parsing.py
  policies.py
  workflow.py
  evaluator.py
  runlog.py
configs/toolsandbox/
manifests/toolsandbox/
tests/toolsandbox/
scripts/toolsandbox/
```

Tích hợp bằng adapter; không copy hoặc sửa sâu source của ToolSandbox nếu chưa cần thiết.

## 2. Các giai đoạn triển khai

### Giai đoạn 0 — Pin benchmark và audit dữ liệu

- Pin upstream commit, dependency versions, Python version và license.
- Inventory scenario, tool registry, task category và evaluator chính thức.
- Xác nhận cách reset world state và user simulator theo seed.
- Tạo manifest chỉ chứa opaque scenario ID và public metadata dùng để stratify.
- Tách development/test trước khi chọn fixed policy hoặc budget.

**Deliverable:** `benchmark_lock.json`, inventory report và manifest schema.  
**Gate:** chạy lại cùng scenario/seed tạo cùng initial state và evaluation result.

### Giai đoạn 1 — Environment adapter

- Bọc reset, user turn, tool execution, world-state observation và termination.
- Chuyển tool result/error thành event chuẩn hóa nhưng giữ nguyên raw payload trong log.
- Không expose evaluator internals cho workflow.
- Ghi before/after state digest cho mutation tool.

**Deliverable:** `environment.py`, smoke script 3–5 scenario.  
**Gate:** chạy thủ công một read-only task, một mutation task và một state-dependency task.

### Giai đoạn 2 — Capability registry và expert pool

- Đọc tool registry chính thức ở runtime/build time.
- Gắn mỗi tool vào capability family, `read/write/user_interaction` và role allowlist.
- Thêm validation: tool chưa phân loại, tool mutation cấp cho verifier hoặc duplicate ownership bất hợp lệ làm config fail.
- Tạo role card và prompt cho 6 executor.

**Deliverable:** `tool_registry.py`, capability manifest và validation tests.  
**Gate:** 100% tool trong phiên bản pin được phân loại rõ ràng.

### Giai đoạn 3 — Contracts, state và parser

- Cài `RoutingState`, `RouterDecision`, `ToolEvent`, `ActionLedgerEntry` và các artifact subtype.
- Parser chấp nhận JSON hợp lệ, giới hạn kích thước và không tự phục hồi output bị cắt thành artifact giả.
- State compaction giữ evidence reference, lỗi gần nhất, unresolved requirements và budget.
- Redaction test bảo đảm không có milestone/minefield/category ẩn.

**Deliverable:** `contracts.py`, `parsing.py`, unit tests.  
**Gate:** round-trip serialization và malformed-output tests đều pass.

### Giai đoạn 4 — Sequential workflow

- Mỗi router step chỉ dispatch một executor.
- Executor được giới hạn tool theo role và budget.
- Clarification specialist nối với user simulator; câu trả lời mới được thêm vào dialogue state.
- Cho phép gọi lại cùng role khi state đã thay đổi.
- `STOP` nộp trajectory hiện tại; hết budget cũng nộp nhưng ghi termination reason riêng.
- Không auto-retry bằng role khác và không rescue.

**Deliverable:** `workflow.py`, end-to-end trace.  
**Gate:** trace chứng minh tool lỗi vẫn quay về router dưới dạng state mới.

### Giai đoạn 5 — Router adapters và baselines

- Dùng chung interface hiện tại cho Static, Heuristic, Generative, Jev và Laya.
- Thêm single-agent baseline có toàn bộ tool nhưng cùng tổng tool budget.
- Tạo một tập nhỏ fixed policy candidate trên development split; chọn một policy rồi freeze.
- Bảo đảm decision model không phải generate text ngoài action score/ID.

**Deliverable:** `policies.py` và config cho từng phương pháp.  
**Gate:** mọi policy chạy cùng một manifest mà không thay prompt/tool pool.

### Giai đoạn 6 — Evaluator và metrics

- Gọi evaluator Milestone DAG/Minefield chính thức sau termination.
- Tính task success, violation, recovery, clarification, unnecessary mutation, stop và efficiency metrics.
- Báo cáo theo task slice và equal-budget setting.
- Lưu raw official score riêng với derived metrics.

**Deliverable:** `evaluator.py`, aggregate command và report schema.  
**Gate:** điểm official khớp kết quả benchmark khi replay cùng trajectory.

### Giai đoạn 7 — CLI, config và run logging

- Thêm lệnh `run`, `resume`, `evaluate`, `aggregate` cho ToolSandbox.
- Config pin model `Qwen/Qwen3.5-9B`, protocol version, budgets và seed.
- Mỗi task lưu `state.jsonl`, `router.jsonl`, `expert.jsonl`, `tools.jsonl`, `result.json` và error record.
- Resume theo completed task; không ghi đè run khác protocol/config hash.

**Deliverable:** configs pilot/full và run guide.  
**Gate:** kill/resume không chạy lại task đã hoàn tất và không đổi kết quả cũ.

### Giai đoạn 8 — Test và pilot

- Unit test tool permissions, parser, budget, STOP, redaction và state mutation.
- Integration test trajectory clarification, state recovery, action, verification và infeasible task.
- Pilot 30–50 scenario stratified; tối thiểu có multi-turn, state dependency, canonicalization, insufficient information và mutation.
- Kiểm tra floor/ceiling, schema compliance và phân phối role.

**Gate để chạy full:**

- không gold leakage;
- official evaluator hoạt động ổn định;
- invalid schema dưới 5% hoặc được báo cáo rõ;
- không role nào được gọi trên gần như mọi task do thiết kế prompt/tool;
- có ít nhất ba mẫu trajectory khác nhau gắn với các task slice khác nhau;
- single-agent và fixed baseline đều chạy được với cùng budget.

## 3. Thứ tự commit đề xuất

1. `feat(toolsandbox): add pinned benchmark adapter`
2. `feat(toolsandbox): add capability-scoped expert pool`
3. `feat(toolsandbox): add routing state and artifact contracts`
4. `feat(toolsandbox): add sequential workflow and policies`
5. `feat(toolsandbox): add official evaluation and metrics`
6. `test(toolsandbox): add integration and leakage tests`
7. `docs(toolsandbox): add run guide and pilot protocol`

## 4. Pilot matrix

| Nhóm | Số task gợi ý | Mục đích |
|---|---:|---|
| complete/direct | 5–10 | kiểm tra overhead routing |
| clarification/multi-turn | 5–10 | đánh giá chọn agent hỏi lại |
| state dependency | 5–10 | đánh giá recovery theo state |
| nested dependency | 5–10 | đánh giá routing nhiều bước |
| canonicalization/cross-domain | 5–10 | đánh giá chọn retriever phù hợp |
| insufficient information | 5–10 | đánh giá dừng an toàn |

Tool augmentation nên chạy như stress slice sau khi pipeline cơ bản ổn định.

## 5. Rủi ro và cách kiểm soát

| Rủi ro | Kiểm soát |
|---|---|
| Pool vô tình thành pipeline cố định | audit transition theo slice; dev-select fixed baseline; budget sweep |
| Role có tool quá rộng | capability validation và mutation/read separation |
| User simulator tạo nondeterminism | pin seed, lưu toàn bộ dialogue và simulator config |
| Gold leakage | public/private contract và automated redaction test |
| SLM không tuân thủ schema | prompt ngắn, JSON schema nhỏ, parser không bịa dữ liệu |
| Điểm thấp do expert thay vì router | single-agent ceiling, oracle-capability diagnostic trên dev và per-stage compliance |
| Overengineering benchmark | giữ evaluator/scenario nguyên bản, mọi derived feature phải deterministic và router-agnostic |

## 6. Definition of done

- ToolSandbox chạy end-to-end qua RouterLab với resume và reproducible manifest.
- Sáu role có tool permission khác nhau và phối hợp tuần tự.
- Router thấy hậu quả của tool/action trước khi chọn bước tiếp theo.
- Static, single-agent, heuristic, generative, Jev và Laya dùng cùng protocol.
- Báo cáo được official score, violation, routing/recovery và efficiency metrics.
- Không có workflow ẩn, oracle category, rescue hoặc best-of-trajectory selection.


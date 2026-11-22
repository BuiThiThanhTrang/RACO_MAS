# Erratum protocol v6: prompt không đồng bộ với finding schema

Mã lỗi: `V6-FINDING-SCHEMA-001`

Trạng thái: đã sửa cho các config `extended_v2`; các run cũ được giữ nguyên.

## 1. Mô tả lỗi

Parser v6 có thể giữ các field chẩn đoán mở rộng:

```text
severity
observation
expected_behavior
actual_behavior
trigger_condition
repair_constraint
input_class
```

Tuy nhiên prompt `logic_reviewer_v6.txt` và `edge_case_analyst_v6.txt` của các run đầu
chỉ yêu cầu schema lõi gồm `category`, `claim`, `code_span` và `confidence`. Model không
được thông báo rằng các field mở rộng tồn tại, nên việc artifact cũ không có các field
này là hành vi đúng theo prompt, không phải model vi phạm schema.

## 2. Phạm vi ảnh hưởng

Mọi run v6 có `protocol.finding_schema` bị omit/`null` hoặc đặt `core_v1` dùng prompt
lõi cũ. Nhóm này gồm các run Modal Qwen-3B v6, pilot Qwen-7B ban đầu và cohort recovery
30 task trước khi tạo config hậu tố `_v6_extended.yaml`.

Không bị ảnh hưởng:

- action schema của router;
- Base/Plus evaluator và privacy boundary;
- candidate validation, artifact freshness, budget và final-submission rule;
- E1 Single Agent, vì workflow này không gọi Logic Reviewer hoặc Edge-case Analyst.

## 3. Ảnh hưởng đến diễn giải kết quả

Các run cũ vẫn hợp lệ như kết quả của protocol `core_v1`. Chúng không được dùng để kết
luận rằng model không tuân thủ extended schema, vì extended schema chưa xuất hiện trong
prompt. Thiếu field mở rộng có thể làm feedback kém actionable hơn, nhưng chưa thể kết
luận đây là nguyên nhân gây duplicate/no-progress hoặc giảm accuracy nếu chưa chạy
ablation giữ cố định các biến khác.

Artifact sau normalization cũng không tự chứng minh raw JSON của model hợp lệ tuyệt
đối: parser vẫn hỗ trợ fallback để bảo toàn khả năng chạy. Khi báo cáo schema
compliance, phải phân biệt field coverage trong normalized artifact với raw-output
schema validity.

## 4. Cách sửa

`ProtocolConfig` bổ sung `finding_schema`:

| Giá trị | Prompt | Mục đích |
|---|---|---|
| omit/`null` hoặc `core_v1` | Prompt lõi lịch sử | Resume và tái lập run cũ |
| `extended_v2` | Prompt extended riêng | Rerun chính thức sau bugfix |

Prompt `extended_v2` yêu cầu đầy đủ các key mở rộng, cho phép `null` khi public state
không đủ bằng chứng, cấm bịa hidden tests/checker data và giới hạn tối đa 6 finding
không trùng để đồng bộ với `max_delivered_findings: 6`.

Các config mới pin:

```yaml
prompt_version: v6-extended-findings-v2
protocol:
  version: v6
  finding_schema: extended_v2
  max_delivered_findings: 6
  max_finding_chars: 400
```

## 5. Quy tắc migration và báo cáo

- Không sửa log/artifact của run `core_v1` thành extended sau khi chạy.
- Không `--resume` run cũ bằng config extended.
- Dùng run ID mới có hậu tố `extended-v2`.
- Không ghép core và extended thành một aggregate result.
- Khi so sánh, báo riêng schema version, prompt version, field coverage, token/latency,
  duplicate rate, semantic progress, Base recovery và Final Plus.
- E1 có thể rerun làm baseline cùng experiment family nhưng không được dùng để quy kết
  hiệu quả riêng của finding schema.

Lệnh rerun 30 task nằm trong `PROTOCOL_V6_RUNS_VI.md`.

## 7. Mitigation sau pilot extended-v2

Pilot Sol extended-v2 phát hiện một failure mode khác với lỗi prompt/schema ban đầu:
schema 13-field với tối đa 6 finding có thể vượt expert output cap 1024 token. Output
bị cắt giữa JSON từng được line-fallback thành nhiều finding giả.

Mitigation được version riêng, không thay đổi run cũ:

```yaml
prompt_version: v6-extended-findings-v2-cap3-out2048
expert_model:
  max_output_tokens: 2048
protocol:
  finding_schema: extended_v2
  max_delivered_findings: 3
```

Prompt capped yêu cầu tối đa 3 finding có ưu tiên cao nhất. Parser cũng chỉ nhận tối
đa 3 finding và fail closed nếu structured JSON không parse được. Trường hợp này được
ghi thành `contract_failure`; không tạo evidence artifact từ các dòng JSON rời rạc.
Config Sol tương ứng là
`mbpp_e3_gpt6_sol_hf_qwen25_coder_7b_v6_extended_cap3_2048.yaml`.

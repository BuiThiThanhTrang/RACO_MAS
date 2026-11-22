# Chạy MBPP+ protocol v6 (end-to-end)

Protocol v6 hiện chỉ triển khai track end-to-end. Không có frozen candidate bank và
không có controlled recovery. Các config v5 vẫn giữ nguyên.

## Smoke test

Chạy một task cho từng workflow trước:

```powershell
routerlab run --config configs\mbpp_e1_modal_v6.yaml --limit 1 --run-id smoke-single-v6 --fast-check --fail-fast
routerlab run --config configs\mbpp_e2_modal_v6.yaml --limit 1 --run-id smoke-fixed-v6 --fast-check --fail-fast
routerlab run --config configs\mbpp_e3_jev_modal_v6.yaml --limit 1 --run-id smoke-jev-v6 --fast-check --fail-fast
routerlab run --config configs\mbpp_e3_luna_openrouter_modal_v6.yaml --limit 1 --run-id smoke-luna-v6 --fast-check --fail-fast
routerlab run --config configs\mbpp_e3_laya_modal_v6.yaml --limit 1 --run-id smoke-laya-v6 --fast-check --fail-fast
```

## Full run trên manifest chung

Không dùng `--fast-check` cho kết quả báo cáo:

```powershell
routerlab run --config configs\mbpp_e1_modal_v6.yaml --manifest manifests\mbpp_plus_full.json --run-id full-single-v6-s42
routerlab run --config configs\mbpp_e2_modal_v6.yaml --manifest manifests\mbpp_plus_full.json --run-id full-fixed-v6-s42
routerlab run --config configs\mbpp_e3_jev_modal_v6.yaml --manifest manifests\mbpp_plus_full.json --run-id full-jev-v6-s42
routerlab run --config configs\mbpp_e3_luna_openrouter_modal_v6.yaml --manifest manifests\mbpp_plus_full.json --run-id full-luna-v6-s42
routerlab run --config configs\mbpp_e3_laya_modal_v6.yaml --manifest manifests\mbpp_plus_full.json --run-id full-laya-v6-s42
```

JEV và Luna cần `OPENROUTER_API_KEY`. Tất cả config trên cần
`MODAL_PROXY_TOKEN`. Laya dùng checkpoint/revision local đã pin trong config.

Các config expert Qwen-7B qua Hugging Face ở phần cuối dùng `HF_TOKEN` thay cho
`MODAL_PROXY_TOKEN`; JEV/Luna/GPT-6 Sol vẫn cần thêm credential router tương ứng.

Mỗi run vẫn có các file tổng hợp tương thích v5. V6 bổ sung thư mục
`episodes/<task_id>/` chứa state snapshot, quyết định, trajectory, request audit,
artifact và final evaluation riêng tư. Plus Test chỉ xuất hiện trong file private.

## Hai cohort dùng cho rerun v6

Full manifest 378 task được chia thành hai cohort rời nhau, giữ nguyên thứ tự từ
`mbpp_plus_full.json`:

| Cohort | Manifest | Số task | Nguồn chọn |
|---|---|---:|---|
| A: common-failure | `mbpp_plus_jev_luna_both_failed_v5_s42.json` | 124 | JEV và Luna đều fail final Plus trong run v5 |
| B: remaining | `mbpp_plus_remaining254_after_jev_luna_common_failures.json` | 254 | Phần bù của A trong full 378 |

Hai cohort không giao nhau và hợp của chúng đúng bằng full manifest 378 task. Cohort A
là một phân tích hậu nghiệm dựa trên outcome v5, không phải benchmark split độc lập.
Phải báo cáo A và B riêng; chỉ ghép lại thành kết quả full khi cùng method đã chạy cùng
protocol v6 trên cả hai cohort.

Các run v6 trên cohort A đã hoàn tất cho JEV, Luna và Fixed:

```text
subset124-jev-v6-s42
subset124-luna-v6-s42
subset124-fixed-v6-s42
```

Snapshot từ `metrics.json` sau khi cả ba run hoàn tất:

| Method | Final Base | Final Plus | Base recovery | Regression | Mean executor steps |
|---|---:|---:|---:|---:|---:|
| JEV | 38.71% | 12.90% | 0/74 | 1 | 4.63 |
| Luna | 39.52% | 14.52% | 0/74 | 0 | 5.21 |
| Fixed | 38.71% | 10.48% | 1/76 | 0 | 4.68 |

Các số này chỉ mô tả cohort A đã được chọn theo lỗi v5. Không dùng bảng này một mình
để kết luận ranking trên MBPP+; cần kết quả cohort B hoặc full 378 tương ứng.

Chạy cohort B cho bốn phương pháp:

```powershell
python -m routerlab.cli run --config configs\mbpp_e3_jev_modal_v6.yaml --manifest manifests\mbpp_plus_remaining254_after_jev_luna_common_failures.json --run-id remaining254-jev-v6-s42
python -m routerlab.cli run --config configs\mbpp_e3_luna_openrouter_modal_v6.yaml --manifest manifests\mbpp_plus_remaining254_after_jev_luna_common_failures.json --run-id remaining254-luna-v6-s42
python -m routerlab.cli run --config configs\mbpp_e1_modal_v6.yaml --manifest manifests\mbpp_plus_remaining254_after_jev_luna_common_failures.json --run-id remaining254-single-v6-s42
python -m routerlab.cli run --config configs\mbpp_e2_modal_v6.yaml --manifest manifests\mbpp_plus_remaining254_after_jev_luna_common_failures.json --run-id remaining254-fixed-v6-s42
```

Single Agent hiện chỉ được yêu cầu chạy cohort B. Không được ghép thành kết quả full
v6 của Single Agent nếu chưa chạy cùng config trên cohort A.

## Tiếp tục run bị gián đoạn

CLI hỗ trợ `--resume`. Chế độ này xác nhận effective config và manifest, nạp lại kết
quả đã hoàn tất, bỏ qua task cũ và append task còn thiếu vào cùng run. Optional field
mới có giá trị `null` được xem tương đương field chưa tồn tại để run cũ vẫn resume được:

```powershell
python -m routerlab.cli run --config <config> --manifest <manifest> --run-id <run-id> --resume
```

Không đổi cách viết đường dẫn manifest giữa lần chạy đầu và lần resume. Ngoài ngoại lệ
absent-vs-null ở trên, resolved config và manifest vẫn phải khớp để tránh nối hai thí
nghiệm khác nhau.

## LLM-as-router: GPT-6 Sol qua OpenRouter

Config `mbpp_e3_gpt6_sol_openrouter_modal_v6.yaml` giữ nguyên expert Qwen, protocol,
budget và action space của các run v6 khác. Router dùng model ID
`openai/gpt-6-sol` qua OpenRouter Chat Completions. Vì registry chính thức không liệt
kê `temperature` hoặc `top_p` trong supported parameters, hai field được bỏ khỏi
request. Router bật `response_format: json_object`, output tối đa 128 token và vẫn phải
trả đúng `{"action": "ACTION_ID"}`.

Smoke test một task:

```powershell
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_openrouter_modal_v6.yaml --limit 1 --run-id smoke-gpt6-sol-v6 --fast-check --fail-fast
```

Chạy hai cohort chính thức, không dùng `--fast-check`:

```powershell
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_openrouter_modal_v6.yaml --manifest manifests\mbpp_plus_jev_luna_both_failed_v5_s42.json --run-id subset124-gpt6-sol-v6-s42
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_openrouter_modal_v6.yaml --manifest manifests\mbpp_plus_remaining254_after_jev_luna_common_failures.json --run-id remaining254-gpt6-sol-v6-s42
```

`public_trace.jsonl` ghi cả checkpoint được yêu cầu và `resolved_model` do OpenRouter
trả về. Router token/cost được lấy từ response usage nếu provider cung cấp. So sánh
chính phải dùng cùng hai cohort; không chỉ chạy cohort 124 rồi suy rộng lên full MBPP+.

## Diagnostic track: Qwen2.5-Coder-7B qua Hugging Face

Track này thay expert bằng `Qwen/Qwen2.5-Coder-7B-Instruct:featherless` qua endpoint
OpenAI-compatible `https://router.huggingface.co/v1`. Mọi config chính dùng greedy
decoding, context 32.768, output 1.024, protocol
`v6-artifact-state-sanitized-feedback`, tối đa 6 finding/artifact và 400 ký tự/text
field. Đặt credential:

```powershell
$env:HF_TOKEN="..."
$env:OPENROUTER_API_KEY="..."
```

Các config:

| Method | Config | Budget |
|---|---|---:|
| Screen E1 | `mbpp_e1_screen_hf_qwen25_coder_7b_v6.yaml` | 1 step |
| E1 self-repair | `mbpp_e1_hf_qwen25_coder_7b_v6.yaml` | 7 step |
| E2 fixed | `mbpp_e2_hf_qwen25_coder_7b_v6.yaml` | 2 round, 7 step |
| E2 budget ablation | `mbpp_e2_fixed4_hf_qwen25_coder_7b_v6.yaml` | 4 round, 13 step |
| JEV | `mbpp_e3_jev_hf_qwen25_coder_7b_v6.yaml` | 7 step |
| Luna | `mbpp_e3_luna_hf_qwen25_coder_7b_v6.yaml` | 7 step |
| GPT-6 Sol low | `mbpp_e3_gpt6_sol_hf_qwen25_coder_7b_v6.yaml` | 7 step |
| GPT-6 Sol budget ablation | `mbpp_e3_gpt6_sol_low14_hf_qwen25_coder_7b_v6.yaml` | 14 step |

### Tạo cohort initial-Base-fail

Screen run dùng một lần sinh code trên 77 task chẩn đoán. Trong run hiện có, 43/77
task fail initial Base; manifest 30 task lấy 30 failure đầu theo đúng run order:

```powershell
python -m routerlab.cli run --config configs\mbpp_e1_screen_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen3b_common_initial_base_fail77_v6_s42.json --run-id screen77-single-hf-qwen7b-v6-s42

python -m routerlab.cli base-failure-manifest `
  --run-dir runs\mbpp_e1_screen_hf_qwen25_coder_7b_v6\screen77-single-hf-qwen7b-v6-s42 `
  --output manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json `
  --limit 30
```

`base-failure-manifest` đọc `manifest.json` và `private_eval.jsonl`, chọn task có
`initial_evaluation.base_passed == false`, giữ nguyên thứ tự run và từ chối `--limit`
lớn hơn số failure. Cohort này được chọn theo E1 screen output nên là cohort hậu nghiệm,
không phải controlled recovery bank: E2/E3 vẫn tự sinh candidate đầu tiên và có thể
pass Base ngay trên cùng task.

### Các run 30 task hiện có

```powershell
python -m routerlab.cli run --config configs\mbpp_e1_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-single7-hf-qwen7b-v6-s42
python -m routerlab.cli run --config configs\mbpp_e2_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-fixed2-hf-qwen7b-v6-s42
python -m routerlab.cli run --config configs\mbpp_e2_fixed4_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-fixed4-hf-qwen7b-v6-s42
python -m routerlab.cli run --config configs\mbpp_e3_jev_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-jev7-hf-qwen7b-v6-s42
python -m routerlab.cli run --config configs\mbpp_e3_luna_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-luna7-hf-qwen7b-v6-s42
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-sol-low7-hf-qwen7b-v6-s42
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_low14_hf_qwen25_coder_7b_v6.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-sol-low14-hf-qwen7b-v6-s42
```

Snapshot từ `metrics.json` ngày 21/11/2026:

| Method | Initial Base | Final Base | Final Plus | Base recovery | Mean steps | Duplicate rate |
|---|---:|---:|---:|---:|---:|---:|
| E1 single, 7 step | 0.00% | 0.00% | 3.33% | 0/30 | 7.00 | 84.76% |
| E2 fixed, 2 round | 10.00% | 10.00% | 10.00% | 0/26 | 6.20 | 17.20% |
| E2 fixed, 4 round | 10.00% | 10.00% | 10.00% | 0/26 | 11.40 | 23.98% |
| JEV, 7 step | 20.00% | 20.00% | 13.33% | 0/23 | 5.80 | 75.29% |
| Luna, 7 step | 20.00% | 20.00% | 13.33% | 0/23 | 6.43 | 70.98% |
| GPT-6 Sol low, 7 step | 20.00% | 20.00% | 13.33% | 0/23 | 5.80 | 44.83% |
| GPT-6 Sol low, 14 step | 20.00% | 20.00% | 13.33% | 0/23 | 11.17 | 59.10% |

Không có Base recovery trong snapshot này; tăng E2 từ 2 lên 4 round hoặc GPT-6 Sol từ
7 lên 14 step không đổi Final Base/Plus trên cohort. Đây là diagnostic result trên
30 task được chọn hậu nghiệm, không đủ để suy rộng ranking lên full MBPP+ và không
được trộn với kết quả expert Qwen-3B/Modal.

## Rerun 30 task với extended finding schema v2

Các run cũ dùng schema lõi vì parser đã hỗ trợ extended fields nhưng prompt chưa yêu
cầu chúng (`V6-FINDING-SCHEMA-001`). Các kết quả đó vẫn hợp lệ cho `core_v1`, nhưng
không đo extended-schema compliance. Xem
`PROTOCOL_V6_FINDING_SCHEMA_ERRATUM_VI.md` để biết phạm vi ảnh hưởng và quy tắc migration.

Đợt này dùng config mới với
`extended_v2`, prompt `v6-extended-findings-v2`, tối đa 6 finding và cùng manifest
30 task. Không dùng `--resume` với run ID cũ vì prompt contract đã thay đổi.

```powershell
python -m routerlab.cli run --config configs\mbpp_e1_hf_qwen25_coder_7b_v6_extended.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-single7-extended-v2-s42
python -m routerlab.cli run --config configs\mbpp_e2_hf_qwen25_coder_7b_v6_extended.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-fixed2-extended-v2-s42
python -m routerlab.cli run --config configs\mbpp_e3_jev_hf_qwen25_coder_7b_v6_extended.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-jev7-extended-v2-s42
python -m routerlab.cli run --config configs\mbpp_e3_luna_hf_qwen25_coder_7b_v6_extended.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-luna7-extended-v2-s42
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_hf_qwen25_coder_7b_v6_extended.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-sol-low7-extended-v2-s42
```

E1 không gọi Reviewer/Analyst nên schema mới không thay đổi prompt của Single Agent;
nó được rerun để giữ baseline cùng experiment family. Khi phân tích, báo field coverage
của từng finding cùng duplicate rate, semantic progress, Base recovery, Final Plus,
token và latency. Artifact đã normalize không tự chứng minh raw JSON hoàn toàn hợp lệ.

### Rerun Sol với capped-3 và output budget 2048

Run `recovery30-sol-low7-extended-v2-s42` cho thấy 5/43 Reviewer/Analyst outputs bị
cắt đúng tại giới hạn 1024 token. Parser cũ biến mỗi dòng JSON chưa hoàn chỉnh thành
một finding giả. Cấu hình mitigation mới giữ nguyên router, expert, manifest và ngân
sách 7 bước nhưng:

- yêu cầu tối đa 3 finding có mức ưu tiên cao nhất;
- chỉ giao tối đa 3 finding cho downstream executor;
- tăng expert output cap từ 1024 lên 2048 token;
- parser structured-v6 fail closed khi JSON không hợp lệ, tạo `contract_failure`
  thay vì artifact chứa các mảnh JSON.

Không resume run cũ. Chạy với experiment ID mới:

```powershell
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_hf_qwen25_coder_7b_v6_extended_cap3_2048.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-sol-low7-extended-v2-cap3-out2048-s42
```

Khi so sánh với extended-v2 ban đầu, báo thêm `contract_failure`, số output chạm
output cap, raw JSON validity và số finding/artifact. Đây là mitigation run, không
được ghi đè kết quả extended-v2 ban đầu.

Hugging Face/Featherless đôi khi trả 403 tạm thời dù cùng token và payload probe vẫn
thành công. Remote client retry riêng HF 403 tối đa ba lần, ưu tiên `Retry-After` nếu
provider trả header này, nếu không dùng backoff 5/15/30 giây. Nếu vẫn thất bại,
`errors.json` ghi checkpoint, base URL, status, số attempt, request ID và response body
đã giới hạn độ dài. Không áp dụng retry 403 này cho OpenRouter vì 403 tại đó có thể là
guardrail hoặc budget policy.

Nếu probe đơn lẻ thành công nhưng hầu như mọi backbone call phải retry, đặt pacing
transport qua environment variable; cách này không thay đổi config hash hay protocol:

```powershell
$env:ROUTERLAB_HF_MIN_INTERVAL_SECONDS = "60"
python -m routerlab.cli run --config configs\mbpp_e3_gpt6_sol_hf_qwen25_coder_7b_v6_extended_cap3_2048.yaml --manifest manifests\mbpp_plus_qwen7b_initial_base_fail30_v6_s42.json --run-id recovery30-sol-low7-extended-v2-cap3-out2048-s42 --resume
```

Pacing được tính từ HF request thành công gần nhất và chỉ áp dụng cho endpoint
Hugging Face; router OpenRouter không bị trì hoãn. Retry vẫn là lớp dự phòng nếu
provider tiếp tục trả 403 sau khoảng chờ.

# Hướng dẫn chạy ToolSandbox dynamic routing v5

## 1. Cài đặt

Nên dùng Python 3.11. Từ thư mục `routerlab`:

```powershell
conda activate routerlab
python -m pip install -e ".[toolsandbox]"
python -m pip install --no-deps "git+https://github.com/apple-aiml-research/ToolSandbox.git@c8571d7854316d2e1c5f288e59fe1e34e53f6dd1"
```

`--no-deps` là chủ ý: RouterLab giữ OpenAI client hiện tại và chỉ pin các dependency world-state tương thích trong extra `toolsandbox`.

Các biến model được đọc từ `.env`:

```text
HF_ROUTER_BASE_URL=https://router.huggingface.co/v1
HF_TOKEN=...
```

Các scenario dùng map, weather, stock hoặc currency còn cần:

```text
RAPID_API_KEY=...
```

Nếu không có `RAPID_API_KEY`, smoke manifest vẫn chạy được nhưng pilot đầy đủ sẽ bị preflight chặn để tránh biến lỗi credential thành lỗi router.

Đối với full inventory, RouterLab thay backend `Currency Converter 18` đã ngừng
hoạt động bằng API RapidAPI
[`natkapral/currency-converter5`](https://rapidapi.com/natkapral/api/currency-converter5).
Cần subscribe API này riêng trên RapidAPI. Public tool vẫn giữ nguyên tên và schema
`convert_currency(amount, from_currency_code, to_currency_code)`, nên scenario và
official evaluator không thay đổi.

## 2. Manifest

Ba manifest đã được tạo và pin seed 42:

- `manifests/toolsandbox_inventory_s42.json`: 129 scenario gốc, không có distractor/tool scrambling;
- `manifests/toolsandbox_pilot30_s42.json`: pilot 30 scenario, phủ 8 category;
- `manifests/toolsandbox_smoke1_s42.json`: một task local-state không cần RapidAPI.

Tạo lại:

```powershell
python -m routerlab.cli toolsandbox inventory --output manifests\toolsandbox_inventory_s42.json --seed 42
python -m routerlab.cli toolsandbox pilot-manifest --inventory manifests\toolsandbox_inventory_s42.json --output manifests\toolsandbox_pilot30_s42.json --limit 30 --seed 42
```

## 3. Kiểm tra

```powershell
python -m routerlab.cli toolsandbox preflight --config configs\toolsandbox\pilot_fixed.yaml
python -m routerlab.cli toolsandbox probe --config configs\toolsandbox\pilot_fixed.yaml --output configs\toolsandbox\pilot_fixed_probe.json
```

Smoke test không cần RapidAPI:

```powershell
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\smoke_single.yaml --run-id smoke-single-v5-s42
```

## 4. Chạy các phương pháp

```powershell
# Hai baseline
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\pilot_single.yaml --run-id pilot30-single-v5-s42
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\pilot_fixed.yaml --run-id pilot30-fixed-v5-s42

# Router không học và router sinh text
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\pilot_heuristic.yaml --run-id pilot30-heuristic-v5-s42
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\pilot_generative.yaml --run-id pilot30-generative-v5-s42

# Decision models
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\pilot_jev.yaml --run-id pilot30-jev-v5-s42
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\pilot_laya.yaml --run-id pilot30-laya-v5-s42
```

Retry đúng 24 task bị `executor_error` trong run Jev v5:

```powershell
python -m routerlab.cli toolsandbox run --config configs\toolsandbox\retry24_jev_v5.yaml --run-id retry24-jev-v5-s42
```

Resume bằng cách thêm `--resume` với đúng config và run ID.

## 5. Kết quả

```text
runs/toolsandbox/<run_name>/<run_id>/
  public_trace.jsonl
  private_eval.jsonl
  summary.json
```

`public_trace.jsonl` chứa state/router/executor/tool events nhưng không chứa Milestone hoặc Minefield. `private_eval.jsonl` chứa bốn metric gốc của ToolSandbox và category để aggregate.

Tổng hợp lại:

```powershell
python -m routerlab.cli toolsandbox summarize --run-dir runs\toolsandbox\<run_name>\<run_id>
```

## 6. Protocol cố định

- Expert: `Qwen/Qwen3.5-9B`.
- Một executor ở mỗi step; router chỉ chọn role hoặc `STOP`.
- Pilot budget: 8 executor steps, 12 tool calls, tối đa 4 tool calls/dispatch.
- Metric: `similarity`, `milestone_similarity`, `minefield_similarity`, `turn_count`; không dùng pass threshold tự định nghĩa.
- Tool pool cho phép overlap theo công việc tự nhiên: role transaction tự chuẩn hóa thời gian/vị trí và đọc đối tượng cần mutate; verifier có các read-only tool xuyên domain.
- Intermediate expert response chỉ là candidate nội bộ. Clarification question được gửi ngay; final response chỉ được phát một lần khi router chọn `STOP`.
- Router nhận `available_capabilities_by_role` theo nhóm capability đang có trong scenario, không nhận tool schema hoặc mô tả cách dùng tool.
- Role card chỉ công bố expected input/output và những gì role có thể/không thể làm; không chứa recipe giải task.
- Router nhận `current_state` gồm evidence, artifacts, active issues và open requirements; lịch sử ngắn nằm trong `recent_events`.
- Harness tính `state_changed`, `failed` hoặc `no_state_change` từ hậu quả tool/dialogue. Claim `useful` hay `complete` của executor không tự động được xem là progress.
- `recommended_capability`, inferred workflow phase và `message_to_user_sent` không xuất hiện trong router state.
- `executor_error` được retry toàn episode tối đa một lần trên environment mới. Chỉ attempt cuối được ghi, kèm `attempt_count`, `retry_reason` và `first_attempt_error`; usage tính cả hai attempt.
- User simulator dùng cùng checkpoint và config cho mọi phương pháp.
- Fixed sequence được đóng băng trong config; không chọn lại trên test.
- Scenario/evaluator dùng upstream ToolSandbox, không có gold route trong public state.

Không dùng `--resume` để nối run v1/v2/v3/v4 vào run v5. Manifest 30 task và seed 42 được giữ nguyên để so sánh đúng cùng tập task; protocol/harness và run ID được tách riêng.


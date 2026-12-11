# ToolSandbox protocol v3 — thiết kế expert pool tự nhiên

## Nguyên tắc

- Tool được cấp theo công việc mà role có thể hoàn thành tự nhiên, không chia nhỏ chỉ để buộc tạo nhiều bước.
- Cho phép overlap read-only và normalization tool giữa các role.
- Chỉ các role có trách nhiệm mutation mới nhận mutation tool.
- Router vẫn chỉ chọn role hoặc `STOP`; benchmark không cung cấp gold workflow.

## Expert pool

### `clarification_specialist`

- Không có tool.
- Thu thập hoặc làm rõ thông tin chỉ người dùng mới có thể cung cấp.

### `personal_context_retriever`

- Personal read: `search_contacts`, `search_messages`, `search_reminder`.
- Temporal: `get_current_timestamp`, `timestamp_to_datetime_info`,
  `datetime_info_to_timestamp`, `shift_timestamp`, `timestamp_diff`.
- Có thể giải các truy vấn recency/date trên dữ liệu cá nhân; không mutation.

### `world_information_retriever`

- Location: `search_lat_lon`, `search_location_around_lat_lon`,
  `get_current_location`, `calculate_lat_lon_distance`.
- External information: `search_weather_around_lat_lon`, `search_stock`,
  `convert_currency`, `search_holiday`.
- Temporal/calculation: toàn bộ temporal tool cùng `unit_conversion` và
  `seconds_to_hours_minutes_seconds`.
- Không thay đổi device hoặc dữ liệu cá nhân.

### `device_state_recovery_specialist`

- Read device: các tool `get_*_status` và `get_current_location`.
- Mutate device: các tool `set_*_status`.
- Không thực hiện transaction của người dùng.

### `transactional_action_executor`

- Mutation: add/modify/remove contact, add/modify/remove reminder,
  `send_message_with_phone_number`.
- Personal read: search contact/message/reminder để xác định target trước mutation.
- Temporal normalization: toàn bộ temporal tool để tạo timestamp có evidence.
- Location resolution: location read tools để chuẩn hóa địa điểm cho reminder.
- Không tự sửa device state và không làm world research ngoài việc resolve tham số transaction.

### `outcome_verifier`

- Tất cả read-only personal, world, temporal, location và device tools.
- Không có transaction hoặc device mutation tool.
- Chỉ kiểm tra postcondition có thể quan sát được; không thay đổi world state.

## Failure state

`latest_failure` chỉ giữ lỗi chưa được supersede. Khi cùng tool được gọi thành công
sau đó, lỗi cũ không còn xuất hiện trong public state. Lịch sử đầy đủ vẫn còn trong
`tool_events` để audit.

## Metrics

Chỉ aggregate bốn metric do ToolSandbox trả về:

- `similarity`;
- `milestone_similarity`;
- `minefield_similarity`;
- `turn_count`.

Không chuyển continuous similarity thành pass/fail bằng threshold tự định nghĩa.

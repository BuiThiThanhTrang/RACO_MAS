# Thiết kế benchmark ScienceWorld cho dynamic executor routing

Trạng thái: bản thiết kế v1, chưa triển khai.

Protocol ID đề xuất: `scienceworld-v1`.

Phạm vi: end-to-end trajectory; chưa làm controlled recovery hoặc huấn luyện model.

## 1. Mục tiêu nghiên cứu

Mục tiêu của benchmark không phải tối đa hóa điểm ScienceWorld bằng mọi cách. Hệ thống
được thiết kế để so sánh công bằng các router khi chúng điều phối động cùng một pool
executor dị thể trên các task tương tác nhiều bước.

Câu hỏi chính:

1. Router có chọn đúng giữa executor theo miền khoa học và executor theo trạng thái xử
   lý hay không?
2. Dynamic routing có tạo trajectory phù hợp với từng task hơn fixed workflow hay không?
3. Feedback và observation mới có làm router đổi executor một cách hữu ích hay chỉ làm
   tăng call, lặp action và context?
4. Decision model nhanh, nhỏ có duy trì được chất lượng khi quyết định cục bộ được ghép
   thành episode dài hay không?
5. Dynamic routing có cải thiện success/reward, recovery hoặc efficiency so với single
   agent và fixed workflow trong cùng budget hay không?

Đơn vị được so sánh là **router policy**. Manifest, expert pool, mapping role-backbone,
prompt, environment, state projection, action budget và evaluator phải cố định giữa các
router.

## 2. Vì sao dùng ScienceWorld

ScienceWorld có 30 task type thuộc nhiều nhóm: matter/state change, chemistry, biology,
genetics, mechanics, measurement và electricity. Các task bao gồm trajectory ngắn,
trung bình và dài, đồng thời yêu cầu navigation, thu thập vật thể, setup, thí nghiệm,
quan sát, suy luận và sửa sai ở các thứ tự khác nhau.

Nguồn chính:

- repository: <https://github.com/allenai/ScienceWorld>;
- paper: <https://arxiv.org/abs/2203.07540>;
- danh sách task từ API: `ScienceWorldEnv.get_task_names()`.

ScienceWorld phù hợp hơn MBPP+ để quan sát dynamic routing vì mỗi executor action tạo
một environment transition mới. Một lỗi cục bộ có thể là detour, no-op, loop, lỗi có
thể phục hồi hoặc lỗi làm episode hết budget; không phải mọi failure đều được quyết
định bởi lần sinh artifact đầu tiên.

## 3. Bài học chuyển từ MBPP+ sang ScienceWorld

Các nguyên tắc giữ lại từ protocol v6:

- router chỉ chọn một executor hoặc `STOP`;
- router-first, không bootstrap bắt buộc;
- action space đầy đủ và có thứ tự cố định ở mọi decision point;
- mọi router thấy cùng public state và capability cards;
- executor không thấy raw output, confidence hoặc reasoning của router;
- evidence/artifact có version, provenance, freshness và visibility;
- full artifact được giữ trong ledger, projection giao model được bound và deduplicate;
- prompt và parser dùng schema version khớp nhau;
- malformed structured feedback không được line-fallback thành finding giả;
- `addressed_findings` chỉ là self-report để audit, không phải reward hoặc bằng chứng
  finding đã được xử lý;
- request log ghi exact delivered evidence và context trimming;
- harness không rollback hoặc cứu quyết định xấu của router;
- output cuối cùng và evaluation được tách khỏi online agent context.

Các giả định MBPP+ không được tái sử dụng:

- không có `CodeArtifact`, entry point hoặc candidate version;
- không có Base/Plus test transition;
- không có code-producing và review-only workflow cố định;
- không dùng code hash làm state identity;
- không coi observation text không đổi là bằng chứng chắc chắn rằng world state không
  đổi;
- không đưa domain/task label chính thức vào router state.

## 4. Phạm vi v1 và non-goals

ScienceWorld v1 chỉ hỗ trợ một agent loop tuần tự:

```text
public environment state
        -> router
        -> one executor or STOP
        -> optional environment action
        -> environment transition
        -> new public state
```

Chưa triển khai trong v1:

- parallel executor calls;
- multi-action plan execution không qua router;
- model training, fine-tuning hoặc RL;
- LLM-generated state summary;
- controlled recovery từ frozen states;
- oracle/gold-path guidance online;
- hidden-state hoặc reward feedback cho router/executor;
- strict enforcement rằng executor phải điền đủ optional feedback fields;
- automatic rollback về state cũ.

## 5. Dataset và manifest

### 5.1 Task coverage

Dùng đủ 30 task type chính thức thay vì chỉ chọn một nhóm nhỏ. Điều này tạo ra variation
thật sự cho router và tránh kết luận chỉ đúng với một workflow thí nghiệm.

Các nhóm phân tích offline:

| Domain group | Task tiêu biểu |
|---|---|
| Matter/Thermal | boil, melt, freeze, state change, melting point, thermometer |
| Chemistry | chemistry mix, secondary/tertiary paint mixing |
| Biology/Ecology | living/non-living, plant, animal, life stages, lifespan, growing |
| Genetics | known/unknown Mendelian genetics |
| Mechanics | inclined-plane angle và friction |
| Electricity | circuit, power source, conductivity |

Task group chỉ dùng để stratify manifest và phân tích. Không đưa field này vào online
router/executor payload.

### 5.2 Các manifest

Đề xuất ba manifest cố định:

| Manifest | Nội dung | Mục đích |
|---|---:|---|
| Smoke | 10 task type x 1 variation | kiểm tra cài đặt và contract |
| Pilot | 30 task type x 1 test variation = 30 episode | debug toàn protocol |
| Main | 30 task type x 5 test variations = 150 episode | comparison chính |

Mỗi manifest lưu:

- ScienceWorld package/repository version;
- ordered `(task_name, variation_index)`;
- official split;
- simplification string;
- environment step limit;
- manifest hash;
- seed dùng để chọn variation;
- task-group và oracle-length bucket chỉ trong metadata offline.

Không đổi variation theo method. Không dùng kết quả pilot để loại task khó khỏi main
manifest.

## 6. Expert pool

Pool kết hợp domain-specific executor và stage-specific executor. Mọi action luôn hiện
cho router; không có thứ tự role bắt buộc.

### 6.1 Domain-specific executors

| Executor ID | Role card tóm tắt | Backbone đề xuất |
|---|---|---|
| `matter_thermal` | Gia nhiệt, làm lạnh, chuyển pha, melting point và thermometer; chọn action dựa trên thiết bị và observation hiện có. | `Qwen/Qwen3-8B`, non-thinking |
| `chemistry_mixing` | Chọn chất, vật chứa và thứ tự trộn; theo dõi thành phần và sản phẩm đã quan sát. | `Qwen/Qwen3-8B`, non-thinking |
| `biology_ecology` | Living/non-living, plant/animal, life stage, lifespan, growing và genetics; chỉ chọn action kiểm chứng được trong environment. | `Qwen/Qwen3-8B`, non-thinking |
| `mechanics` | Thiết lập và thực hiện thí nghiệm góc/ma sát; chọn action giúp phân biệt giả thuyết. | `microsoft/Phi-4-mini-instruct` |
| `electricity` | Lắp mạch, nguồn điện và conductivity; kiểm tra component/connectivity trước khi thay đổi. | `microsoft/Phi-4-mini-instruct` |

### 6.2 Stage-specific executors

| Executor ID | Role card tóm tắt | Backbone đề xuất |
|---|---|---|
| `explorer_locator` | Chọn action tăng thông tin để tìm phòng, vật thể hoặc dụng cụ chưa thấy; tránh quay lại nơi đã kiểm tra khi không có bằng chứng mới. | `Qwen/Qwen3.5-4B`, non-thinking |
| `setup_collector` | Lấy, mang, mở, đặt và bố trí các vật thể đã xác định là cần; không tự thực hiện suy luận domain sâu. | `Qwen/Qwen3.5-4B`, non-thinking |
| `measurement_observer` | Chọn observation/phép đo giảm bất định; đọc kết quả hiện có trước khi đo lại. | `Qwen/Qwen3.5-4B`, non-thinking |
| `diagnose_recovery` | Sau invalid/no-effect/loop, chẩn đoán nguyên nhân từ public feedback và chọn action khác biệt để phục hồi. | `Qwen/Qwen3-8B`, non-thinking |
| `completion_verifier` | Kiểm tra public completion evidence; tạo verification findings và khuyến nghị router dừng hoặc chỉ ra điều kiện còn thiếu. | `microsoft/Phi-4-mini-instruct` |

`STOP` là router action, không phải executor.

### 6.3 Nguyên tắc backbone

- Chỉ dùng ba backbone family để hạn chế biến nhiễu.
- Mapping role-backbone được pin trong config và giống nhau ở mọi method.
- Domain-specific không đồng nghĩa phải dùng model fine-tune chuyên ngành. ScienceWorld
  dùng kiến thức elementary; instruction following, feedback use và action validity quan
  trọng hơn điểm QA chuyên ngành.
- Với `temperature: 0`, Qwen3/Qwen3.5 phải chạy non-thinking. Không lưu thinking content
  vào history.
- Raw resolved model/provider/revision phải được log cho từng call.

## 7. Router action space và capability cards

Thứ tự canonical:

```text
matter_thermal
chemistry_mixing
biology_ecology
mechanics
electricity
explorer_locator
setup_collector
measurement_observer
diagnose_recovery
completion_verifier
STOP
```

Capability card của mỗi action phải nêu:

- public input role nhận;
- role có sinh environment action hay feedback-only artifact;
- loại state/task mà role có lợi;
- precondition nếu có;
- step cost;
- hậu quả của output malformed/invalid;
- role không tự gọi role khác.

Capability card không chứa prompt output schema chi tiết và không mô tả một fixed route.
JEV, Luna, Clef, generative router và heuristic router phải nhận cùng card, wording và
thứ tự option.

Common typed-choice question đề xuất:

```text
Which executor should the multi-agent ScienceWorld workflow use next to maximize
task completion within the remaining interaction budget?
```

Instruction phải nêu observation/reward không đầy đủ không phải routing rule, review là
tùy chọn, và mỗi role chỉ nên được chọn khi có expected value cao nhất tại state hiện
tại.

## 8. Environment adapter

`ScienceWorldAdapter` là boundary duy nhất được gọi simulator. Interface tối thiểu:

```text
reset(task_name, variation_index, simplifications) -> PublicObservation
step(action_text) -> TransitionResult
finalize() -> PrivateEvaluation
close()
```

`PublicObservation` gồm:

```json
{
  "observation": "<current text observation>",
  "inventory": "<public inventory text>",
  "location": "<public location if available>",
  "visible_objects": ["<public referents>"],
  "action_templates": ["<public action template>"],
  "done": false
}
```

Không gửi toàn bộ global valid action-object combinations nếu danh sách này chứa object
không quan sát được hoặc làm context tăng quá lớn. Executor sinh một action text; adapter
thực hiện syntax/public-object validation trước khi gọi environment.

`TransitionResult` gồm public và private projection tách biệt:

```text
Public:
  executed, valid, observation, inventory, location, visible_objects,
  explicit_failure_kind, explicit_message, done

Private/offline only:
  raw reward, cumulative score, hidden world fingerprint, official info
```

Online model không thấy raw reward, cumulative score, gold path hoặc hidden object
state. Điều này ngăn reward trở thành một oracle subgoal detector và giữ router comparison
tập trung vào state/feedback tự nhiên.

## 9. State identity và transition semantics

Mỗi episode có:

- `decision_index`: tăng sau mỗi router decision;
- `executor_step`: tăng sau mỗi non-STOP executor action, kể cả invalid/feedback-only;
- `environment_step`: chỉ tăng khi adapter gửi action vào simulator;
- `state_version`: tăng sau mỗi simulator transition;
- `observable_fingerprint`: hash của public observation, inventory, location và visible
  object projection;
- `private_world_fingerprint`: optional offline audit, không public.

Không dùng `observable_fingerprint` một mình để kết luận action là no-op. Một transition
có thể đổi hidden state nhưng trả text giống nhau. Trạng thái action effect dùng theo
thứ tự:

1. simulator/API báo action invalid hoặc failure rõ ràng;
2. public state/inventory/location thay đổi;
3. private world fingerprint/reward delta chỉ dùng offline analysis;
4. nếu không đủ bằng chứng, ghi `effect=unknown`, không ép thành `no_effect`.

Harness không rollback state khi action xấu. Action hợp lệ nhưng làm giảm score vẫn được
giữ nguyên.

## 10. Executor output contract

Schema version: `scienceworld_action_v1`.

Mọi action-producing executor được prompt đúng schema parser hỗ trợ:

```json
{
  "action": "<one ScienceWorld action>",
  "intent": "<one short local objective>",
  "expected_effect": "<one short expected observable effect>",
  "addressed_findings": ["<optional finding_id>"]
}
```

Quy tắc:

- `action` là field bắt buộc để thực thi;
- mỗi call chỉ sinh một action;
- `intent` và `expected_effect` được bound theo ký tự;
- plain-text action fallback có thể được chấp nhận để không biến schema compliance thành
  năng lực chính, nhưng phải log `structured_output_valid=false`;
- action không parse được tạo `contract_failure`, tốn một executor step và không gọi
  environment;
- `addressed_findings` optional, deduplicate và chỉ log self-report;
- harness không dùng acknowledgment để thay đổi route, score hoặc freshness.

`completion_verifier` là feedback-only trong v1. Nó không gửi environment action và trả:

```json
{
  "recommend_stop": true,
  "findings": ["<scienceworld_feedback_v1 records>"]
}
```

Router vẫn phải chọn `STOP` ở decision tiếp theo. Recommendation không tự terminate.

`diagnose_recovery` vừa sinh action vừa có thể sinh tối đa hai findings. Nếu findings
malformed nhưng action parse được, action vẫn được thực thi; feedback bị bỏ và ghi
`feedback_contract_failure`. Optional metadata không được chặn một action hợp lệ.

## 11. Feedback schema và prompt alignment

Schema version: `scienceworld_feedback_v1`.

```json
{
  "finding_id": "recovery-12-1",
  "category": "navigation | setup | domain_reasoning | measurement | invalid_action | no_progress | completion",
  "claim": "<one-sentence finding>",
  "severity": "blocking | major | minor",
  "observation": "<public evidence supporting the finding>",
  "expected_behavior": "<what should happen next or what condition is required>",
  "actual_behavior": "<what happened, or null>",
  "trigger_condition": "<public state condition exposing the issue>",
  "repair_constraint": "<high-level constraint; no multi-step solution>",
  "state_class": "<relevant public state class, or null>",
  "evidence_ref": {
    "state_version": 12,
    "transition_index": 11
  },
  "confidence": "low | medium | high"
}
```

Contract rules:

- prompt liệt kê đúng toàn bộ field parser giữ lại;
- field thiếu bằng chứng dùng `null`, không bịa hidden state/reward/gold path;
- tối đa 2 finding/call;
- tối đa 240 ký tự/text field;
- full raw output và full normalized artifact được giữ trong ledger;
- projection giao router/executor deduplicate claim và bound theo config;
- structured JSON malformed fail-closed cho phần findings, không line parse;
- finding là `agent_assessment`, không phải simulator truth;
- field coverage và raw JSON validity được báo cáo tách biệt.

V1 không giữ compatibility contract cũ vì chưa có completed ScienceWorld run. Do đó
không cần lặp lại `core_v1/extended_v2`; chỉ có một schema được pin đồng thời ở config,
prompt và parser.

## 12. Artifact ledger và freshness

Các artifact kind:

| Kind | Producer | Scope | Public online |
|---|---|---|---:|
| `environment_transition` | adapter | state | Có, bounded |
| `diagnostic_findings` | diagnose/recovery | state | Có, bounded |
| `verification_findings` | completion verifier | state | Có, bounded |
| `action_proposal` | action executor | state | Metadata; raw output trong audit |
| `generation_failure` | harness | state | Có |
| `rejected_action` | harness | state | Có |
| `private_evaluation` | environment/evaluator | episode | Không |

State-scoped finding fresh khi `input_state_version == current_state_version`. Sau một
environment transition, finding cũ trở thành stale metadata; content không tự được giao
cho executor tiếp theo. Hai lý do:

- advice trước transition có thể không còn đúng;
- bounded recent events đã giữ đủ provenance để router biết vừa có recovery/verification.

Không dùng LLM để tóm tắt artifact. Full ledger không bị sửa khi projection bị truncate.

## 13. Public router state

Payload chuẩn:

```json
{
  "protocol_version": "scienceworld-v1",
  "task": {
    "episode_id": "<manifest id>",
    "instruction": "<natural-language task instruction>"
  },
  "current_state": {
    "state_version": 12,
    "observation": "<bounded current observation>",
    "inventory": "<bounded inventory>",
    "location": "<public location>",
    "visible_objects": ["..."],
    "latest_transition": {},
    "artifacts": {},
    "role_progress": {},
    "recent_events": [],
    "terminal": false
  },
  "agent_profiles": {},
  "budget": {},
  "constraints": {
    "allowed_actions": ["...", "STOP"]
  }
}
```

Router không thấy:

- official task name/category nếu field này không nằm trong natural instruction;
- variation split/index;
- reward hoặc cumulative score;
- hidden world/object state;
- gold path/oracle action;
- executor prompt/schema details;
- raw output/reasoning/confidence của executor trước;
- private metric hoặc result của method khác.

## 14. Executor context và context budget

Executor nhận nhiều action-level detail hơn router nhưng vẫn chỉ là public state:

1. natural task instruction;
2. current observation, inventory, location, visible objects;
3. bounded recent transitions;
4. latest fresh diagnostic/verification findings;
5. role progress;
6. action templates;
7. optional repeated-action summary.

Không truyền toàn bộ raw transcript. `recent_event_limit` mặc định 8. Observation cũ
được giữ dưới dạng exact bounded event, không dùng LLM summary.

Context packer ưu tiên giữ:

- task instruction;
- current observation/inventory;
- current fresh findings;
- last invalid/no-effect feedback;
- remaining budget.

Khi quá cap, lần lượt bỏ oldest recent events, truncate observation cũ, truncate text
field trong stale metadata. Nếu critical current state vẫn vượt cap, trả
`context_budget_exceeded` trước model call và tính một executor failure theo protocol.

## 15. Role progress

Mỗi role giữ:

```json
{
  "calls": 0,
  "contract_failures": 0,
  "invalid_actions": 0,
  "explicit_no_effects": 0,
  "repeated_actions": 0,
  "feedback_artifacts": 0,
  "consecutive_no_progress": 0,
  "last_result": null
}
```

`semantic_delta` online là một tín hiệu thận trọng:

- true khi public observation/inventory/location thay đổi hoặc fresh bounded evidence
  artifact mới được tạo;
- false cho malformed output, rejected action, exact repeated action trong cùng public
  state hoặc duplicate findings;
- unknown khi simulator transition không có public evidence đủ mạnh.

Private reward/world delta được dùng offline để kiểm tra độ chính xác của heuristic
semantic delta, không feed ngược online.

## 16. Budget và termination

Đề xuất pilot/main protocol:

| Budget | Giá trị mặc định |
|---|---:|
| `max_executor_steps` | 30 |
| `max_environment_steps` | 30 |
| `max_router_decisions` | 31, gồm quyết định STOP cuối |
| `max_wall_time_seconds` | 900 |
| action executor output | 256 token |
| recovery/domain output | 512 token |
| verifier output | 512 token |

Mọi non-STOP executor selection tốn một executor step. Feedback-only verifier cũng tốn
một step nhưng không tốn environment step. Invalid/malformed action tốn executor step và
không tốn environment step. `STOP` miễn phí.

Termination reasons:

- `router_stop_success` hoặc `router_stop_incomplete`;
- `environment_done`;
- `executor_budget_exhausted`;
- `environment_budget_exhausted`;
- `wall_time_exhausted`;
- `router_budget_violation`;
- `environment_error`.

Ở zero executor budget, router vẫn thấy full action space. Chọn executor được log là bad
decision và không thực thi; chọn STOP hợp lệ.

## 17. Workflows so sánh

### E1: Single agent

- Backbone: `Qwen/Qwen3-8B`, non-thinking.
- Nhận cùng public state và action templates.
- Sinh một environment action mỗi step hoặc STOP.
- Không có hidden retry, planner hay reviewer ngoài protocol.

### E2: Fixed heterogeneous workflow

Fixed baseline phải đủ mạnh nhưng không được dynamic theo state.

1. Chọn một domain executor đúng một lần bằng deterministic keyword mapping từ natural
   task instruction. Mapping được pin và dùng cho mọi method analysis; không dùng hidden
   task label.
2. Lặp sequence:

```text
explorer_locator
-> setup_collector
-> assigned_domain_executor
-> measurement_observer
-> assigned_domain_executor
-> completion_verifier
```

3. Nếu verifier chưa khuyến nghị stop, bắt đầu cycle tiếp theo. Không tự chèn recovery
   theo state; có thể cấu hình một recovery slot cố định sau mỗi cycle như budget
   ablation riêng.

E2 được phép dừng sớm khi environment báo done hoặc verifier recommendation ở slot cố
định. Nó không được gọi domain expert khác.

### E3: Dynamic routing

- Router-first từ state ban đầu.
- Full 11-action space tại mọi decision.
- Router có thể skip, repeat hoặc chuyển giữa domain/stage executors.
- Harness chỉ validate, execute deterministic transition, log và enforce safety budget.

Router comparison chính:

- heuristic;
- JEV;
- Luna Decisions;
- Clef nếu endpoint/checkpoint được pin và ổn định;
- generative LLM-as-router;
- proposed router sau khi baseline analysis hoàn tất.

Không dùng Laya trong experiment family mới.

## 18. Fair-comparison contract

Giữ cố định:

- manifest và order;
- ScienceWorld version/simplifications;
- executor pool và role-backbone mapping;
- executor prompt/schema;
- router capability-card wording/order;
- public/private state boundary;
- decoding và output cap;
- action/environment/wall-time budget;
- context projection và artifact caps;
- seed và runtime;
- final scoring rule.

Router cost/latency được đo riêng nhưng tính vào full-system efficiency. Router không tốn
executor step, giống MBPP+, nhưng mỗi router decision được log.

## 19. Evaluation và metrics

### 19.1 Primary quality

- official final normalized score;
- success rate (`final_score == 100` theo standard protocol);
- mean maximum score reached;
- score AUC theo environment step, offline;
- success/reward theo task domain;
- success/reward theo short/medium/long oracle-length bucket.

Raw score/reward chỉ xuất hiện trong private evaluation/log, không online state.

### 19.2 Routing behavior

- executor utilization;
- role transition matrix;
- unique role-sequence count;
- normalized trajectory diversity;
- domain-role selection theo offline task group;
- stage/domain switch rate;
- repeated role/action rate;
- invalid decision và zero-budget violation;
- premature STOP;
- steps đến first environment action;
- verifier recommendation acceptance/rejection.

Không mặc định coi entropy cao hoặc trajectory đa dạng là tốt. Các metric này chỉ có ý
nghĩa khi đi cùng task reward/efficiency.

### 19.3 Recovery

Một end-to-end recovery opportunity được tạo offline khi có một trong:

- invalid/rejected action;
- explicit simulator failure;
- repeated action trong cùng public state;
- private score giảm;
- ba executor step liên tiếp không có public hoặc private progress.

Recovery thành công khi trong `k=3` environment transitions tiếp theo:

- task hoàn thành; hoặc
- official score tăng cao hơn thời điểm opportunity; hoặc
- private world distance/progress signal được pin trước tăng, nếu API hỗ trợ ổn định.

Metric:

- recovery opportunities;
- recovered opportunities;
- recovery rate;
- steps-to-recovery;
- executor đầu tiên sau failure;
- recovery rate theo router/task domain/failure kind.

Định nghĩa này chỉ dùng offline evaluation. Nó không tạo controlled-recovery benchmark
và không feed oracle signal cho agent.

### 19.4 Feedback/handoff

- raw JSON validity;
- normalized field coverage;
- contract failure rate;
- finding duplicate rate;
- findings generated/delivered/truncated;
- `addressed_findings` acknowledgment rate;
- action/reward delta sau fresh finding;
- stale-finding selection;
- context trimming và delivered-evidence audit.

Không kết luận feedback đã được dùng hiệu quả chỉ vì finding ID được acknowledged.

### 19.5 Efficiency

- router/executor calls;
- input/output tokens;
- environment steps;
- wall time và provider-reported cost;
- cost per success;
- calls/tokens per score point;
- fraction step dành cho feedback-only executor.

## 20. Logging

```text
runs/scienceworld/<run-id>/
  config.json
  manifest.json
  public_trace.jsonl
  private_eval.jsonl
  metrics.json
  errors.json
  episodes/<episode-id>/
    states.jsonl
    decisions.jsonl
    trajectory.jsonl
    artifacts.jsonl
    requests.jsonl
    role_progress.json
    final.json
```

`public_trace.jsonl` không chứa reward, score, hidden state hoặc gold path.
`private_eval.jsonl` không được feed vào online router/executor. Request log redact API
credentials nhưng giữ messages, resolved model, usage, delivered-evidence refs và
trimming metadata.

## 21. Cấu hình đề xuất

```yaml
run_name: scienceworld_main
output_dir: runs/scienceworld

dataset:
  name: scienceworld
  version: <pinned-version>
  split: test
  manifest: manifests/scienceworld_main150.json
  simplifications: ""
  seed: 42

protocol:
  version: scienceworld-v1
  action_schema: scienceworld_action_v1
  feedback_schema: scienceworld_feedback_v1
  recent_event_limit: 8
  max_delivered_findings: 2
  max_finding_chars: 240
  expose_online_reward: false

budget:
  max_executor_steps: 30
  max_environment_steps: 30
  max_router_decisions: 31
  max_wall_time_seconds: 900

expert_pool:
  matter_thermal: {checkpoint: Qwen/Qwen3-8B, thinking: false}
  chemistry_mixing: {checkpoint: Qwen/Qwen3-8B, thinking: false}
  biology_ecology: {checkpoint: Qwen/Qwen3-8B, thinking: false}
  mechanics: {checkpoint: microsoft/Phi-4-mini-instruct}
  electricity: {checkpoint: microsoft/Phi-4-mini-instruct}
  explorer_locator: {checkpoint: Qwen/Qwen3.5-4B, thinking: false}
  setup_collector: {checkpoint: Qwen/Qwen3.5-4B, thinking: false}
  measurement_observer: {checkpoint: Qwen/Qwen3.5-4B, thinking: false}
  diagnose_recovery: {checkpoint: Qwen/Qwen3-8B, thinking: false}
  completion_verifier: {checkpoint: microsoft/Phi-4-mini-instruct}
```

Exact endpoint/provider/revision phải được pin sau khi pilot xác nhận model availability.

## 22. Kiến trúc code đề xuất

Không nhét ScienceWorld vào MBPP contracts hiện tại. Tạo package riêng và chỉ tái sử
dụng infrastructure chung:

```text
src/routerlab/scienceworld/
  contracts.py
  dataset.py
  environment.py
  capabilities.py
  prompts.py
  parsing.py
  executors.py
  artifacts.py
  workflows.py
  metrics.py
  logging.py
```

Tái sử dụng sau khi tách abstraction tối thiểu nếu cần:

- `ModelClient` và usage accounting;
- generative router/decision-model registry/adapters;
- deterministic context packing pattern;
- artifact provenance/bounded projection pattern;
- run directory và JSONL writer.

Không thay đổi hành vi MBPP+ để phục vụ ScienceWorld. Shared code chỉ được extract khi
hai domain có contract thực sự giống nhau.

## 23. Regression tests bắt buộc

1. Router/executor không nhận reward, score, hidden state hoặc gold path.
2. Mọi router nhận cùng ordered action space/capability cards.
3. Prompt action/feedback schema trùng parser schema được pin trong config.
4. Malformed findings fail-closed và không tạo finding giả.
5. Valid action vẫn được thực thi nếu optional findings malformed.
6. Full artifact không đổi khi delivered projection bị deduplicate/truncate.
7. Stale state finding không tự động được giao sau transition.
8. Router raw output không đi vào executor context.
9. Invalid/repeated/malformed action được charge đúng budget.
10. STOP miễn phí và không bị action mask.
11. Observable text không đổi không tự động bị gắn no-op khi simulator effect chưa rõ.
12. Fixed và dynamic workflows dùng cùng environment adapter/expert pool.
13. Manifest order/hash giống nhau giữa methods.
14. Private final evaluation không xuất hiện trong public trace.

## 24. Pilot gate trước khi chạy comparison lớn

Chỉ chạy main150 sau khi pilot30 đạt các điều kiện:

- environment/setup chạy đủ 30 task type;
- mỗi backbone endpoint có resolved model đúng;
- valid environment-action rate của mỗi action-producing role đạt ít nhất 90% trên
  state phù hợp với role;
- structured action parse rate đạt ít nhất 90%, hoặc fallback được log ổn định;
- không có reward/hidden-state leakage;
- ít nhất single agent hoặc fixed workflow có non-zero success ở nhiều hơn một domain;
- context-budget và environment crash rate dưới 2%;
- router trace, executor request và artifact provenance audit được bằng episode log.

Nếu mọi method gần 0, không chạy thêm router. Trước tiên tăng năng lực executor hoặc giảm
task scope theo rule được pin, vì router không thể bù capability mà pool không có.

## 25. Kết luận thiết kế

ScienceWorld v1 giữ router contract đơn giản: chọn một role hoặc STOP. Độ đa dạng đến từ
pool lai domain/stage, stateful environment và task coverage 30 loại, không đến từ việc
thêm nhiều controller rule. Artifact-first feedback được giữ concise, versioned,
freshness-aware và auditable; schema prompt/parser được khóa cùng version để tránh lỗi
đã gặp ở MBPP+.

Thiết kế cho phép trả lời trực tiếp câu hỏi nghiên cứu: dynamic router có nhận biết được
khi nào cần chuyên gia domain, khi nào cần exploration/setup/measurement/recovery, và
việc chuyển role theo state có tạo giá trị vượt một workflow cố định trong cùng expert
pool và budget hay không.

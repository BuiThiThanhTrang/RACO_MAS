from __future__ import annotations

import json
from pathlib import Path

import pytest

from routerlab.toolsandbox.config import load_config
from routerlab.toolsandbox.continuation import executor_continuation
from routerlab.toolsandbox.contracts import (
    ACTIONS,
    ALL_AGENT_TOOLS,
    Artifact,
    EpisodeState,
    ROLE_TOOLS,
)
from routerlab.toolsandbox.currency import PROVIDER_HOST, install_currency_converter5, parse_converted_amount
from routerlab.toolsandbox.evaluator import aggregate
from routerlab.toolsandbox.parsing import parse_artifact
from routerlab.toolsandbox.policies import BaselinePolicy
from routerlab.toolsandbox.prompts import CARDS
from routerlab.toolsandbox.workflow import (
    _dispatch,
    _emit_final_response,
    _is_immediate_user_question,
    _router_payload,
    run_episode,
    run_episode_with_retry,
)


def test_tools_are_partitioned_by_capability():
    assert ROLE_TOOLS["clarification_specialist"] == set()
    assert "send_message_with_phone_number" in ROLE_TOOLS["transactional_action_executor"]
    assert "send_message_with_phone_number" not in ROLE_TOOLS["outcome_verifier"]
    assert "datetime_info_to_timestamp" in ROLE_TOOLS["transactional_action_executor"]
    assert "search_reminder" in ROLE_TOOLS["transactional_action_executor"]
    assert "get_current_timestamp" in ROLE_TOOLS["personal_context_retriever"]
    assert "search_weather_around_lat_lon" in ROLE_TOOLS["outcome_verifier"]
    assert "add_reminder" not in ROLE_TOOLS["outcome_verifier"]
    assert "set_wifi_status" in ROLE_TOOLS["device_state_recovery_specialist"]
    assert len(ALL_AGENT_TOOLS) == 33


def test_artifact_parser_requires_explicit_status():
    value = parse_artifact(
        json.dumps({
            "artifact_type": "retrieval_report", "status": "useful",
            "observations": ["contact found"], "resolved_requirements": ["recipient"],
            "unresolved_requirements": [], "recommended_capability": "transactional_action",
            "message_to_user": None, "confidence": 0.8,
        }),
        "personal_context_retriever", artifact_id="artifact-1", evidence_refs=("tool-1",),
    )
    assert value.evidence_refs == ("tool-1",)
    assert not hasattr(value, "recommended_capability")
    with pytest.raises(ValueError):
        parse_artifact("{}", "personal_context_retriever", artifact_id="x", evidence_refs=())


@pytest.mark.parametrize("tool_limit", [1, 4])
@pytest.mark.parametrize("journal", [False, True])
def test_invalid_artifact_gets_one_format_retry_without_reexecuting_tools(tool_limit, journal):
    from time import monotonic

    role = "transactional_action_executor"
    call = {"id": "call-1", "name": "remove_contact", "arguments": {"person_id": "test"}}

    def response(text, calls=(), finish="stop"):
        return {
            "text": text, "tool_calls": calls, "finish_reason": finish, "reasoning_tokens": 0,
            "usage": {"output_tokens": 10}, "assistant_message": {"role": "assistant", "content": text},
        }

    class Executor:
        def __init__(self):
            self.requests = []
            self.outputs = iter([
                response("", [call], "tool_calls"),
                response("<tool_call>remove_contact</tool_call>"),
                response(json.dumps({
                    "artifact_type": "capability_report", "status": "complete",
                    "observations": ["Contact removed."], "resolved_requirements": [],
                    "unresolved_requirements": [], "confidence": 1, "message_to_user": None,
                })),
            ])

        def call(self, messages, **options):
            self.requests.append((list(messages), options))
            return next(self.outputs)

    class Environment:
        def __init__(self):
            self.executed = []

        def tool_schemas(self, role):
            return [{"name": "remove_contact"}]

        def execute_tool_calls(self, role, calls, *, start_index):
            self.executed.extend(calls)
            return [{
                "event_id": "tool-1", "tool": "remove_contact", "arguments": call["arguments"],
                "mutation": True, "result": "ok",
            }]

        def dialogue(self):
            return []

    config = {
        "expert_pool": {role: "expert"},
        "models": {"expert": {"structured_artifacts": True}},
        "budget": {"max_executor_steps": 8, "max_tool_calls": 12, "max_tool_calls_per_dispatch": tool_limit},
        "output_caps": {"executor": 2048},
        "requests": {"executor_timeout_seconds": 10},
    }
    if journal:
        config["workflow"] = {"executor_context": "journal_v1"}
    executor, environment = Executor(), Environment()
    state = EpisodeState("task", ())
    state.dialogue = [{"role": "user", "content": "first user request"}] + [
        {"role": "user", "content": f"later message {i}"} for i in range(16)
    ]
    result = _dispatch(role, state, environment, executor, None, config, monotonic() + 10)

    assert environment.executed == [call]
    assert len(executor.requests) == 3
    first, second, retry = executor.requests
    assert first[1]["tools"] and "response_format" not in first[1]
    assert bool(second[1]["tools"]) == (tool_limit > 1)
    assert retry[1]["tools"] is None
    assert retry[1]["response_format"]["json_schema"]["strict"] is True
    assert retry[1]["extra_body"]["reasoning"] == {"enabled": False}
    assert "Tool use for this dispatch is finished" in retry[0][0]["content"]
    assert "previous response could not be parsed" in retry[0][0]["content"]
    assert retry[0][-1]["role"] == "tool"
    assert result["artifact"]["evidence_refs"] == ("tool-1",)
    assert result["usage"]["output_tokens"] == 30
    assert result["artifact_failures"][0]["raw_output"] == "<tool_call>remove_contact</tool_call>"
    payload = json.loads(first[0][1]["content"])
    if journal:
        assert payload["context_mode"] == "journal_v1"
        assert payload["initial_user_request"] == "first user request"
        assert payload["tool_journal"] == []
        assert "current_state" not in payload
        assert state.tool_events[0]["step"] == 1
        resumed = executor_continuation(state, role)
        assert resumed["continuation"]["previous_tool_event_ids"] == ["tool-1"]
        assert resumed["tool_journal"][0]["tool"] == "remove_contact"
    else:
        assert "current_state" in payload
        assert "context_mode" not in payload
        assert "step" not in state.tool_events[0]


def test_executor_continuation_keeps_order_latest_observation_and_transaction_inputs():
    tx = "transactional_action_executor"
    device = "device_state_recovery_specialist"
    state = EpisodeState("task", ())
    state.artifacts = [
        Artifact("a1", "capability_report", tx, "infeasible", evidence_refs=("tool-2",)),
        Artifact("a2", "capability_report", device, "complete", observations=("cellular is on",)),
    ]
    state.step_evidence = [
        {"step": 1, "role": tx, "artifact_id": "a1"},
        {"step": 2, "role": device, "artifact_id": "a2"},
    ]

    def add(tool, *, role=device, step=2, arguments=None, result=None, error=None):
        state.tool_events.append({
            "tool": tool, "event_id": f"tool-{len(state.tool_events) + 1}",
            "source_role": role, "step": step, "arguments": arguments or {},
            "result": result, "error": error, "mutation": tool.startswith(("set_", "send_")),
        })

    add("search_contacts", role=tx, step=1, result="recipient phone")
    add("send_message_with_phone_number", role=tx, step=1,
        arguments={"phone_number": "+123", "content": "Call me"},
        error="ConnectionError: Cellular service is not enabled")
    add("set_cellular_service_status", arguments={"on": True})
    add("set_cellular_service_status", arguments={"on": False})
    add("get_cellular_service_status", result=False)
    add("set_cellular_service_status", arguments={"on": True}, error="PermissionError")
    for _ in range(13):
        add("get_current_timestamp", result=0)
    add("search_weather_around_lat_lon", result="a" * 2001)

    view = executor_continuation(state, tx)
    assert view["observed_device_state"]["cellular_service"] == {
        "value": False, "source": "tool_read", "event_id": "tool-5",
    }
    assert view["observed_device_state"]["wifi"]["value"] is None
    assert view["continuation"] == {
        "previous_dispatch_step": 1, "previous_report_id": "a1",
        "previous_tool_event_ids": ["tool-1", "tool-2"],
    }
    journal = view["tool_journal"]
    assert len(journal) == 15
    assert [row["event_id"] for row in journal[:3]] == ["tool-1", "tool-2", "tool-5"]
    assert journal[1]["outcome"] == "error"
    assert journal[1]["arguments"]["content"] == "Call me"
    assert journal[2]["result"] == "False"
    assert journal[-2]["result"] == "0"
    assert journal[-1]["result_truncated"] is True
    assert len(journal[-1]["result"]) == 2000
    assert view["agent_reports"][-1]["observations"] == ["cellular is on"]

    add("set_low_battery_mode_status", arguments={"on": True})
    after_low_battery = executor_continuation(state, tx)["observed_device_state"]
    assert after_low_battery["wifi"] == {
        "value": False, "source": "write_side_effect", "event_id": "tool-21",
    }
    assert after_low_battery["low_battery_mode"]["source"] == "successful_write"
    add("set_low_battery_mode_status", arguments={"on": False})
    assert executor_continuation(state, tx)["observed_device_state"]["wifi"] == after_low_battery["wifi"]


def test_currency_converter5_response_parser():
    response = {
        "status": "success",
        "rates": {"CNY": {"rate": "7.12", "rate_for_amount": "14581.76"}},
    }
    assert parse_converted_amount(response, "cny") == 14581.76
    with pytest.raises(RuntimeError, match="not subscribed"):
        parse_converted_amount({"message": "not subscribed"}, "CNY")


def test_aggregate_uses_original_toolsandbox_metrics_and_reads_legacy_rows():
    report = aggregate([
        {
            "similarity": 0.8,
            "milestone_similarity": 0.8,
            "minefield_similarity": 0.0,
            "turn_count": 4,
        },
        {
            "official_similarity": 0.2,
            "milestone_similarity": 1.0,
            "minefield_similarity": 1.0,
            "turn_count": 6,
            "task_success": False,
        },
    ])
    assert report == {
        "episodes": 2,
        "similarity": 0.5,
        "milestone_similarity": 0.9,
        "minefield_similarity": 0.5,
        "turn_count": 5.0,
    }


def test_currency_converter5_keeps_upstream_tool_contract(monkeypatch):
    pytest.importorskip("tool_sandbox")
    from tool_sandbox.tools import rapid_api_search_tools as upstream

    install_currency_converter5()
    captured = {}

    def fake_request(*, url, params, headers):
        captured.update(url=url, params=params, headers=headers)
        return {"status": "success", "rates": {"CNY": {"rate_for_amount": "14581.76"}}}

    monkeypatch.setattr(upstream, "rapid_api_get_request", fake_request)
    assert upstream.convert_currency(2048, "USD", "CNY") == 14581.76
    assert captured["params"] == {"format": "json", "from": "USD", "to": "CNY", "amount": 2048}
    assert captured["headers"] == {"X-RapidAPI-Host": PROVIDER_HOST}
    assert upstream.convert_currency.__name__ == "convert_currency"
    assert upstream.convert_currency.is_tool is True


def test_currency_converter5_trace_is_visible_to_official_evaluator(monkeypatch):
    pytest.importorskip("tool_sandbox")
    from routerlab.toolsandbox.official import OfficialEnvironment, load_named_scenarios
    from tool_sandbox.tools import rapid_api_search_tools as upstream

    install_currency_converter5()
    monkeypatch.setattr(
        upstream,
        "rapid_api_get_request",
        lambda **_: {
            "status": "success",
            "rates": {"CNY": {"rate_for_amount": "14581.76"}},
        },
    )
    environment = OfficialEnvironment(load_named_scenarios(42), "convert_currency")
    before = environment.evaluate().milestone_similarity
    events = environment.execute_tool_calls(
        "world_information_retriever",
        [{
            "id": "call_currency",
            "name": "convert_currency",
            "arguments": {
                "amount": 2048,
                "from_currency_code": "USD",
                "to_currency_code": "CNY",
            },
        }],
        start_index=0,
    )
    after = environment.evaluate().milestone_similarity
    assert events[0]["error"] is None
    assert after > before


def test_fixed_policy_is_bounded_and_not_oracle():
    policy = BaselinePolicy("fixed", ["personal_context_retriever", "outcome_verifier", "STOP"])
    state = type("State", (), {"executor_steps": 0})()
    payload = {"budget": {"executor_steps_remaining": 5}}
    first = policy.select(payload, state, 0)
    assert first["action"] == "personal_context_retriever"
    assert first["action"] in ACTIONS


def test_public_state_exposes_deterministic_issues_and_compact_events():
    state = EpisodeState(task_id="task", categories=("cat",))
    state.artifacts.append(Artifact(
        artifact_id="artifact-1", artifact_type="capability_report",
        producer="transactional_action_executor", status="useful",
    ))
    state.tool_events.append({
        "event_id": "tool-1", "source_role": "transactional_action_executor",
        "tool": "send_message_with_phone_number", "arguments": {"phone_number": "123"},
        "error": "ConnectionError: Wi-Fi is disabled",
    })
    state.step_evidence.append({
        "step": 1, "role": "transactional_action_executor",
        "execution_status": "failed", "progress": "failed",
        "state_delta": {"new_tool_evidence": 0, "successful_mutations": 0},
        "evidence_refs": [], "issue_event_refs": ["tool-1"],
    })
    public = state.public(8, 12)
    assert public["protocol_version"] == "toolsandbox-routing-v5"
    issue = public["current_state"]["active_issues"][0]
    assert issue["source_role"] == "transactional_action_executor"
    assert issue["error_type"] == "ConnectionError"
    assert public["recent_events"][-1]["issue_event_refs"] == ["tool-1"]
    assert public["coordination"]["no_progress_streak"] == 1
    assert "tool_events" not in public
    assert "action_ledger" not in public
    assert "latest_outcome" not in public
    assert "message_to_user_sent" not in json.dumps(public)

    state.tool_events.append({
        "event_id": "tool-2", "source_role": "transactional_action_executor",
        "tool": "send_message_with_phone_number", "arguments": {"phone_number": "123"},
        "error": None,
    })
    assert state.public(8, 12)["current_state"]["active_issues"] == []
    evidence = state.public(8, 12)["current_state"]["evidence"]
    assert evidence[-1]["event_id"] == "tool-2"


def test_router_and_executor_receive_distinct_minimal_views():
    state = EpisodeState(task_id="task", categories=("cat",))
    state.artifacts.append(Artifact(
        artifact_id="artifact-1", artifact_type="capability_report",
        producer="outcome_verifier", status="complete",
        message_to_user="Done.",
    ))
    router_view = state.public(8, 12)
    executor_view = state.executor_public("outcome_verifier", 8, 12, 4)
    assert router_view["coordination"]["final_response_ready"] is True
    assert router_view["coordination"]["final_response_artifact_id"] == "artifact-1"
    assert "allowed_actions" in router_view
    assert "allowed_actions" not in executor_view
    assert executor_view["selected_role"] == "outcome_verifier"
    assert executor_view["budget"]["tool_calls_this_dispatch"] == 4


def test_evidence_only_router_keeps_tool_results_but_omits_executor_claims():
    class Environment:
        def available_capabilities_by_role(self):
            return {"device_state_recovery_specialist": ["device_state_write"]}

    state = EpisodeState(task_id="task", categories=())
    state.artifacts.append(Artifact(
        artifact_id="artifact-1", artifact_type="capability_report",
        producer="device_state_recovery_specialist", status="complete",
        observations=["Wi-Fi is on"], unresolved_requirements=["Search stock"],
        message_to_user="Network restored", confidence=1.0,
    ))
    state.tool_events.extend([
        {"event_id": "tool-1", "tool": "get_wifi_status", "result": "False"},
        {"event_id": "tool-2", "tool": "search_stock", "error": "ConnectionError: Wi-Fi is off"},
    ])
    state.step_evidence.append({
        "step": 1, "role": "device_state_recovery_specialist",
        "artifact_id": "artifact-1", "executor_reported_status": "complete",
        "execution_status": "success", "progress": "state_changed",
        "state_delta": {"new_tool_evidence": 1, "successful_mutations": 0,
                        "dialogue_turns_added": 0, "reported_requirements_added": 1},
        "evidence_refs": ["tool-1"], "issue_event_refs": ["tool-2"],
        "final_response_candidate": True, "message_delivery": "internal_candidate",
    })
    config = {
        "budget": {"max_executor_steps": 8, "max_tool_calls": 12},
        "workflow": {"router_state": "evidence_only"},
    }
    view = _router_payload(state, Environment(), config)
    config["workflow"]["executor_context"] = "journal_v1"
    assert view == _router_payload(state, Environment(), config)
    assert set(view["current_state"]) == {"evidence", "active_issues"}
    assert view["current_state"]["evidence"][0]["result"] == "False"
    assert view["current_state"]["active_issues"][0]["event_id"] == "tool-2"
    event = view["recent_events"][0]
    assert "executor_reported_status" not in event
    assert "reported_requirements_added" not in event["state_delta"]
    assert event["evidence_refs"] == ["tool-1"]
    assert view["coordination"]["final_response_ready"] is True
    assert "final_response_artifact_id" not in view["coordination"]
    assert "device_state_recovery_specialist" in view["available_capabilities_by_role"]
    assert view["budget"] == {"executor_steps_remaining": 8, "tool_calls_remaining": 12}
    assert state.executor_public("outcome_verifier", 8, 12, 7)["current_state"]["artifacts"][0][
        "final_response_candidate"
    ] == "Network restored"


def test_only_clarification_questions_are_immediate_and_stop_emits_once():
    clarification = Artifact(
        artifact_id="artifact-1", artifact_type="capability_report",
        producer="clarification_specialist", status="needs_input",
        message_to_user="Which location?",
    )
    candidate = Artifact(
        artifact_id="artifact-2", artifact_type="capability_report",
        producer="world_information_retriever", status="complete",
        message_to_user="The temperature is 20 C.",
    )
    assert _is_immediate_user_question("clarification_specialist", clarification)
    assert not _is_immediate_user_question("world_information_retriever", candidate)

    class FakeEnvironment:
        def __init__(self):
            self.messages = []

        def add_agent_message(self, content):
            self.messages.append(content)

        def dialogue(self):
            return [{"role": "assistant", "content": value} for value in self.messages]

    environment = FakeEnvironment()
    state = EpisodeState(task_id="task", categories=("cat",))
    state.artifacts.extend([clarification, candidate])
    state.emitted_message_artifact_ids.add(clarification.artifact_id)
    result = _emit_final_response(state, environment)
    assert result == {
        "response_emitted": True,
        "source_artifact_id": "artifact-2",
        "source_role": "world_information_retriever",
    }
    assert environment.messages == ["The temperature is 20 C."]
    assert _emit_final_response(state, environment)["response_emitted"] is False
    assert environment.messages == ["The temperature is 20 C."]


def test_episode_keeps_intermediate_candidates_internal_until_stop(monkeypatch):
    class Result:
        def as_dict(self):
            return {
                "similarity": 1.0, "milestone_similarity": 1.0,
                "minefield_similarity": 0.0, "turn_count": 1,
            }

    class FakeEnvironment:
        instances = []

        def __init__(self, scenarios, task_id):
            self.categories = ("cat",)
            self.messages = [{"role": "user", "content": "task"}]
            self.__class__.instances.append(self)

        def dialogue(self):
            return list(self.messages)

        def validate_registry(self):
            return {"ok": True, "unclassified_tools": []}

        def available_capabilities_by_role(self):
            return {role: [] for role in ACTIONS if role != "STOP"}

        def tool_schemas(self, role):
            return []

        def add_agent_message(self, content):
            self.messages.append({"role": "assistant", "content": content})

        def evaluate(self):
            return Result()

    class FakeClient:
        def __init__(self):
            self.outputs = iter([
                {
                    "artifact_type": "capability_report", "status": "useful",
                    "observations": ["internal"], "resolved_requirements": [],
                    "unresolved_requirements": [], "message_to_user": "intermediate",
                    "confidence": 0.8,
                },
                {
                    "artifact_type": "capability_report", "status": "complete",
                    "observations": ["verified"], "resolved_requirements": [],
                    "unresolved_requirements": [], "message_to_user": "final",
                    "confidence": 0.9,
                },
            ])

        def call(self, *args, **kwargs):
            return {
                "text": json.dumps(next(self.outputs)), "tool_calls": [],
                "assistant_message": {"role": "assistant", "content": ""},
                "usage": {}, "resolved_model": "fake", "finish_reason": "stop",
            }

    class FakePolicy:
        def __init__(self):
            self.actions = iter([
                "personal_context_retriever", "outcome_verifier", "STOP",
            ])

        def select(self, payload, state, deadline):
            action = next(self.actions)
            return {"action": action, "valid": True, "usage": {}}

    monkeypatch.setattr("routerlab.toolsandbox.workflow.OfficialEnvironment", FakeEnvironment)
    client = FakeClient()
    config = {
        "budget": {
            "max_executor_steps": 8, "max_tool_calls": 12,
            "max_tool_calls_per_dispatch": 4, "wall_time_seconds": 60,
        },
        "workflow": {"method": "e3"},
        "expert_pool": {
            "personal_context_retriever": "expert",
            "outcome_verifier": "expert",
        },
        "user_simulator_model": "expert",
        "output_caps": {"executor": 512},
        "requests": {"executor_timeout_seconds": 10},
    }
    public, _ = run_episode(
        {"task_id": "task"}, {}, config, {"expert": client}, FakePolicy()
    )
    environment = FakeEnvironment.instances[-1]
    assert environment.messages == [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "final"},
    ]
    executor_events = [event for event in public["trajectory"] if event.get("executor")]
    assert [event["executor"]["message_delivery"] for event in executor_events] == [
        "internal_candidate", "internal_candidate",
    ]
    assert public["finalization"]["source_role"] == "outcome_verifier"
    assert executor_events[-1]["router_state"]["coordination"]["final_response_ready"] is True
    assert executor_events[-1]["router_state"]["recent_events"][-1]["progress"] == "no_state_change"


def test_role_cards_are_capability_contracts_without_recovery_recipe():
    for role, card in CARDS.items():
        if role == "STOP":
            continue
        lowered = card.lower()
        assert "expected input:" in lowered
        assert "expected output:" in lowered
        assert "can:" in lowered
        assert "cannot:" in lowered
    assert "low-battery" not in " ".join(CARDS.values()).lower()


def test_executor_error_retries_once_and_returns_final_attempt(monkeypatch):
    attempts = iter([
        ({
            "task_id": "task", "termination_reason": "executor_error",
            "trajectory": [{"executor_error": {"type": "ValueError", "message": "bad json"}}],
            "usage": {"input_tokens": 10, "output_tokens": 2},
        }, {"task_id": "task", "metrics": {"similarity": 0.0}}),
        ({
            "task_id": "task", "termination_reason": "policy_stop",
            "trajectory": [], "usage": {"input_tokens": 20, "output_tokens": 3},
        }, {"task_id": "task", "metrics": {"similarity": 1.0}}),
    ])
    monkeypatch.setattr(
        "routerlab.toolsandbox.workflow.run_episode",
        lambda *args, **kwargs: next(attempts),
    )
    public, private = run_episode_with_retry(
        {"task_id": "task"}, {},
        {"retry": {"max_episode_retries": 1, "termination_reasons": ["executor_error"]}},
        {}, None,
    )
    assert public["termination_reason"] == "policy_stop"
    assert public["attempt_count"] == 2
    assert public["retry_reason"] == "executor_error"
    assert public["first_attempt_error"]["message"] == "bad json"
    assert public["usage"] == {"input_tokens": 30, "output_tokens": 5}
    assert private["metrics"]["similarity"] == 1.0


def test_official_environment_records_tools_in_upstream_evaluator():
    pytest.importorskip("tool_sandbox")
    from routerlab.toolsandbox.official import OfficialEnvironment, load_named_scenarios

    environment = OfficialEnvironment(
        load_named_scenarios(42), "search_sender_phone_number_with_content"
    )
    before = environment.evaluate().milestone_similarity
    events = environment.execute_tool_calls(
        "personal_context_retriever",
        [{"id": "call_1", "name": "search_messages", "arguments": {"content": "GPU"}}],
        start_index=0,
    )
    after = environment.evaluate().milestone_similarity
    assert events[0]["error"] is None
    assert events[0]["tool"] == "search_messages"
    assert after > before


def test_transaction_role_receives_natural_support_tools():
    pytest.importorskip("tool_sandbox")
    from routerlab.toolsandbox.official import OfficialEnvironment, load_named_scenarios

    environment = OfficialEnvironment(
        load_named_scenarios(42), "add_reminder_content_and_date_and_time"
    )
    available = {
        tool.__name__
        for tool in environment.available_tools("transactional_action_executor").values()
    }
    assert {"datetime_info_to_timestamp", "add_reminder"} <= available
    capabilities = environment.available_capabilities_by_role()
    assert "temporal_resolution" in capabilities["transactional_action_executor"]
    assert "transaction_mutation" in capabilities["transactional_action_executor"]
    assert capabilities["clarification_specialist"] == ["user_clarification"]


@pytest.mark.parametrize("name", [
    "pilot_single.yaml", "pilot_fixed.yaml", "pilot_heuristic.yaml",
    "pilot_generative.yaml", "pilot_jev.yaml", "pilot_laya.yaml",
    "retry24_jev_v5.yaml", "pilot_jev_user512.yaml",
])
def test_toolsandbox_configs_load(name: str):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "toolsandbox" / name)
    assert config["protocol"]["version"] == "toolsandbox-routing-v5"
    assert config["budget"]["max_executor_steps"] == 8
    assert config["budget"]["max_tool_calls"] == 12
    assert config["budget"]["max_tool_calls_per_dispatch"] == 4
    assert config["retry"] == {
        "max_episode_retries": 1,
        "termination_reasons": ["executor_error"],
    }
    assert (
        config["models"]["qwen35_9b"]["checkpoint"].split(":", 1)[0].lower()
        == "qwen/qwen3.5-9b"
    )


def test_state_dependency_journal_config_changes_executor_context_and_step_budget():
    configs = Path(__file__).resolve().parents[1] / "configs" / "toolsandbox"
    base = load_config(configs / "state_dependency24_jev_cap7_evidence_only.yaml")
    journal = load_config(configs / "state_dependency24_jev_cap7_evidence_only_step12_journal.yaml")
    assert journal.pop("run_name") != base.pop("run_name")
    assert journal["workflow"].pop("executor_context") == "journal_v1"
    assert journal["budget"]["max_executor_steps"] == 12
    journal["budget"]["max_executor_steps"] = 8
    assert base == journal
    assert len(json.loads(Path(journal["dataset"]["manifest"]).read_text(encoding="utf-8"))["episodes"]) == 24

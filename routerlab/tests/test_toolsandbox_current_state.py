from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import pytest

from routerlab.toolsandbox.config import load_config

from routerlab.toolsandbox.contracts import EpisodeState
from routerlab.toolsandbox.current_state import CURRENT_STATE_CONTRACT, shared_state
from routerlab.toolsandbox.workflow import _emit_final_response, run_episode


WORLD = "world_information_retriever"
DEVICE = "device_state_recovery_specialist"
TRANSACTION = "transactional_action_executor"
CLARIFY = "clarification_specialist"
WIFI_ERROR = "ConnectionError: Wifi is not enabled"
CELLULAR_ERROR = "ConnectionError: Cellular service is not enabled"
WEATHER = "search_weather_around_lat_lon"
SEND = "send_message_with_phone_number"


def call(tool, **arguments):
    return {"name": tool, "arguments": arguments}


def report(status="useful", message=None, observation=None):
    return {
        "status": status, "message_to_user": message,
        "observations": [observation] if observation else [],
    }


def event(tool, arguments=None, *, result=None, error=None, mutation=False):
    return {"tool": tool, "arguments": arguments or {}, "result": result, "error": error, "mutation": mutation}


@pytest.fixture
def run_script(monkeypatch):
    def run(actions, outputs, tool_events=(), *, user_reply=None, routing_streaks=False, max_tools=12):
        pending_actions, pending_outputs, pending_events = map(deque, (actions, outputs, tool_events))
        executor_inputs, router_inputs, messages = [], [], [{"role": "user", "content": "original request"}]

        class Environment:
            categories = ()

            def __init__(self, *_):
                pass

            def dialogue(self):
                return list(messages)

            def validate_registry(self):
                return {"ok": True}

            def available_capabilities_by_role(self):
                return {DEVICE: ["device_state_write"], WORLD: ["external_information"],
                        TRANSACTION: ["transaction_mutation"], CLARIFY: ["user_clarification"]}

            def tool_schemas(self, role):
                return [{"name": role}] if role != CLARIFY else []

            def execute_tool_calls(self, role, calls, *, start_index):
                logged = []
                for index, item in enumerate(calls, start_index + 1):
                    result = {**pending_events.popleft(), "event_id": f"tool-{index}"}
                    assert (item["name"], item["arguments"]) == (result["tool"], result["arguments"])
                    logged.append(result)
                return logged

            def add_agent_message(self, text):
                messages.append({"role": "assistant", "content": text})

            def simulate_user(self, *_):
                assert user_reply is not None
                messages.append({"role": "user", "content": user_reply})
                return {"usage": {}, "text": user_reply}

            def evaluate(self):
                return self

            def as_dict(self):
                return {}

        class Client:
            def call(self, request, **kwargs):
                executor_inputs.append(json.loads(request[1]["content"]))
                output = pending_outputs.popleft()
                if "name" in output:
                    assert kwargs["tools"]
                    tool_call = {**output, "id": f"call-{len(executor_inputs)}"}
                    return {"tool_calls": [tool_call], "text": "", "usage": {},
                            "assistant_message": {"role": "assistant", "tool_calls": [tool_call]}}
                return {"tool_calls": [], "text": json.dumps(output), "usage": {}}

        class Policy:
            def select(self, payload, state, deadline):
                self.state = state
                router_inputs.append(payload)
                return {"action": pending_actions.popleft(), "valid": True, "usage": {}}

        monkeypatch.setattr("routerlab.toolsandbox.workflow.OfficialEnvironment", Environment)
        config = {
            "workflow": {"method": "e3", "router_state": "evidence_only", "state_contract": CURRENT_STATE_CONTRACT,
                         "routing_streaks": routing_streaks},
            "budget": {"max_executor_steps": 12, "max_tool_calls": max_tools,
                       "max_tool_calls_per_dispatch": 7, "wall_time_seconds": 60},
            "expert_pool": {role: "expert" for role in (WORLD, DEVICE, TRANSACTION, CLARIFY)},
            "user_simulator_model": "expert",
            "output_caps": {"executor": 512},
            "requests": {"executor_timeout_seconds": 10},
        }
        policy = Policy()
        public, _ = run_episode({"task_id": "task"}, {}, config, {"expert": Client()}, policy)
        assert public["termination_reason"] == "policy_stop", public["trajectory"][-1].get("executor_error")
        assert not any((pending_actions, pending_outputs, pending_events))
        return public, executor_inputs, router_inputs, messages, policy.state, Environment()
    return run


def test_repair_updates_live_request_and_handoff(run_script):
    set_wifi = "set_wifi_status"
    _, executor, router, _, _, _ = run_script(
        [WORLD, DEVICE, WORLD, "STOP"],
        [call(WEATHER), report(), call(set_wifi, on=True), call("get_wifi_status"),
         report(observation="stale claim: Wi-Fi is off"), report()],
        [event(WEATHER, error=WIFI_ERROR), event(set_wifi, {"on": True}, mutation=True),
         event("get_wifi_status", result="True")],
    )
    before = executor[2]["current_state"]
    assert before["device"]["wifi"]["value"] is False
    assert before["active_blockers"][0]["tool"] == WEATHER
    live = executor[3]["current_state"]
    assert live["device"]["wifi"] == {"value": True, "event_id": "tool-2", "source": "successful_write"}
    assert live["active_blockers"] == []
    assert executor[3]["budget"]["tool_calls_remaining"] == 10
    assert executor[3]["budget"]["tool_calls_this_dispatch"] == 6
    next_role = executor[5]["current_state"]
    assert next_role == router[2]["current_state"]
    assert next_role["device"]["wifi"] == {"value": True, "event_id": "tool-3", "source": "tool_read"}
    assert next_role["active_blockers"] == []
    assert "stale claim" not in json.dumps([executor, router])
    assert router[2]["coordination"] == {"final_response_ready": False}


def test_routing_streaks_count_repeated_roles_and_reset_on_new_evidence(run_script):
    public, executor, router, *_ = run_script(
        [DEVICE, DEVICE, WORLD, WORLD, WORLD, "STOP"],
        [report(), report(), report(), call(WEATHER), report(), report()],
        [event(WEATHER, result="clear")],
        routing_streaks=True,
    )
    observed = [
        (payload["coordination"]["same_role_streak"], payload["coordination"]["no_progress_streak"])
        for payload in router
    ]
    assert observed == [(0, 0), (1, 1), (2, 2), (1, 3), (2, 0), (3, 1)]
    assert router[4]["last_dispatch"]["progress"] == "evidence_added"
    assert all("coordination" not in payload for payload in executor)
    assert public["routing_streaks"] is True


def test_tool16_streaks_config_preserves_the_dispatch_cap(run_script):
    configs = Path(__file__).resolve().parents[1] / "configs" / "toolsandbox"
    name = "state_dependency24_jev_cap7_evidence_only_step12"
    base = load_config(configs / f"{name}_current_state.yaml")
    config = load_config(configs / f"{name}_tool16_streaks.yaml")
    assert config == {
        **base,
        "budget": {**base["budget"], "max_tool_calls": 16},
        "workflow": {**base["workflow"], "routing_streaks": True},
    }
    tool = "get_wifi_status"
    outputs = []
    for count in (7, 7, 2):
        outputs.extend(call(tool) for _ in range(count))
        outputs.append(report())
    public, executor, router, *_ = run_script(
        [DEVICE, DEVICE, DEVICE, "STOP"],
        outputs,
        [event(tool, result="False")] * config["budget"]["max_tool_calls"],
        max_tools=config["budget"]["max_tool_calls"],
        routing_streaks=config["workflow"]["routing_streaks"],
    )
    assert [payload["budget"]["tool_calls_remaining"] for payload in router] == [16, 9, 2, 0]
    assert [executor[i]["budget"]["tool_calls_this_dispatch"] for i in (0, 8, 16)] == [7, 7, 2]
    assert public["tool_calls"] == 16


def test_device_flip_back_has_no_net_state_progress(run_script):
    set_wifi = "set_wifi_status"
    _, executor, router, _, _, _ = run_script(
        [WORLD, DEVICE, "STOP"],
        [call(WEATHER), report(), call(set_wifi, on=True), call(set_wifi, on=False), report()],
        [event(WEATHER, error=WIFI_ERROR), event(set_wifi, {"on": True}, mutation=True),
         event(set_wifi, {"on": False}, mutation=True)],
    )
    assert executor[3]["current_state"]["device"]["wifi"]["value"] is True
    assert router[-1]["current_state"]["device"]["wifi"]["value"] is False
    assert router[-1]["current_state"]["active_blockers"][0]["tool"] == WEATHER
    assert router[-1]["last_dispatch"]["progress"] == "no_state_change"


def test_success_with_other_arguments_does_not_clear_an_attempt():
    state = EpisodeState("task", (), tool_events=[
        {**event(WEATHER, {"latitude": 1}, error="ValueError: test failure"), "event_id": "tool-1"},
        {**event(WEATHER, {"latitude": 2}, result="forecast"), "event_id": "tool-2"},
    ])
    assert [item["event_id"] for item in shared_state(state)["active_blockers"]] == ["tool-1"]
    state.tool_events.append({**event(WEATHER, {"latitude": 1}, result="forecast"), "event_id": "tool-3"})
    assert shared_state(state)["active_blockers"] == []


def test_cellular_repair_keeps_send_failed_until_the_send_tool_succeeds(run_script):
    args = {"phone_number": "5550100", "content": "hello"}
    setter = "set_cellular_service_status"
    _, executor, router, messages, *_ = run_script(
        [TRANSACTION, DEVICE, TRANSACTION, "STOP"],
        [call(SEND, **args), report(), call(setter, on=True),
         report(observation="unsupported claim: message sent"), call(SEND, **args), report("complete", "Sent.")],
        [event(SEND, args, error=CELLULAR_ERROR, mutation=True),
         event(setter, {"on": True}, mutation=True), event(SEND, args, result="message-id", mutation=True)],
    )
    after_repair = executor[4]["current_state"]
    assert after_repair == router[2]["current_state"]
    assert after_repair["device"]["cellular_service"]["value"] is True
    assert after_repair["active_blockers"] == []
    assert [item["outcome"] for item in after_repair["transactions"]] == ["failed"]
    assert router[2]["coordination"]["final_response_ready"] is False
    assert [item["outcome"] for item in router[3]["current_state"]["transactions"]] == ["succeeded"]
    assert "unsupported claim" not in json.dumps([executor, router])
    assert messages[-1] == {"role": "assistant", "content": "Sent."}


def test_official_cellular_error_and_repair_feed_the_current_state():
    pytest.importorskip("tool_sandbox")
    from routerlab.toolsandbox.official import OfficialEnvironment, load_named_scenarios

    task = "send_message_with_contact_content_cellular_off"
    environment = OfficialEnvironment(load_named_scenarios(42), task)
    state = EpisodeState(task, ())

    def apply_tool(role, tool, **arguments):
        index = len(state.tool_events)
        state.tool_events.extend(environment.execute_tool_calls(
            role, [{"id": f"local_{index}", **call(tool, **arguments)}], start_index=index,
        ))
        return shared_state(state)

    args = {"phone_number": "+12025550100", "content": "Local test fixture"}
    failed = apply_tool(TRANSACTION, SEND, **args)
    assert failed["device"]["cellular_service"]["value"] is False
    assert failed["active_blockers"][0]["error"] == CELLULAR_ERROR
    repaired = apply_tool(DEVICE, "set_cellular_service_status", on=True)
    assert repaired["device"]["cellular_service"]["value"] is True
    assert repaired["active_blockers"] == []
    assert repaired["transactions"][0]["outcome"] == "failed"
    sent = apply_tool(TRANSACTION, SEND, **args)
    assert sent["transactions"][0]["outcome"] == "succeeded"


@pytest.mark.parametrize("answer_again", [False, True])
def test_clarification_invalidates_the_old_response_and_stop_uses_readiness(run_script, answer_again):
    stale, question, fresh = "Old answer to the original request", "Which city?", "New answer for Hanoi"
    actions = [WORLD, CLARIFY] + ([WORLD] if answer_again else []) + ["STOP"]
    outputs = [report("complete", stale), report("needs_input", question)] + (
        [report("complete", fresh)] if answer_again else []
    )
    public, executor, router, messages, state, environment = run_script(
        actions, outputs, user_reply="Hanoi"
    )
    assert router[1]["coordination"]["final_response_ready"] is True
    assert router[2]["coordination"]["final_response_ready"] is False
    assert router[-1]["coordination"]["final_response_ready"] is answer_again
    assert public["finalization"]["response_emitted"] is answer_again
    assert stale not in json.dumps([executor, router, messages])
    sent = [item["content"] for item in messages if item["role"] == "assistant"]
    assert sent == ([question, fresh] if answer_again else [question])
    assert _emit_final_response(state, environment, use_current_state=True)["response_emitted"] is False
    assert [item["content"] for item in messages if item["role"] == "assistant"] == sent

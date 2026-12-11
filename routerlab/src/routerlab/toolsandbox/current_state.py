from __future__ import annotations

import json

from . import PROTOCOL
from .continuation import DEVICE_READS, device_requirement, observed_device_state
from .contracts import Artifact, EpisodeState, TRANSACTION_TOOLS


CURRENT_STATE_CONTRACT = "current_state_v1"


def _action(event: dict) -> dict:
    return {
        "event_id": event["event_id"],
        "tool": event["tool"],
        "arguments": event.get("arguments", {}),
        "outcome": "failed" if event.get("error") else "succeeded",
    }


def shared_state(state: EpisodeState) -> dict:
    device = observed_device_state(state.tool_events, use_tool_errors=True)
    latest = {}
    for event in reversed(state.tool_events):
        key = (event["tool"], json.dumps(event.get("arguments", {}), sort_keys=True, default=str))
        latest.setdefault(key, event)

    blockers, facts, transactions = [], [], []
    for event in latest.values():
        action = _action(event)
        tool, error = event["tool"], event.get("error")
        if tool in TRANSACTION_TOOLS:
            transactions.append(action)
        if error:
            requirement = device_requirement(str(error))
            if requirement and device[requirement[0]]["value"] is requirement[1]:
                # The original attempt is still recorded. Only its prerequisite was repaired.
                continue
            blockers.append({**action, "error": str(error)[:600]})
        elif tool not in DEVICE_READS and not event.get("mutation"):
            result = event.get("result")
            facts.append({**action, "result": str(result)[:2000] if result is not None else None})

    return {
        "device": device,
        "tool_facts": facts[:8],
        "last_action": _action(state.tool_events[-1]) if state.tool_events else None,
        "transactions": transactions,
        "active_blockers": blockers[:4],
    }


def current_payload(state: EpisodeState, max_steps: int, max_tools: int) -> dict:
    payload = {
        "protocol_version": PROTOCOL,
        "state_contract": CURRENT_STATE_CONTRACT,
        "task_id": state.task_id,
        "user_dialogue": state.dialogue[-16:],
        "current_state": shared_state(state),
        "budget": {
            "executor_steps_remaining": max(0, max_steps - state.executor_steps),
            "tool_calls_remaining": max(0, max_tools - state.tool_calls),
        },
    }
    if len(state.dialogue) > 16:
        initial_user = next((turn for turn in state.dialogue if turn["role"] == "user"), None)
        if initial_user is not None:
            payload["initial_user_request"] = initial_user["content"]
    return payload


def deliverable_response(state: EpisodeState) -> Artifact | None:
    if state.pending_response is None:
        return None
    revision, artifact = state.pending_response
    if revision == state.response_revision and artifact.artifact_id not in state.emitted_message_artifact_ids:
        return artifact
    return None

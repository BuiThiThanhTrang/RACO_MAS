from __future__ import annotations

import json
from typing import TYPE_CHECKING

from .contracts import PERSONAL_READ_TOOLS, TRANSACTION_TOOLS

if TYPE_CHECKING:
    from .contracts import EpisodeState


DEVICE_SETTINGS = ("cellular_service", "wifi", "location_service", "low_battery_mode")
DEVICE_READS = {f"get_{setting}_status": setting for setting in DEVICE_SETTINGS}
DEVICE_WRITES = {f"set_{setting}_status": setting for setting in DEVICE_SETTINGS}
LOOKUP_TOOLS = PERSONAL_READ_TOOLS | {"get_current_location"}
RECENT_TOOL_EVENTS = 12

DEVICE_REQUIREMENTS = {
    "connectionerror: wifi is not enabled": ("wifi", True),
    "connectionerror: cellular service is not enabled": ("cellular_service", True),
    "permissionerror: location service is not enabled": ("location_service", True),
    "permissionerror: wifi cannot be turned on in low battery mode": ("low_battery_mode", False),
    "permissionerror: cellular service cannot be turned on in low battery mode": ("low_battery_mode", False),
    "permissionerror: location service cannot be turned on in low battery mode": ("low_battery_mode", False),
}


def device_requirement(error: str) -> tuple[str, bool] | None:
    return DEVICE_REQUIREMENTS.get(error.strip().rstrip(".").lower())


def observed_device_state(events: list[dict], *, use_tool_errors: bool = False) -> dict:
    latest = {
        setting: {"value": None, "source": "unknown", "event_id": None}
        for setting in DEVICE_SETTINGS
    }
    for event in events:
        if event.get("error"):
            if use_tool_errors and (requirement := device_requirement(str(event["error"]))):
                setting, required_value = requirement
                latest[setting] = {
                    "value": not required_value, "source": "tool_error", "event_id": event["event_id"],
                }
            continue
        tool = event["tool"]
        if tool in DEVICE_READS:
            result = str(event.get("result")).strip()
            if result in ("True", "False"):
                latest[DEVICE_READS[tool]] = {
                    "value": result == "True", "source": "tool_read", "event_id": event["event_id"],
                }
        elif tool in DEVICE_WRITES:
            value = event.get("arguments", {}).get("on")
            if type(value) is not bool:
                continue
            setting = DEVICE_WRITES[tool]
            latest[setting] = {
                "value": value, "source": "successful_write", "event_id": event["event_id"],
            }
            # The pinned ToolSandbox setter also disables these services when enabled.
            if setting == "low_battery_mode" and value:
                for dependent in ("cellular_service", "wifi", "location_service"):
                    latest[dependent] = {
                        "value": False, "source": "write_side_effect", "event_id": event["event_id"],
                    }
    return latest


def _journal_entry(event: dict) -> dict:
    entry = {
        "event_id": event["event_id"],
        "step": event.get("step"),
        "role": event.get("source_role"),
        "tool": event["tool"],
        "mutation": bool(event.get("mutation")),
        "outcome": "error" if event.get("error") else "success",
    }
    arguments = event.get("arguments", {})
    serialized = json.dumps(arguments, ensure_ascii=False, default=str)
    if len(serialized) <= 2000:
        entry["arguments"] = arguments
    else:
        entry["arguments_preview"] = serialized[:2000]
        entry["arguments_truncated"] = True
    key, limit = ("error", 600) if event.get("error") else ("result", 2000)
    value = event.get(key)
    content = "" if value is None else str(value)
    entry[key] = content[:limit]
    if len(content) > limit:
        entry[f"{key}_truncated"] = True
    return entry


def executor_continuation(state: EpisodeState, role: str) -> dict:
    events = state.tool_events
    device_state = observed_device_state(events)
    previous = next((entry for entry in reversed(state.step_evidence) if entry["role"] == role), None)
    previous_step = previous["step"] if previous else None
    own_events = [
        event["event_id"] for event in events
        if event.get("step") == previous_step and event.get("source_role") == role
    ][-4:] if previous else []

    # Keep the source of each current setting and the events needed to resume a transaction.
    retained_ids = {event["event_id"] for event in events[-RECENT_TOOL_EVENTS:]}
    retained_ids.update(value["event_id"] for value in device_state.values() if value["event_id"])
    retained_ids.update(own_events)
    latest_by_kind = {}
    for event in events:
        tool = event["tool"]
        if tool in TRANSACTION_TOOLS:
            latest_by_kind[("attempt", tool)] = event["event_id"]
        if not event.get("error") and tool in TRANSACTION_TOOLS | LOOKUP_TOOLS:
            latest_by_kind[("success", tool)] = event["event_id"]
    retained_ids.update(latest_by_kind.values())

    report_ids = {item.artifact_id for item in state.artifacts[-4:]}
    if previous:
        report_ids.add(previous.get("artifact_id"))
    return {
        "context_mode": "journal_v1",
        "observed_device_state": device_state,
        "continuation": {
            "previous_dispatch_step": previous_step,
            "previous_report_id": previous.get("artifact_id") if previous else None,
            "previous_tool_event_ids": own_events,
        },
        "tool_journal": [_journal_entry(event) for event in events if event["event_id"] in retained_ids],
        "agent_reports": [
            {
                "artifact_id": item.artifact_id,
                "producer": item.producer,
                "reported_status": item.status,
                "observations": [value[:300] for value in item.observations[:3]],
                "unresolved_requirements": [value[:300] for value in item.unresolved_requirements[:3]],
                "evidence_refs": list(item.evidence_refs),
                "response_draft": item.message_to_user[:500] if item.message_to_user else None,
            }
            for item in state.artifacts if item.artifact_id in report_ids
        ],
    }

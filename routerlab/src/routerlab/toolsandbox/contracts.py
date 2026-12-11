from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

from . import PROTOCOL


ROUTED_ROLES = (
    "clarification_specialist",
    "personal_context_retriever",
    "world_information_retriever",
    "device_state_recovery_specialist",
    "transactional_action_executor",
    "outcome_verifier",
)
ACTIONS = ROUTED_ROLES + ("STOP",)

PERSONAL_READ_TOOLS = {
    "search_contacts",
    "search_messages",
    "search_reminder",
}
TEMPORAL_TOOLS = {
    "get_current_timestamp",
    "timestamp_to_datetime_info",
    "datetime_info_to_timestamp",
    "shift_timestamp",
    "timestamp_diff",
}
LOCATION_READ_TOOLS = {
    "search_lat_lon",
    "search_location_around_lat_lon",
    "get_current_location",
    "calculate_lat_lon_distance",
}
WORLD_READ_TOOLS = LOCATION_READ_TOOLS | TEMPORAL_TOOLS | {
    "search_weather_around_lat_lon",
    "search_stock",
    "convert_currency",
    "seconds_to_hours_minutes_seconds",
    "unit_conversion",
    "search_holiday",
}
DEVICE_READ_TOOLS = {
    "get_low_battery_mode_status",
    "get_location_service_status",
    "get_cellular_service_status",
    "get_wifi_status",
    "get_current_location",
}
DEVICE_WRITE_TOOLS = {
    "set_low_battery_mode_status",
    "set_location_service_status",
    "set_cellular_service_status",
    "set_wifi_status",
}
DEVICE_TOOLS = DEVICE_READ_TOOLS | DEVICE_WRITE_TOOLS
TRANSACTION_TOOLS = {
    "add_contact",
    "modify_contact",
    "remove_contact",
    "send_message_with_phone_number",
    "add_reminder",
    "modify_reminder",
    "remove_reminder",
}
PERSONAL_CONTEXT_TOOLS = PERSONAL_READ_TOOLS | TEMPORAL_TOOLS
TRANSACTION_SUPPORT_TOOLS = PERSONAL_READ_TOOLS | TEMPORAL_TOOLS | LOCATION_READ_TOOLS
VERIFICATION_TOOLS = PERSONAL_READ_TOOLS | WORLD_READ_TOOLS | DEVICE_READ_TOOLS

ROLE_TOOLS = {
    "clarification_specialist": set(),
    "personal_context_retriever": PERSONAL_CONTEXT_TOOLS,
    "world_information_retriever": WORLD_READ_TOOLS,
    "device_state_recovery_specialist": DEVICE_TOOLS,
    "transactional_action_executor": TRANSACTION_TOOLS | TRANSACTION_SUPPORT_TOOLS,
    "outcome_verifier": VERIFICATION_TOOLS,
}
ALL_AGENT_TOOLS = PERSONAL_READ_TOOLS | WORLD_READ_TOOLS | DEVICE_TOOLS | TRANSACTION_TOOLS
MUTATION_TOOLS = TRANSACTION_TOOLS | DEVICE_WRITE_TOOLS

CAPABILITY_GROUP_TOOLS = {
    "personal_data_read": PERSONAL_READ_TOOLS,
    "temporal_resolution": TEMPORAL_TOOLS,
    "location_resolution": LOCATION_READ_TOOLS,
    "external_information": {
        "search_weather_around_lat_lon",
        "search_stock",
        "convert_currency",
        "search_holiday",
    },
    "calculation": {
        "calculate_lat_lon_distance",
        "seconds_to_hours_minutes_seconds",
        "unit_conversion",
    },
    "device_state_read": DEVICE_READ_TOOLS,
    "device_state_write": DEVICE_WRITE_TOOLS,
    "transaction_mutation": TRANSACTION_TOOLS,
}


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    artifact_type: str
    producer: str
    status: str
    observations: tuple[str, ...] = ()
    resolved_requirements: tuple[str, ...] = ()
    unresolved_requirements: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    message_to_user: str | None = None
    confidence: float = 0.0


@dataclass
class EpisodeState:
    task_id: str
    categories: tuple[str, ...]
    dialogue: list[dict[str, str]] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    action_ledger: list[dict[str, Any]] = field(default_factory=list)
    step_evidence: list[dict[str, Any]] = field(default_factory=list)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    role_counts: dict[str, int] = field(default_factory=dict)
    emitted_message_artifact_ids: set[str] = field(default_factory=set)
    executor_steps: int = 0
    tool_calls: int = 0
    response_revision: int = 0
    pending_response: tuple[int, Artifact] | None = None

    def unresolved(self) -> list[str]:
        resolved = {x for item in self.artifacts for x in item.resolved_requirements}
        unresolved = [
            x for item in self.artifacts for x in item.unresolved_requirements
            if x not in resolved
        ]
        return list(dict.fromkeys(unresolved))[-12:]

    @staticmethod
    def _stable_id(prefix: str, value: object) -> str:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()
        return f"{prefix}-{hashlib.sha256(raw).hexdigest()[:12]}"

    def active_issues(self) -> list[dict[str, Any]]:
        """Return unresolved observable tool failures, newest first.

        A later successful call to the same tool supersedes an earlier failure.
        Only the latest unresolved failure per tool is exposed, so the router
        receives actionable state rather than an accumulating error log.
        """
        successful_tools: set[str] = set()
        seen_failed_tools: set[str] = set()
        issues: list[dict[str, Any]] = []
        for event in reversed(self.tool_events):
            tool = str(event.get("tool") or "")
            if not event.get("error"):
                if tool:
                    successful_tools.add(tool)
                continue
            if tool in successful_tools or tool in seen_failed_tools:
                continue
            seen_failed_tools.add(tool)
            raw = str(event["error"])
            error_type, separator, message = raw.partition(":")
            issues.append({
                "issue_id": self._stable_id("issue", event.get("event_id") or event),
                "event_id": event.get("event_id"),
                "source_role": event.get("source_role"),
                "tool": tool,
                "arguments": event.get("arguments", {}),
                "error_type": error_type.strip() if separator else "tool_error",
                "message": message.strip() if separator else raw,
            })
            if len(issues) >= 4:
                break
        return issues

    def _public_evidence(self) -> list[dict[str, Any]]:
        evidence = []
        for event in self.tool_events:
            if event.get("error"):
                continue
            evidence.append({
                "event_id": event.get("event_id"),
                "source_role": event.get("source_role"),
                "tool": event.get("tool"),
                "arguments": event.get("arguments", {}),
                "result": str(event.get("result") or "")[:2000],
                "mutation": bool(event.get("mutation")),
            })
        return evidence[-10:]

    def _public_artifacts(self) -> list[dict[str, Any]]:
        return [{
            "artifact_id": item.artifact_id,
            "artifact_type": item.artifact_type,
            "producer": item.producer,
            "reported_status": item.status,
            "observations": list(item.observations),
            "resolved_requirements": list(item.resolved_requirements),
            "unresolved_requirements": list(item.unresolved_requirements),
            "evidence_refs": list(item.evidence_refs),
            "final_response_candidate": (
                item.message_to_user
                if item.producer != "clarification_specialist"
                else None
            ),
            "confidence": item.confidence,
        } for item in self.artifacts[-10:]]

    def _open_requirements(self) -> list[dict[str, str]]:
        return [{
            "requirement_id": self._stable_id("requirement", value),
            "description": value,
            "evidence_needed": "Observable evidence or required user input.",
        } for value in self.unresolved()]

    def dispatch_streaks(self) -> dict[str, int]:
        """Count repeated roles and consecutive dispatches without observable progress."""
        last_role = self.step_evidence[-1].get("role") if self.step_evidence else None
        same_role_streak = 0
        for event in reversed(self.step_evidence):
            if event.get("role") != last_role:
                break
            same_role_streak += 1
        no_progress_streak = 0
        for event in reversed(self.step_evidence):
            if event.get("progress") in ("state_changed", "evidence_added"):
                break
            no_progress_streak += 1
        return {
            "same_role_streak": same_role_streak,
            "no_progress_streak": no_progress_streak,
        }

    def _coordination(self) -> dict[str, Any]:
        last_role = self.step_evidence[-1].get("role") if self.step_evidence else None
        candidate = next((
            item for item in reversed(self.artifacts)
            if item.message_to_user
            and item.producer != "clarification_specialist"
            and item.artifact_id not in self.emitted_message_artifact_ids
        ), None)
        return {
            "last_selected_role": last_role,
            **self.dispatch_streaks(),
            "final_response_ready": candidate is not None,
            "final_response_artifact_id": None if candidate is None else candidate.artifact_id,
        }

    def _current_state(self) -> dict[str, Any]:
        return {
            "open_requirements": self._open_requirements(),
            "evidence": self._public_evidence(),
            "artifacts": self._public_artifacts(),
            "active_issues": self.active_issues(),
        }

    def public(self, max_steps: int, max_tools: int, *, evidence_only: bool = False) -> dict[str, Any]:
        """Minimal router observation; raw model output stays in the audit trace."""
        recent_events = self.step_evidence[-8:]
        coordination = self._coordination()
        if evidence_only:
            current_state = {"evidence": self._public_evidence(), "active_issues": self.active_issues()}
            recent_events = [
                {
                    "step": event["step"],
                    "role": event["role"],
                    "execution_status": event["execution_status"],
                    "progress": event["progress"],
                    "state_delta": {
                        key: event["state_delta"][key]
                        for key in ("new_tool_evidence", "successful_mutations", "dialogue_turns_added")
                    },
                    "evidence_refs": event["evidence_refs"],
                    "issue_event_refs": event["issue_event_refs"],
                }
                for event in recent_events
            ]
            # Keep the existence of a draft as delivery metadata, without exposing its claims.
            del coordination["final_response_artifact_id"]
        else:
            current_state = self._current_state()
        return {
            "protocol_version": PROTOCOL,
            "task_id": self.task_id,
            "user_dialogue": self.dialogue[-16:],
            "current_state": current_state,
            "recent_events": recent_events,
            "coordination": coordination,
            "allowed_actions": list(ACTIONS),
            "budget": {
                "executor_steps_remaining": max(0, max_steps - self.executor_steps),
                "tool_calls_remaining": max(0, max_tools - self.tool_calls),
            },
        }

    def executor_public(self, role: str, max_steps: int, max_tools: int,
                        max_dispatch_tools: int) -> dict[str, Any]:
        """Role-local context; exact tool schemas are supplied through tool calling."""
        return {
            "protocol_version": PROTOCOL,
            "task_id": self.task_id,
            "selected_role": role,
            "user_dialogue": self.dialogue[-16:],
            "current_state": self._current_state(),
            "recent_events": self.step_evidence[-8:],
            "budget": {
                "executor_steps_remaining": max(0, max_steps - self.executor_steps),
                "tool_calls_remaining": max(0, max_tools - self.tool_calls),
                "tool_calls_this_dispatch": max_dispatch_tools,
            },
        }

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace

from ..config import DecisionModelConfig
from ..decision_models import build_decision_adapter
from .contracts import ACTIONS
from .prompts import CARDS, CONTRACT


class BaselinePolicy:
    def __init__(self, kind: str, fixed_sequence: list[str] | None = None):
        self.kind = kind
        self.sequence = tuple(fixed_sequence or (
            "clarification_specialist",
            "personal_context_retriever",
            "world_information_retriever",
            "device_state_recovery_specialist",
            "transactional_action_executor",
            "outcome_verifier",
            "STOP",
        ))

    def _heuristic(self, payload: dict, state) -> str:
        current = payload.get("current_state", {})
        artifacts = current.get("artifacts", [])
        latest = artifacts[-1] if artifacts else {}
        status = latest.get("reported_status")
        if status in ("complete", "infeasible"):
            return "STOP"
        errors = current.get("active_issues", [])
        if errors:
            text = " ".join(
                f"{event.get('error_type', '')} {event.get('message', '')}"
                for event in errors[-2:]
            ).lower()
            if any(word in text for word in ("wifi", "cellular", "location", "battery")):
                return "device_state_recovery_specialist"
        if current.get("open_requirements"):
            return "clarification_specialist"
        if artifacts:
            producer = artifacts[-1].get("producer")
            if producer in ("personal_context_retriever", "world_information_retriever"):
                return "transactional_action_executor"
            if producer in ("transactional_action_executor", "device_state_recovery_specialist"):
                return "outcome_verifier"
            if producer == "clarification_specialist":
                return "personal_context_retriever"
        dialogue = " ".join(item.get("content", "") for item in payload.get("user_dialogue", [])[-2:]).lower()
        if any(word in dialogue for word in ("weather", "stock", "currency", "holiday", "distance", "temperature")):
            return "world_information_retriever"
        if any(word in dialogue for word in ("message", "contact", "remind", "call", "phone")):
            return "personal_context_retriever"
        return "clarification_specialist"

    def select(self, payload: dict, state, deadline: float) -> dict:
        if payload["budget"]["executor_steps_remaining"] <= 0:
            action = "STOP"
        elif self.kind == "fixed":
            action = self.sequence[min(state.executor_steps, len(self.sequence) - 1)]
        else:
            action = self._heuristic(payload, state)
        return {"action": action, "valid": action in ACTIONS, "usage": {}}


class TypedPolicy:
    def __init__(self, config: dict):
        self.config = config
        self.model, self.adapter = build_decision_adapter(
            DecisionModelConfig(**config["router_model"]), contract=CONTRACT
        )

    def select(self, payload: dict, state, deadline: float) -> dict:
        timeout = min(self.config["requests"]["router_timeout_seconds"], deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("Router deadline exceeded")
        self.adapter.model = replace(self.model, timeout_seconds=timeout)
        request = {**payload, "agent_profiles": CARDS}
        result = self.adapter.decide(request)
        valid = result.choice in ACTIONS and not result.metadata.get("refusal")
        return {
            "action": result.choice,
            "valid": valid,
            "usage": asdict(result.usage),
            "raw": result.raw,
            "metadata": dict(result.metadata),
            "request": {"state": request, "contract": asdict(CONTRACT)},
        }


class GenerativePolicy:
    def __init__(self, client, config: dict):
        self.client, self.config = client, config

    def select(self, payload: dict, state, deadline: float) -> dict:
        messages = [
            {"role": "system", "content": CONTRACT.instructions + ' Return only JSON: {"action":"ROLE_ID_OR_STOP"}.'},
            {"role": "user", "content": json.dumps({**payload, "agent_profiles": CARDS}, ensure_ascii=False)},
        ]
        response = self.client.call(
            messages,
            max_tokens=self.config["output_caps"]["router"],
            deadline=deadline,
            timeout=self.config["requests"]["router_timeout_seconds"],
        )
        try:
            value = json.loads(response["text"])
            action = value.get("action") if isinstance(value, dict) else None
        except (ValueError, TypeError):
            action = None
        return {**response, "action": action, "valid": action in ACTIONS, "request": {"messages": messages}}

from __future__ import annotations

import json
import hashlib
import time

from . import PROTOCOL
from .continuation import DEVICE_WRITES, executor_continuation, observed_device_state
from .contracts import ACTIONS, Artifact, EpisodeState, MUTATION_TOOLS, TRANSACTION_TOOLS
from .current_state import CURRENT_STATE_CONTRACT, current_payload, deliverable_response
from .official import OfficialEnvironment
from .parsing import ARTIFACT_SCHEMA, parse_artifact
from .prompts import (
    ARTIFACT_ONLY_INSTRUCTIONS,
    CONTINUATION_INSTRUCTIONS,
    CURRENT_STATE_INSTRUCTIONS,
    executor_prompt,
)


class ArtifactOutputError(ValueError):
    def __init__(self, message: str, failures: list[dict], usage: dict):
        super().__init__(message)
        self.failures = failures
        self.usage = usage


def _add_usage(total: dict, current: dict, prefix: str = "") -> None:
    for key in ("input_tokens", "output_tokens", "cost_usd"):
        target = f"{prefix}{key}" if prefix else key
        total[target] = total.get(target, 0) + current.get(key, 0)


def _router_payload(state: EpisodeState, environment: OfficialEnvironment,
                    config: dict) -> dict:
    max_steps, max_tools = config["budget"]["max_executor_steps"], config["budget"]["max_tool_calls"]
    workflow = config["workflow"]
    if workflow.get("state_contract") == CURRENT_STATE_CONTRACT:
        payload = current_payload(state, max_steps, max_tools)
        last = state.step_evidence[-1] if state.step_evidence else None
        payload["last_dispatch"] = {key: last[key] for key in ("role", "progress")} if last else None
        payload["coordination"] = {"final_response_ready": deliverable_response(state) is not None}
        if workflow.get("routing_streaks"):
            payload["coordination"].update(state.dispatch_streaks())
        payload["allowed_actions"] = list(ACTIONS)
    else:
        payload = state.public(max_steps, max_tools, evidence_only=workflow.get("router_state") == "evidence_only")
    payload["available_capabilities_by_role"] = environment.available_capabilities_by_role()
    return payload


def _evidence_signature(event: dict) -> str:
    value = {
        "tool": event.get("tool"),
        "arguments": event.get("arguments", {}),
        "result": event.get("result"),
    }
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def _is_immediate_user_question(role: str, artifact) -> bool:
    return bool(
        artifact.message_to_user
        and artifact.status == "needs_input"
        and role in ("clarification_specialist", "single_agent")
    )


def _legacy_response(state: EpisodeState) -> Artifact | None:
    for artifact in reversed(state.artifacts):
        if (
            artifact.artifact_id in state.emitted_message_artifact_ids
            and artifact.status == "needs_input"
        ):
            break
        if not artifact.message_to_user:
            continue
        if artifact.artifact_id in state.emitted_message_artifact_ids:
            continue
        if artifact.producer == "clarification_specialist":
            continue
        return artifact
    return None


def _emit_final_response(state: EpisodeState, environment: OfficialEnvironment,
                         *, use_current_state: bool = False) -> dict:
    artifact = deliverable_response(state) if use_current_state else _legacy_response(state)
    if artifact is None:
        return {"response_emitted": False, "reason": "no_candidate_response"}
    environment.add_agent_message(artifact.message_to_user)
    state.emitted_message_artifact_ids.add(artifact.artifact_id)
    state.dialogue = environment.dialogue()
    return {
        "response_emitted": True,
        "source_artifact_id": artifact.artifact_id,
        "source_role": artifact.producer,
    }


def _dispatch(role: str, state: EpisodeState, environment: OfficialEnvironment,
              client, user_client, config: dict, deadline: float) -> dict:
    schemas = environment.tool_schemas(role)
    usage, audit = {}, []
    budget, workflow = config["budget"], config.get("workflow", {})
    max_steps, max_tools = budget["max_executor_steps"], budget["max_tool_calls"]
    remaining = max_tools - state.tool_calls
    per_dispatch = remaining if role == "single_agent" else budget["max_tool_calls_per_dispatch"]
    max_calls = min(remaining, per_dispatch)
    use_current_state = workflow.get("state_contract") == CURRENT_STATE_CONTRACT
    use_journal = workflow.get("executor_context") == "journal_v1"
    prompt = executor_prompt(role)
    if use_current_state:
        payload = current_payload(state, max_steps, max_tools)
        device_before = payload["current_state"]["device"]
        prompt += CURRENT_STATE_INSTRUCTIONS
    else:
        payload = state.executor_public(role, max_steps, max_tools, max_calls)
    if use_journal:
        # Journal mode has a separate executor view; the router projection stays independent.
        del payload["current_state"]
        del payload["recent_events"]
        if len(state.dialogue) > 16:
            initial_request = next((turn for turn in state.dialogue if turn["role"] == "user"), None)
            if initial_request is not None:
                payload["initial_user_request"] = initial_request["content"]
        payload.update(executor_continuation(state, role))
        prompt += CONTINUATION_INSTRUCTIONS
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    prior_evidence = {
        _evidence_signature(event)
        for event in state.tool_events
        if not event.get("error")
    }
    prior_candidates = {
        item.message_to_user for item in state.artifacts if item.message_to_user
    }
    dialogue_before = len(state.dialogue)
    model_alias = config.get("expert_pool", {}).get(role)
    model_settings = config.get("models", {}).get(model_alias, {})
    structured = model_settings.get("structured_artifacts") is True
    artifact_failures = []
    while True:
        if use_current_state:
            if audit:
                payload = current_payload(state, max_steps, max_tools)
            payload["selected_role"] = role
            payload["budget"]["tool_calls_this_dispatch"] = max_calls - len(audit)
            messages[1] = {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
        tools = schemas if not artifact_failures and len(audit) < max_calls else None
        request_messages = messages
        options = {}
        if not tools:
            instructions = ARTIFACT_ONLY_INSTRUCTIONS
            if artifact_failures:
                instructions += " The previous response could not be parsed. Start a fresh, concise JSON object."
            request_messages = [
                {**messages[0], "content": messages[0]["content"] + instructions},
                *messages[1:],
            ]
            if structured:
                provider = model_settings.get("extra_body", {}).get("provider", {})
                options = {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "capability_report", "strict": True, "schema": ARTIFACT_SCHEMA},
                    },
                    "extra_body": {
                        "reasoning": {"enabled": False},
                        "provider": {**provider, "require_parameters": True},
                    },
                }
        response = client.call(
            request_messages,
            max_tokens=config["output_caps"]["executor"],
            deadline=deadline,
            timeout=config["requests"]["executor_timeout_seconds"],
            tools=tools,
            **options,
        )
        _add_usage(usage, response["usage"])
        calls = response["tool_calls"]
        if not tools or not calls:
            try:
                if calls:
                    raise ValueError("Executor returned tool calls during artifact-only output")
                artifact = parse_artifact(
                    response["text"],
                    role,
                    artifact_id=f"artifact-{len(state.artifacts) + 1}",
                    evidence_refs=tuple(event["event_id"] for event in audit),
                    strict=structured and not tools,
                )
                break
            except ValueError as exc:
                artifact_failures.append({
                    "type": type(exc).__name__,
                    "message": str(exc)[:500],
                    "artifact_only": not tools,
                    "raw_output": response["text"][:12000],
                    "finish_reason": response.get("finish_reason"),
                    "reasoning_tokens": response.get("reasoning_tokens"),
                    "usage": response["usage"],
                })
                if len(artifact_failures) == 2:
                    raise ArtifactOutputError(str(exc), artifact_failures, usage) from exc
                continue
        messages.append(response["assistant_message"])
        allowed_calls = calls[: max_calls - len(audit)]
        events = environment.execute_tool_calls(role, allowed_calls, start_index=state.tool_calls)
        state.tool_calls += len(events)
        for call, event in zip(allowed_calls, events):
            event["source_role"] = role
            if use_journal:
                event["step"] = state.executor_steps + 1
            audit.append(event)
            state.tool_events.append(event)
            if event.get("mutation"):
                state.action_ledger.append({
                    "event_id": event["event_id"],
                    "tool": event["tool"],
                    "arguments": event["arguments"],
                    "error": event.get("error"),
                    "source_role": role,
                })
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(event, ensure_ascii=False, default=str),
            })
    state.artifacts.append(artifact)
    user_response = None
    message_delivery = "internal_candidate" if artifact.message_to_user else "none"
    if _is_immediate_user_question(role, artifact):
        environment.add_agent_message(artifact.message_to_user)
        state.emitted_message_artifact_ids.add(artifact.artifact_id)
        message_delivery = "clarification_question"
        user_response = environment.simulate_user(user_client, config, deadline)
        _add_usage(usage, user_response["usage"], prefix="user_simulator_")
    state.dialogue = environment.dialogue()
    successful_events = [event for event in audit if not event.get("error")]
    failed_events = [event for event in audit if event.get("error")]
    novel_evidence = [
        event for event in successful_events
        if _evidence_signature(event) not in prior_evidence
    ]
    successful_mutations = [
        event for event in successful_events if event.get("mutation")
    ]
    dialogue_turns_added = max(0, len(state.dialogue) - dialogue_before)
    candidate_updated = bool(
        artifact.message_to_user
        and artifact.message_to_user not in prior_candidates
    )
    environment_changed = bool(
        novel_evidence or successful_mutations or dialogue_turns_added
    )
    progress = (
        "state_changed" if environment_changed
        else "failed" if failed_events
        else "no_state_change"
    )
    execution_status = (
        "success" if environment_changed
        else "failed" if failed_events
        else "no_progress"
    )
    if use_current_state:
        device_after = observed_device_state(state.tool_events, use_tool_errors=True)
        known_value_changed = any(
            device_before[key]["value"] is not None and device_before[key]["value"] != latest["value"]
            for key, latest in device_after.items()
        )
        device_changed = known_value_changed and any(event["tool"] in DEVICE_WRITES for event in successful_mutations)
        mutation_applied = any(event["tool"] in TRANSACTION_TOOLS for event in successful_mutations)
        evidence_added = any(not event.get("mutation") for event in novel_evidence) or any(
            device_before[key]["value"] != latest["value"]
            for key, latest in device_after.items()
        )
        if device_changed or mutation_applied or dialogue_turns_added:
            progress, execution_status = "state_changed", "success"
        elif evidence_added:
            progress, execution_status = "evidence_added", "success"
        elif failed_events:
            progress, execution_status = "failed", "failed"
        else:
            progress, execution_status = "no_state_change", "no_progress"
        if successful_mutations or dialogue_turns_added or evidence_added or failed_events:
            state.response_revision += 1
        if role != "clarification_specialist" and artifact.status in ("complete", "infeasible") and artifact.message_to_user:
            state.pending_response = (state.response_revision, artifact)
    state.step_evidence.append({
        "step": state.executor_steps + 1,
        "role": role,
        "artifact_id": artifact.artifact_id,
        "executor_reported_status": artifact.status,
        "execution_status": execution_status,
        "progress": progress,
        "state_delta": {
            "new_tool_evidence": len(novel_evidence),
            "successful_mutations": len(successful_mutations),
            "dialogue_turns_added": dialogue_turns_added,
            "candidate_response_updated": candidate_updated,
            "reported_requirements_resolved": len(artifact.resolved_requirements),
            "reported_requirements_added": len(artifact.unresolved_requirements),
        },
        "evidence_refs": [event["event_id"] for event in successful_events],
        "issue_event_refs": [event["event_id"] for event in failed_events],
        "final_response_candidate": bool(artifact.message_to_user),
        "message_delivery": message_delivery,
    })
    state.executor_steps += 1
    state.role_counts[role] = state.role_counts.get(role, 0) + 1
    return {
        "artifact": artifact.__dict__,
        "tool_calls": audit,
        "request_messages": request_messages,
        "raw_output": response["text"],
        "artifact_failures": artifact_failures,
        "user_simulator_output": None if user_response is None else user_response["text"],
        "message_delivery": message_delivery,
        "usage": usage,
        "resolved_model": response.get("resolved_model"),
        "finish_reason": response.get("finish_reason"),
    }


def run_episode(spec: dict, scenarios: dict, config: dict, clients: dict, policy) -> tuple[dict, dict]:
    environment = OfficialEnvironment(scenarios, spec["task_id"])
    state = EpisodeState(
        task_id=spec["task_id"],
        categories=environment.categories,
        dialogue=environment.dialogue(),
    )
    registry = environment.validate_registry()
    if not registry["ok"]:
        raise ValueError(f"Unclassified ToolSandbox tools: {registry['unclassified_tools']}")
    deadline = time.monotonic() + config["budget"]["wall_time_seconds"]
    usage, termination = {}, "policy_stop"
    finalization = {"response_emitted": False, "reason": "episode_did_not_stop"}
    method = config["workflow"]["method"]
    use_current_state = config["workflow"].get("state_contract") == CURRENT_STATE_CONTRACT
    while True:
        if time.monotonic() >= deadline:
            termination = "wall_time"
            break
        router_state = _router_payload(state, environment, config)
        if method == "e1":
            terminal = state.artifacts and state.artifacts[-1].status in ("complete", "infeasible")
            action = "STOP" if terminal else "single_agent"
            decision = {"action": action, "valid": True, "usage": {}}
        else:
            decision = policy.select(router_state, state, deadline)
            action = decision.get("action") if decision.get("valid") else "STOP"
        _add_usage(usage, decision.get("usage", {}))
        event = {
            "step": len(state.artifacts),
            "router_state": router_state,
            "decision": decision,
            "action": action,
        }
        if action == "STOP":
            termination = "policy_stop" if decision.get("valid") else "invalid_router_output"
            finalization = (
                _emit_final_response(state, environment, use_current_state=use_current_state)
                if decision.get("valid")
                else {"response_emitted": False, "reason": "invalid_router_output"}
            )
            state_event = {**event, "termination": True, "finalization": finalization}
            state.trajectory.append(state_event)
            break
        if state.executor_steps >= config["budget"]["max_executor_steps"]:
            event["blocked"] = "executor_budget"
            state.trajectory.append(event)
            termination = "executor_budget"
            break
        alias = config["expert_pool"][action]
        try:
            result = _dispatch(
                action,
                state,
                environment,
                clients[alias],
                clients[config["user_simulator_model"]],
                config,
                deadline,
            )
            event["executor"] = result
            _add_usage(usage, result["usage"])
        except Exception as exc:
            event["executor_error"] = {"type": type(exc).__name__, "message": str(exc)[:500]}
            if isinstance(exc, ArtifactOutputError):
                event["executor_error"]["artifact_failures"] = exc.failures
                _add_usage(usage, exc.usage)
            state.executor_steps += 1
            termination = "executor_error"
            state.trajectory.append(event)
            break
        state.trajectory.append(event)
    official = environment.evaluate().as_dict()
    public = {
        "task_id": state.task_id,
        "protocol": PROTOCOL,
        "termination_reason": termination,
        "executor_steps": state.executor_steps,
        "tool_calls": state.tool_calls,
        "role_counts": state.role_counts,
        "usage": usage,
        "trajectory": state.trajectory,
        "finalization": finalization,
        "diagnostics": {
            "unnecessary_mutations": sum(
                1 for event in state.action_ledger if event.get("error")
            ),
            "duplicate_role_dispatches": sum(max(0, count - 1) for count in state.role_counts.values()),
            "clarification_turns": state.role_counts.get("clarification_specialist", 0),
            "tool_errors": sum(bool(event.get("error")) for event in state.tool_events),
            "clarification_messages_sent": sum(
                artifact.producer in ("clarification_specialist", "single_agent")
                and artifact.status == "needs_input"
                and artifact.artifact_id in state.emitted_message_artifact_ids
                for artifact in state.artifacts
            ),
            "internal_response_candidates": sum(
                bool(artifact.message_to_user)
                and artifact.artifact_id not in state.emitted_message_artifact_ids
                for artifact in state.artifacts
            ),
        },
    }
    private = {"task_id": state.task_id, "categories": list(state.categories), "metrics": official}
    if config["workflow"].get("executor_context") == "journal_v1":
        public["executor_context"] = "journal_v1"
    if use_current_state:
        public["state_contract"] = CURRENT_STATE_CONTRACT
        if config["workflow"].get("routing_streaks"):
            public["routing_streaks"] = True
    return public, private


def _first_executor_error(public: dict) -> dict | None:
    for event in public.get("trajectory", []):
        if event.get("executor_error"):
            return event["executor_error"]
    return None


def run_episode_with_retry(spec: dict, scenarios: dict, config: dict, clients: dict,
                           policy) -> tuple[dict, dict]:
    """Run a fresh environment per attempt and return only the final attempt trace."""
    retry_config = config.get("retry", {})
    max_retries = retry_config.get("max_episode_retries", 0)
    retry_reasons = set(retry_config.get("termination_reasons", []))
    attempts: list[dict] = []
    private = {}

    for attempt_index in range(max_retries + 1):
        public, private = run_episode(spec, scenarios, config, clients, policy)
        attempts.append(public)
        if public.get("termination_reason") not in retry_reasons or attempt_index >= max_retries:
            break

    final = attempts[-1]
    combined_usage: dict[str, float] = {}
    for attempt in attempts:
        for key, value in attempt.get("usage", {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                combined_usage[key] = combined_usage.get(key, 0) + value
    final["usage"] = combined_usage
    final["attempt_count"] = len(attempts)
    final["retry_reason"] = (
        attempts[0].get("termination_reason") if len(attempts) > 1 else None
    )
    final["first_attempt_error"] = (
        _first_executor_error(attempts[0]) if len(attempts) > 1 else None
    )
    return final, private

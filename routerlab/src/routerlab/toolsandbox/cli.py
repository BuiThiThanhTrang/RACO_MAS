from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from ..database.clients import ChatClient
from . import PROTOCOL, UPSTREAM_REVISION
from .config import config_digest, load_config
from .contracts import ACTIONS, EpisodeState
from .current_state import CURRENT_STATE_CONTRACT, current_payload
from .evaluator import aggregate
from .official import (
    RAPID_API_TOOLS,
    ToolSandboxUnavailable,
    build_manifest,
    installed_revision,
    load_named_scenarios,
)
from .policies import BaselinePolicy, GenerativePolicy, TypedPolicy
from .runlog import RunStore
from .workflow import run_episode_with_retry


def _read(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: str | Path, value: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def inventory_command(args) -> int:
    manifest = build_manifest(args.seed, include_augmented=args.include_augmented)
    _write(args.output, manifest)
    print(f"ToolSandbox inventory: {len(manifest['episodes'])} scenarios")
    return 0


def pilot_command(args) -> int:
    source = _read(args.inventory)
    rng = random.Random(args.seed)
    episodes = list(source.get("episodes", []))
    rng.shuffle(episodes)
    selected, covered = [], set()
    while episodes and len(selected) < args.limit:
        best_index = max(
            range(len(episodes)),
            key=lambda i: len(set(episodes[i].get("categories", [])) - covered),
        )
        item = episodes.pop(best_index)
        selected.append(item)
        covered.update(item.get("categories", []))
    output = {**source, "pilot_seed": args.seed, "episodes": selected}
    _write(args.output, output)
    print(f"ToolSandbox pilot: {len(selected)} scenarios, {len(covered)} categories")
    return 0


def _preflight(config: dict, *, require_credentials: bool = True) -> dict:
    errors = []
    if config["protocol"].get("upstream_revision") != UPSTREAM_REVISION:
        errors.append(f"ToolSandbox revision must be pinned to {UPSTREAM_REVISION}")
    actual_revision = installed_revision()
    if actual_revision != UPSTREAM_REVISION:
        errors.append(
            "Installed ToolSandbox revision is "
            f"{actual_revision or 'unknown'}; expected {UPSTREAM_REVISION}"
        )
    try:
        manifest = _read(config["dataset"]["manifest"])
        scenarios = load_named_scenarios(config["dataset"]["seed"])
        missing = [item["task_id"] for item in manifest.get("episodes", []) if item["task_id"] not in scenarios]
        if missing:
            errors.append(f"Unknown scenario ids: {missing[:5]}")
        needs_rapid = any(
            RAPID_API_TOOLS.intersection(item.get("required_tools", []))
            for item in manifest.get("episodes", [])
        )
        if needs_rapid and not os.getenv("RAPID_API_KEY"):
            errors.append("RAPID_API_KEY is required by map/weather/stock/currency scenarios in this manifest")
    except Exception as exc:
        return {"ok": False, "errors": [f"ToolSandbox dataset: {exc}"]}
    if require_credentials:
        aliases = set(config["expert_pool"].values()) | {config["user_simulator_model"]}
        if config["workflow"].get("router") == "model":
            aliases.add("__router__")
        for alias in aliases:
            settings = config["router_model"] if alias == "__router__" else config["models"][alias]
            endpoint_env = settings.get("endpoint_env")
            if endpoint_env:
                if not os.getenv(endpoint_env):
                    errors.append(f"{alias}: missing environment variable {endpoint_env}")
            elif not settings.get("base_url"):
                errors.append(f"{alias}: missing model endpoint")
            api_key_env = settings.get("api_key_env")
            if not api_key_env or not os.getenv(api_key_env):
                errors.append(f"{alias}: missing environment variable {api_key_env or 'api_key_env'}")
            if settings.get("context_limit", 0) < 16384:
                errors.append(f"{alias}: context_limit must be >= 16384")
        if config["workflow"].get("router") == "decision_model":
            try:
                from ..config import DecisionModelConfig
                from ..decision_models import resolve_decision_model
                resolved = resolve_decision_model(DecisionModelConfig(**config["router_model"]))
                if resolved.api_key_env and not os.getenv(resolved.api_key_env):
                    errors.append(f"typed_router: missing environment variable {resolved.api_key_env}")
            except Exception as exc:
                errors.append(f"typed_router: {exc}")
    return {
        "ok": not errors,
        "errors": errors,
        "episodes": len(manifest.get("episodes", [])),
        "upstream_revision": UPSTREAM_REVISION,
        "installed_revision": actual_revision,
    }


def preflight_command(args) -> int:
    report = _preflight(load_config(args.config), require_credentials=not args.offline)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def probe_command(args) -> int:
    config = load_config(args.config)
    aliases = set(config["expert_pool"].values()) | {config["user_simulator_model"]}
    if config["workflow"].get("router") == "model":
        aliases.add("__router__")
    reports = {}
    for alias in sorted(aliases):
        settings = config["router_model"] if alias == "__router__" else config["models"][alias]
        try:
            response = ChatClient(settings, config["requests"]).call(
                [{"role": "user", "content": 'Return only {"ok":true}.'}],
                max_tokens=128,
                deadline=time.monotonic() + 60,
                timeout=config["requests"]["executor_timeout_seconds"],
            )
            reports[alias] = {
                "ok": bool(response["text"].strip()),
                "checkpoint": settings["checkpoint"],
                "resolved_model": response["resolved_model"],
                "finish_reason": response["finish_reason"],
                "text": response["text"],
                "usage": response["usage"],
            }
        except Exception as exc:
            reports[alias] = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:500]}
    if config["workflow"].get("router") == "decision_model":
        try:
            policy = TypedPolicy(config)
            payload = {
                "protocol_version": PROTOCOL,
                "task_id": "probe",
                "user_dialogue": [{"role": "user", "content": "Send a message after finding the contact."}],
                "current_state": {
                    "open_requirements": [], "evidence": [], "artifacts": [], "active_issues": [],
                },
                "recent_events": [],
                "coordination": {
                    "last_selected_role": None, "same_role_streak": 0,
                    "no_progress_streak": 0, "final_response_ready": False,
                    "final_response_artifact_id": None,
                },
                "available_capabilities_by_role": {
                    "clarification_specialist": ["user_clarification"],
                    "personal_context_retriever": ["personal_data_read"],
                },
                "allowed_actions": list(ACTIONS),
                "budget": {"executor_steps_remaining": 8, "tool_calls_remaining": 12},
            }
            if config["workflow"].get("state_contract") == CURRENT_STATE_CONTRACT:
                state = EpisodeState("probe", (), dialogue=payload["user_dialogue"])
                budget = config["budget"]
                payload = {
                    **current_payload(state, budget["max_executor_steps"], budget["max_tool_calls"]),
                    "allowed_actions": payload["allowed_actions"],
                    "available_capabilities_by_role": payload["available_capabilities_by_role"],
                    "coordination": {"final_response_ready": False},
                    "last_dispatch": None,
                }
                if config["workflow"].get("routing_streaks"):
                    payload["coordination"].update(state.dispatch_streaks())
            decision = policy.select(payload, None, time.monotonic() + 60)
            reports["typed_router"] = {"ok": bool(decision.get("valid")), "action": decision.get("action")}
        except Exception as exc:
            reports["typed_router"] = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:500]}
    report = {"ok": all(item["ok"] for item in reports.values()), "models": reports,
              "config_hash": config_digest(config)}
    _write(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def run_command(args) -> int:
    config = load_config(args.config)
    report = _preflight(config)
    if not report["ok"]:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1
    manifest = _read(config["dataset"]["manifest"])
    scenarios = load_named_scenarios(config["dataset"]["seed"])
    store = RunStore(Path(config["output_dir"]) / config["run_name"] / args.run_id, resume=args.resume)
    clients = {alias: ChatClient(settings, config["requests"]) for alias, settings in config["models"].items()}
    method, router = config["workflow"]["method"], config["workflow"].get("router")
    if method == "e2":
        policy = BaselinePolicy("fixed", config["workflow"].get("fixed_sequence"))
    elif method == "e3" and router == "heuristic":
        policy = BaselinePolicy("heuristic")
    elif method == "e3" and router == "decision_model":
        policy = TypedPolicy(config)
    elif method == "e3":
        policy = GenerativePolicy(ChatClient(config["router_model"], config["requests"]), config)
    else:
        policy = None
    episodes = manifest["episodes"][:args.limit] if args.limit else manifest["episodes"]
    for index, spec in enumerate(episodes, 1):
        if spec["task_id"] in store.completed:
            continue
        print(f"[{index}/{len(episodes)}] {spec['task_id']}", flush=True)
        public, private = run_episode_with_retry(spec, scenarios, config, clients, policy)
        store.write(public, private)
    print(json.dumps(store.summarize(), indent=2))
    return 0


def summarize_command(args) -> int:
    run_dir = Path(args.run_dir)
    public = [json.loads(line) for line in (run_dir / "public_trace.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    private = [json.loads(line) for line in (run_dir / "private_eval.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [item["metrics"] for item in private]
    role_totals, terminations = {}, {}
    for item in public:
        terminations[item["termination_reason"]] = terminations.get(item["termination_reason"], 0) + 1
        for role, count in item.get("role_counts", {}).items():
            role_totals[role] = role_totals.get(role, 0) + count
    by_category = {}
    for item in private:
        for category in item.get("categories", []):
            by_category.setdefault(category, []).append(item["metrics"])
    report = {
        **aggregate(rows),
        "by_category": {key: aggregate(value) for key, value in sorted(by_category.items())},
        "mean_executor_steps": sum(x["executor_steps"] for x in public) / len(public) if public else 0,
        "mean_tool_calls": sum(x["tool_calls"] for x in public) / len(public) if public else 0,
        "role_dispatches": role_totals,
        "termination_reasons": terminations,
    }
    output = Path(args.output) if args.output else run_dir / "summary.json"
    _write(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def add_parser(subparsers) -> None:
    root = subparsers.add_parser("toolsandbox", help="ToolSandbox sequential routing benchmark")
    commands = root.add_subparsers(dest="toolsandbox_command", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--output", required=True)
    inventory.add_argument("--seed", type=int, default=42)
    inventory.add_argument("--include-augmented", action="store_true")
    inventory.set_defaults(handler=inventory_command)
    pilot = commands.add_parser("pilot-manifest")
    pilot.add_argument("--inventory", required=True)
    pilot.add_argument("--output", required=True)
    pilot.add_argument("--limit", type=int, default=30)
    pilot.add_argument("--seed", type=int, default=42)
    pilot.set_defaults(handler=pilot_command)
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--config", required=True)
    preflight.add_argument("--offline", action="store_true")
    preflight.set_defaults(handler=preflight_command)
    probe = commands.add_parser("probe")
    probe.add_argument("--config", required=True)
    probe.add_argument("--output", required=True)
    probe.set_defaults(handler=probe_command)
    run = commands.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--run-id", required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--resume", action="store_true")
    run.set_defaults(handler=run_command)
    summarize = commands.add_parser("summarize")
    summarize.add_argument("--run-dir", required=True)
    summarize.add_argument("--output")
    summarize.set_defaults(handler=summarize_command)

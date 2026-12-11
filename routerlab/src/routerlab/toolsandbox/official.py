from __future__ import annotations

import copy
import importlib.metadata
import inspect
import json
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, Union, get_args, get_origin

from . import PROTOCOL
from .contracts import (
    ALL_AGENT_TOOLS,
    CAPABILITY_GROUP_TOOLS,
    MUTATION_TOOLS,
    ROLE_TOOLS,
    ROUTED_ROLES,
)
from .currency import install_currency_converter5


RAPID_API_TOOLS = {
    "search_lat_lon",
    "search_location_around_lat_lon",
    "search_weather_around_lat_lon",
    "search_stock",
    "convert_currency",
}


class ToolSandboxUnavailable(RuntimeError):
    pass


def installed_revision() -> str | None:
    """Return the VCS commit recorded by a direct-url ToolSandbox install."""
    try:
        distribution = importlib.metadata.distribution("tool-sandbox")
        raw = distribution.read_text("direct_url.json")
        if not raw:
            return None
        return json.loads(raw).get("vcs_info", {}).get("commit_id")
    except (importlib.metadata.PackageNotFoundError, json.JSONDecodeError):
        return None


def _imports():
    try:
        import attrs
        from tool_sandbox.common.execution_context import (
            DatabaseNamespace,
            RoleType,
            get_current_context,
            set_current_context,
        )
        from tool_sandbox.common.message_conversion import Message
        from tool_sandbox.common.tool_discovery import ToolBackend
        from tool_sandbox.roles.base_role import BaseRole
        from tool_sandbox.roles.execution_environment import ExecutionEnvironment
        install_currency_converter5()
        from tool_sandbox.scenarios import named_scenarios
    except ImportError as exc:
        raise ToolSandboxUnavailable(
            "ToolSandbox is not installed. See docs/TOOL_SANDBOX_RUN_GUIDE_VI.md."
        ) from exc
    return {
        "attrs": attrs,
        "DatabaseNamespace": DatabaseNamespace,
        "RoleType": RoleType,
        "get_current_context": get_current_context,
        "set_current_context": set_current_context,
        "Message": Message,
        "ToolBackend": ToolBackend,
        "BaseRole": BaseRole,
        "ExecutionEnvironment": ExecutionEnvironment,
        "named_scenarios": named_scenarios,
    }


def _json_type(annotation: Any) -> dict:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        values = list(args)
        result = {"enum": values}
        if values:
            result["type"] = {str: "string", int: "integer", float: "number", bool: "boolean"}.get(type(values[0]), "string")
        return result
    if origin in (Union, getattr(__import__("types"), "UnionType")):
        choices = [_json_type(arg) for arg in args if arg is not type(None)]
        return choices[0] if len(choices) == 1 else {"anyOf": choices}
    if origin in (list, tuple, set):
        return {"type": "array", "items": _json_type(args[0]) if args else {}}
    if origin is dict:
        return {"type": "object"}
    return {"type": {str: "string", int: "integer", float: "number", bool: "boolean"}.get(annotation, "string")}


def _tool_schema(name: str, tool) -> dict:
    signature = inspect.signature(tool)
    properties, required = {}, []
    doc = inspect.getdoc(tool) or ""
    description = doc.split("Args:", 1)[0].strip()
    arg_docs = dict(re.findall(r"^\s{4}(\w+):\s*(.+)$", doc, re.M))
    for parameter in signature.parameters.values():
        schema = _json_type(parameter.annotation)
        if parameter.name in arg_docs:
            schema["description"] = arg_docs[parameter.name].strip()
        properties[parameter.name] = schema
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter.name)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def load_named_scenarios(seed: int) -> dict:
    api = _imports()
    random.seed(seed)
    return api["named_scenarios"](preferred_tool_backend=api["ToolBackend"].DEFAULT)


def build_manifest(seed: int, *, include_augmented: bool = False) -> dict:
    scenarios = load_named_scenarios(seed)
    episodes = []
    for name, scenario in sorted(scenarios.items()):
        categories = [str(value) for value in scenario.categories]
        augmented = "NO_DISTRACTION_TOOLS" not in categories
        if augmented and not include_augmented:
            continue
        required_tools = sorted(
            tool for tool in (scenario.starting_context.tool_allow_list or [])
            if tool != "end_conversation"
        )
        episodes.append({
            "task_id": name,
            "categories": categories,
            "required_tools": required_tools,
        })
    return {
        "benchmark": "apple/ToolSandbox",
        "protocol": PROTOCOL,
        "seed": seed,
        "episodes": episodes,
    }


@dataclass
class OfficialResult:
    similarity: float
    milestone_similarity: float
    minefield_similarity: float
    turn_count: int
    milestone_matches: int
    minefield_matches: int

    def as_dict(self) -> dict:
        return {
            "similarity": self.similarity,
            "milestone_similarity": self.milestone_similarity,
            "minefield_similarity": self.minefield_similarity,
            "turn_count": self.turn_count,
        }


class OfficialEnvironment:
    def __init__(self, scenarios: dict, scenario_name: str):
        if scenario_name not in scenarios:
            raise KeyError(f"Unknown ToolSandbox scenario: {scenario_name}")
        self.api = _imports()
        self.scenario_name = scenario_name
        self.scenario = copy.deepcopy(scenarios[scenario_name])
        self.context = copy.deepcopy(self.scenario.starting_context)
        self.api["set_current_context"](self.context)
        self.execution_environment = self.api["ExecutionEnvironment"]()
        self._initialize_console()

    def _initialize_console(self) -> None:
        namespace = self.api["DatabaseNamespace"].SANDBOX
        roles = self.api["RoleType"]
        database = self.context.get_database(
            namespace,
            drop_sandbox_message_index=False,
            get_all_history_snapshots=True,
        )
        max_index = self.context.max_sandbox_message_index
        for index in range(max_index + 1):
            if (
                database["recipient"][index] == roles.EXECUTION_ENVIRONMENT
                and database["sender"][index] == roles.SYSTEM
            ):
                self.execution_environment.respond(ending_index=index)
        self.context = self.api["get_current_context"]()

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.scenario.categories)

    def _messages(self) -> list:
        return self.api["BaseRole"].get_messages()

    def dialogue(self) -> list[dict[str, str]]:
        roles = self.api["RoleType"]
        result = []
        for message in self._messages():
            visible = list(message.visible_to or ())
            if roles.AGENT not in visible:
                continue
            if message.sender == roles.USER and message.recipient == roles.AGENT:
                result.append({"role": "user", "content": message.content})
            elif message.sender == roles.AGENT and message.recipient == roles.USER:
                result.append({"role": "assistant", "content": message.content})
        return result

    def _all_agent_tools(self) -> dict:
        roles = self.api["RoleType"]
        available = self.context.get_available_tools(scrambling_allowed=True)
        return {
            name: tool for name, tool in available.items()
            if roles.AGENT in getattr(tool, "visible_to", (roles.AGENT,))
        }

    def available_tools(self, role: str) -> dict:
        allowed = ALL_AGENT_TOOLS if role == "single_agent" else ROLE_TOOLS[role]
        tools = {
            name: tool for name, tool in self._all_agent_tools().items()
            if tool.__name__ in allowed
        }
        return tools

    def tool_schemas(self, role: str) -> list[dict]:
        return [_tool_schema(name, tool) for name, tool in self.available_tools(role).items()]

    def available_capabilities_by_role(self) -> dict[str, list[str]]:
        """Expose scenario-enabled capability groups, not tool-selection details."""
        result = {"clarification_specialist": ["user_clarification"]}
        for role in ROUTED_ROLES:
            if role == "clarification_specialist":
                continue
            available = {tool.__name__ for tool in self.available_tools(role).values()}
            result[role] = [
                group
                for group, tools in CAPABILITY_GROUP_TOOLS.items()
                if available.intersection(tools)
            ]
        return result

    def validate_registry(self) -> dict:
        actual = {tool.__name__ for tool in self._all_agent_tools().values()}
        unknown = sorted(actual - ALL_AGENT_TOOLS)
        return {"ok": not unknown, "scenario_tools": len(actual), "unclassified_tools": unknown}

    def _add_message(self, message) -> None:
        row = self.api["attrs"].asdict(message)
        self.context.add_to_database(self.api["DatabaseNamespace"].SANDBOX, rows=[row])

    def add_agent_message(self, content: str) -> None:
        roles = self.api["RoleType"]
        self._add_message(self.api["Message"](
            sender=roles.AGENT, recipient=roles.USER, content=content
        ))

    def add_user_message(self, content: str) -> None:
        roles = self.api["RoleType"]
        self._add_message(self.api["Message"](
            sender=roles.USER, recipient=roles.AGENT, content=content
        ))

    def user_simulator_messages(self) -> list[dict]:
        roles = self.api["RoleType"]
        output = []
        for message in self._messages():
            if roles.USER not in list(message.visible_to or ()):
                continue
            if message.sender == roles.SYSTEM and message.recipient == roles.USER:
                output.append({"role": "system", "content": message.content})
            elif message.sender == roles.AGENT and message.recipient == roles.USER:
                output.append({"role": "user", "content": message.content})
            elif message.sender == roles.USER and message.recipient == roles.AGENT:
                output.append({"role": "assistant", "content": message.content})
        if not any(item["role"] == "system" for item in output):
            output.insert(0, {
                "role": "system",
                "content": "Simulate the benchmark user consistently. Answer only from the user information supplied.",
            })
        return output

    def execute_tool_calls(self, role: str, calls: list[dict], *, start_index: int) -> list[dict]:
        roles = self.api["RoleType"]
        available = self.available_tools(role)
        events = []
        for offset, call in enumerate(calls):
            event_id = f"tool-{start_index + offset + 1}"
            agent_name = str(call.get("name", ""))
            tool = available.get(agent_name)
            if tool is None:
                events.append({
                    "event_id": event_id,
                    "tool": agent_name,
                    "arguments": call.get("arguments", {}),
                    "error": "tool_not_allowed_for_role",
                    "mutation": False,
                })
                continue
            actual_name = tool.__name__
            safe_id = re.sub(r"\W", "_", str(call.get("id") or event_id))
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            code = (
                f"{safe_id}_parameters = {arguments!r}\n"
                f"{safe_id}_response = {actual_name}(**{safe_id}_parameters)\n"
                f"print(repr({safe_id}_response))"
            )
            self._add_message(self.api["Message"](
                sender=roles.AGENT,
                recipient=roles.EXECUTION_ENVIRONMENT,
                content=code,
                openai_tool_call_id=str(call.get("id") or event_id),
                openai_function_name=agent_name,
            ))
            self.execution_environment.respond()
            self.context = self.api["get_current_context"]()
            response = self._messages()[-1]
            events.append({
                "event_id": event_id,
                "tool": actual_name,
                "agent_facing_tool": agent_name,
                "arguments": arguments,
                "result": response.content[:6000],
                "error": response.tool_call_exception,
                "mutation": actual_name in MUTATION_TOOLS,
            })
        return events

    def simulate_user(self, client, config: dict, deadline: float) -> dict:
        response = client.call(
            self.user_simulator_messages(),
            max_tokens=config["output_caps"]["user_simulator"],
            deadline=deadline,
            timeout=config["requests"]["executor_timeout_seconds"],
        )
        text = response["text"].strip()
        if not text:
            raise ValueError("User simulator returned an empty response")
        self.add_user_message(text)
        return response

    def evaluate(self) -> OfficialResult:
        value = self.scenario.evaluation.evaluate(
            execution_context=self.context,
            max_turn_count=self.scenario.max_messages,
        )
        return OfficialResult(
            similarity=float(value.similarity),
            milestone_similarity=float(value.milestone_similarity),
            minefield_similarity=float(value.minefield_similarity),
            turn_count=int(value.turn_count),
            milestone_matches=len(value.milestone_mapping),
            minefield_matches=len(value.minefield_mapping),
        )

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict

from ..contracts import ModelUsage


class ServiceError(RuntimeError):
    def __init__(self, message: str, attempts: list[dict] | None = None):
        super().__init__(message)
        self.attempts = attempts or []


def _safe_error(exc: Exception) -> dict:
    body = getattr(exc, "body", None)
    payload = body.get("error", body) if isinstance(body, dict) else None
    if not isinstance(payload, dict):
        return {}
    result = {}
    for source, target in (("type", "provider_type"), ("code", "provider_code"), ("message", "provider_message")):
        if payload.get(source) is not None:
            value = str(payload[source]).replace("\n", " ")[:500]
            value = re.sub(r"hf_[A-Za-z0-9_-]+", "[REDACTED]", value)
            result[target] = value
    return result


class ChatClient:
    def __init__(self, settings: dict, request_settings: dict):
        from openai import OpenAI
        self.settings, self.request_settings = settings, request_settings
        endpoint = os.getenv(settings.get("endpoint_env", ""), settings.get("base_url", ""))
        key = os.getenv(settings.get("api_key_env", ""), "")
        if not endpoint or not key:
            raise ValueError("Model endpoint/API key environment variables are missing")
        self.client = OpenAI(base_url=endpoint, api_key=key, max_retries=0)

    def call(self, messages: list[dict], *, max_tokens: int, deadline: float, timeout: float,
             tools: list[dict] | None = None, response_format: dict | None = None,
             extra_body: dict | None = None) -> dict:
        body = {"model": self.settings["checkpoint"], "messages": messages, "max_tokens": max_tokens}
        for key in ("temperature", "top_p", "reasoning_effort"):
            if self.settings.get(key) is not None:
                body[key] = self.settings[key]
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if response_format is not None:
            body["response_format"] = response_format
        extra = {**self.settings.get("extra_body", {}), **(extra_body or {})}
        if extra:
            body["extra_body"] = extra
        attempts, started = [], time.monotonic()
        response = None
        for attempt in range(self.request_settings["max_transient_retries"] + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ServiceError("Episode deadline exceeded", attempts)
            before = time.monotonic()
            try:
                response = self.client.chat.completions.create(**body, timeout=min(timeout, remaining))
                attempts.append({"attempt": attempt + 1, "status": "ok",
                                 "latency_ms": (time.monotonic() - before) * 1000})
                break
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                item = {"attempt": attempt + 1, "status": status, "error_type": type(exc).__name__}
                item.update(_safe_error(exc))
                attempts.append(item)
                if status not in (429, 500, 502, 503, 504) or attempt >= self.request_settings["max_transient_retries"]:
                    raise ServiceError(f"Model request failed: status={status}", attempts) from exc
                time.sleep(min(2, max(0, deadline - time.monotonic())))
        assert response is not None
        choice, message = response.choices[0], response.choices[0].message
        usage = response.usage.model_dump() if response.usage else {}
        tool_calls = []
        for call in getattr(message, "tool_calls", None) or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append({"id": call.id, "type": "function", "name": call.function.name,
                               "arguments": arguments, "raw_arguments": call.function.arguments})
        return {
            "text": message.content or "",
            "tool_calls": tool_calls,
            "assistant_message": message.model_dump(exclude_none=True),
            "resolved_model": response.model,
            "finish_reason": choice.finish_reason,
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "usage": asdict(ModelUsage(input_tokens=usage.get("prompt_tokens", 0) or 0,
                                        output_tokens=usage.get("completion_tokens", 0) or 0,
                                        cost_usd=float(usage.get("cost", 0) or 0))),
            "attempts": attempts,
            "latency_ms": (time.monotonic() - started) * 1000,
        }


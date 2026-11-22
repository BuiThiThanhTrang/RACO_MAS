from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import Any

from .config import ModelConfig
from .contracts import ModelResponse, ModelUsage


_HF_403_RETRY_DELAYS_SECONDS = (5.0, 15.0, 30.0)
_HF_MIN_INTERVAL_ENV = "ROUTERLAB_HF_MIN_INTERVAL_SECONDS"


class ModelRequestError(RuntimeError):
    """Provider request failure with safe endpoint and response diagnostics."""


def _status_code(exc: Exception) -> int | None:
    value = getattr(exc, "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _retry_after_seconds(exc: Exception, fallback: float) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw = headers.get("retry-after")
        try:
            if raw is not None:
                return max(0.0, min(float(raw), 60.0))
        except (TypeError, ValueError):
            pass
    return fallback


def _configured_hf_min_interval() -> float:
    raw = os.getenv(_HF_MIN_INTERVAL_ENV, "").strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw))
    except ValueError as exc:
        raise ValueError(
            f"{_HF_MIN_INTERVAL_ENV} must be a non-negative number"
        ) from exc


def _safe_provider_error(
    exc: Exception,
    *,
    checkpoint: str,
    base_url: str | None,
    attempts: int,
) -> ModelRequestError:
    response = getattr(exc, "response", None)
    response_text = getattr(response, "text", None)
    body = getattr(exc, "body", None)
    detail = body if body not in (None, "") else response_text
    detail_text = repr(detail)[:1000] if detail not in (None, "") else "<empty>"
    request_id = getattr(exc, "request_id", None)
    return ModelRequestError(
        "Model request failed: "
        f"checkpoint={checkpoint!r}, base_url={base_url!r}, "
        f"status={_status_code(exc)!r}, attempts={attempts}, "
        f"request_id={request_id!r}, response={detail_text}"
    )


class ModelClient(ABC):
    @abstractmethod
    def generate(self, messages: list[dict[str, str]]) -> ModelResponse:
        raise NotImplementedError

    def count_tokens(self, messages: list[dict[str, str]]) -> tuple[int, str]:
        # Safe fallback for remote clients whose exact tokenizer is unavailable.
        # The method is surfaced in request audit logs and must not be represented
        # as an exact provider token count.
        text = "\n".join(item.get("content", "") for item in messages)
        return max(1, (len(text.encode("utf-8")) + 3) // 4), "utf8_bytes_estimate_v1"


class ReplayModelClient(ModelClient):
    """Deterministic client used by unit and integration tests."""

    def __init__(self, responses: Iterable[str] | Callable[[list[dict[str, str]]], str]):
        self._callable = responses if callable(responses) else None
        self._responses = iter(()) if callable(responses) else iter(responses)

    def generate(self, messages: list[dict[str, str]]) -> ModelResponse:
        text = self._callable(messages) if self._callable else next(self._responses)
        return ModelResponse(
            text=text,
            usage=ModelUsage(input_tokens=1, output_tokens=1),
            model_id="replay",
        )


class OpenAICompatibleClient(ModelClient):
    def __init__(self, config: ModelConfig) -> None:
        from openai import OpenAI

        api_key = os.getenv(config.api_key_env or "OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError(f"Missing API key in {config.api_key_env or 'OPENAI_API_KEY'}")
        base_url = (
            os.getenv(config.base_url_env, "")
            if config.base_url_env
            else config.base_url
        )
        if not base_url:
            source = config.base_url_env or "expert_model.base_url"
            raise ValueError(f"Missing API base URL in {source}")
        self.config = config
        self.base_url = base_url
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self._last_hf_success_at: float | None = None
        self._local_tokenizer = None
        self._tokenizer_checked = False

    def count_tokens(self, messages: list[dict[str, str]]) -> tuple[int, str]:
        if not self._tokenizer_checked:
            self._tokenizer_checked = True
            try:
                from transformers import AutoTokenizer

                self._local_tokenizer = AutoTokenizer.from_pretrained(
                    self.config.checkpoint,
                    local_files_only=True,
                )
            except Exception:
                self._local_tokenizer = None
        if self._local_tokenizer is None:
            return super().count_tokens(messages)
        text = self._local_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return (
            len(self._local_tokenizer.encode(text, add_special_tokens=False)),
            "checkpoint_tokenizer_exact_v1",
        )

    def generate(self, messages: list[dict[str, str]]) -> ModelResponse:
        started = time.perf_counter()
        request: dict[str, Any] = {
            "model": self.config.checkpoint,
            "messages": messages,
            "max_tokens": self.config.max_output_tokens,
        }
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            request["top_p"] = self.config.top_p
        if self.config.response_format:
            request["response_format"] = {"type": self.config.response_format}
        if self.config.reasoning_effort is not None:
            request["reasoning_effort"] = self.config.reasoning_effort
        base_url = getattr(self, "base_url", self.config.base_url)
        is_huggingface = bool(base_url and "huggingface.co" in base_url.lower())
        if is_huggingface:
            min_interval = _configured_hf_min_interval()
            last_success = getattr(self, "_last_hf_success_at", None)
            if min_interval > 0 and last_success is not None:
                elapsed = time.monotonic() - last_success
                delay = max(0.0, min_interval - elapsed)
                if delay > 0:
                    print(
                        "Pacing Hugging Face request: "
                        f"waiting {delay:g}s for {self.config.checkpoint}",
                        flush=True,
                    )
                    time.sleep(delay)
        attempts = 0
        while True:
            attempts += 1
            try:
                response = self.client.chat.completions.create(**request)
                if is_huggingface:
                    self._last_hf_success_at = time.monotonic()
                break
            except Exception as exc:
                status = _status_code(exc)
                retry_index = attempts - 1
                if (
                    is_huggingface
                    and status == 403
                    and retry_index < len(_HF_403_RETRY_DELAYS_SECONDS)
                ):
                    delay = _retry_after_seconds(
                        exc, _HF_403_RETRY_DELAYS_SECONDS[retry_index]
                    )
                    print(
                        "Transient Hugging Face 403: "
                        f"retry {attempts}/{len(_HF_403_RETRY_DELAYS_SECONDS)} "
                        f"for {self.config.checkpoint} after {delay:g}s",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                if status is not None:
                    raise _safe_provider_error(
                        exc,
                        checkpoint=self.config.checkpoint,
                        base_url=base_url,
                        attempts=attempts,
                    ) from exc
                raise
        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = response.usage
        usage_payload = (
            usage.model_dump() if usage and hasattr(usage, "model_dump") else {}
        )
        reported_cost = (
            getattr(usage, "cost", None) if usage is not None else None
        ) or usage_payload.get("cost", 0.0)
        return ModelResponse(
            text=response.choices[0].message.content or "",
            usage=ModelUsage(
                input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                cost_usd=float(reported_cost or 0.0),
            ),
            latency_ms=latency_ms,
            model_id=str(getattr(response, "model", None) or self.config.checkpoint),
        )


class TransformersClient(ModelClient):
    def __init__(self, config: ModelConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(config.checkpoint)
        dtype_name = config.dtype.strip().lower()
        if dtype_name == "auto":
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        else:
            dtypes = {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }
            if dtype_name not in dtypes:
                raise ValueError(
                    "Unsupported dtype. Use auto, float32, float16 or bfloat16."
                )
            dtype = dtypes[dtype_name]
        automatic_maps = {"auto", "balanced", "balanced_low_0", "sequential"}
        device_map = (
            config.device
            if config.device in automatic_maps
            else {"": config.device}
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            config.checkpoint,
            torch_dtype=dtype,
            device_map=device_map,
        )

    def count_tokens(self, messages: list[dict[str, str]]) -> tuple[int, str]:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return (
            len(self.tokenizer.encode(text, add_special_tokens=False)),
            "checkpoint_tokenizer_exact_v1",
        )

    def generate(self, messages: list[dict[str, str]]) -> ModelResponse:
        torch = self.torch
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        temperature = self.config.temperature or 0.0
        top_p = self.config.top_p if self.config.top_p is not None else 1.0
        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_output_tokens,
                do_sample=temperature > 0.0,
                temperature=max(temperature, 1e-6),
                top_p=top_p,
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        generated = output_ids[:, inputs.input_ids.shape[1] :]
        return ModelResponse(
            text=self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0],
            usage=ModelUsage(
                input_tokens=int(inputs.input_ids.numel()),
                output_tokens=int(generated.numel()),
            ),
            latency_ms=latency_ms,
            model_id=self.config.checkpoint,
        )


def build_model_client(config: ModelConfig) -> ModelClient:
    backend = config.backend.strip().lower()
    if backend == "openai_compatible":
        return OpenAICompatibleClient(config)
    if backend == "transformers":
        return TransformersClient(config)
    raise ValueError(f"Unsupported model backend: {config.backend!r}")

from __future__ import annotations

import unittest
import os
from types import SimpleNamespace
from unittest.mock import patch

from routerlab.config import ModelConfig
from routerlab.model import OpenAICompatibleClient


class _FakeCompletions:
    def __init__(self) -> None:
        self.request = None

    def create(self, **kwargs):
        self.request = kwargs
        usage = SimpleNamespace(
            prompt_tokens=25,
            completion_tokens=7,
            cost=0.00012,
        )
        usage.model_dump = lambda: {"cost": 0.00012}
        return SimpleNamespace(
            model="openai/gpt-6-sol-20261101",
            usage=usage,
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"STOP"}'))],
        )


class _FakeStatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code
        self.body = {"error": "temporary provider denial"}
        self.request_id = "req-test"
        self.response = SimpleNamespace(headers={"retry-after": "0"}, text="")


class _FlakyCompletions(_FakeCompletions):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise _FakeStatusError(403)
        return super().create(**kwargs)


class OpenAICompatibleClientTests(unittest.TestCase):
    def test_optional_sampling_params_and_json_mode(self):
        config = ModelConfig(
            backend="openai_compatible",
            checkpoint="openai/gpt-6-sol",
            temperature=None,
            top_p=None,
            max_output_tokens=512,
            response_format="json_object",
            reasoning_effort="low",
        )
        completions = _FakeCompletions()
        client = OpenAICompatibleClient.__new__(OpenAICompatibleClient)
        client.config = config
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        result = client.generate([{"role": "user", "content": "route"}])

        self.assertNotIn("temperature", completions.request)
        self.assertNotIn("top_p", completions.request)
        self.assertEqual(
            completions.request["response_format"], {"type": "json_object"}
        )
        self.assertEqual(completions.request["max_tokens"], 512)
        self.assertEqual(completions.request["reasoning_effort"], "low")
        self.assertEqual(result.model_id, "openai/gpt-6-sol-20261101")
        self.assertEqual(result.usage.cost_usd, 0.00012)

    def test_huggingface_403_is_retried_with_provider_backoff(self):
        config = ModelConfig(
            backend="openai_compatible",
            checkpoint="Qwen/Qwen2.5-Coder-7B-Instruct:featherless",
            base_url="https://router.huggingface.co/v1",
            max_output_tokens=2048,
        )
        completions = _FlakyCompletions(failures=2)
        client = OpenAICompatibleClient.__new__(OpenAICompatibleClient)
        client.config = config
        client.base_url = config.base_url
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        with patch("routerlab.model.time.sleep") as sleep:
            result = client.generate([{"role": "user", "content": "code"}])

        self.assertEqual(completions.calls, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(result.model_id, "openai/gpt-6-sol-20261101")

    def test_huggingface_requests_can_be_paced_without_config_changes(self):
        config = ModelConfig(
            backend="openai_compatible",
            checkpoint="Qwen/Qwen2.5-Coder-7B-Instruct:featherless",
            base_url="https://router.huggingface.co/v1",
        )
        completions = _FakeCompletions()
        client = OpenAICompatibleClient.__new__(OpenAICompatibleClient)
        client.config = config
        client.base_url = config.base_url
        client._last_hf_success_at = 100.0
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=completions)
        )

        with (
            patch.dict(os.environ, {"ROUTERLAB_HF_MIN_INTERVAL_SECONDS": "60"}),
            patch("routerlab.model.time.monotonic", side_effect=[110.0, 170.0]),
            patch("routerlab.model.time.sleep") as sleep,
        ):
            client.generate([{"role": "user", "content": "code"}])

        sleep.assert_called_once_with(50.0)
        self.assertEqual(client._last_hf_success_at, 170.0)


if __name__ == "__main__":
    unittest.main()

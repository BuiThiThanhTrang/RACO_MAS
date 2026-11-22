from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from routerlab.config import (
    BudgetConfig,
    DatasetConfig,
    ModelConfig,
    ProtocolConfig,
    RunConfig,
    WorkflowConfig,
    load_config,
)
from routerlab.contracts import (
    BaseTestFeedback,
    CodeArtifact,
    EvaluationSnapshot,
    RouterDecision,
    TaskSpec,
)
from routerlab.evaluator import CodeEvaluator
from routerlab.executors import ExecutorPool, SingleAgent
from routerlab.metrics import aggregate_metrics
from routerlab.model import ReplayModelClient
from routerlab.parsing import parse_code_response, parse_structured_findings
from routerlab.protocol_v6 import (
    ArtifactLedger,
    build_executor_payload,
    python_presentation_fingerprint,
)
from routerlab.runlog import RunLogger
from routerlab.workflows import WorkflowRunner


class FakeEvaluator(CodeEvaluator):
    def __init__(self) -> None:
        self.calls: list[tuple[int, bool]] = []

    def evaluate(self, task, code, *, include_plus):
        self.calls.append((code.version, include_plus))
        passed = "return 1" in code.source
        feedback = BaseTestFeedback(
            code_version=code.version,
            status="pass" if passed else "fail",
            passed=passed,
            passed_tests=int(passed),
            total_tests=1,
            failure_count=int(not passed),
            summary="sanitized public diagnostic",
        )
        return feedback, EvaluationSnapshot(
            task_id=task.task_id,
            code_version=code.version,
            base_passed=passed,
            plus_passed=passed if include_plus else None,
            base_passed_tests=int(passed),
            base_total_tests=1,
            plus_passed_tests=int(passed) if include_plus else None,
            plus_total_tests=1 if include_plus else None,
        )


class QueueRouter:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.states = []

    def select(self, state):
        self.states.append(state)
        return RouterDecision(next(self.actions))


class RawQueueRouter(QueueRouter):
    def select(self, state):
        self.states.append(state)
        action = next(self.actions)
        return RouterDecision(
            action,
            raw_output=json.dumps({"action": action, "diagnostic": "raw"}),
        )


def v6_config(method="e3", *, max_steps=5) -> RunConfig:
    model = ModelConfig(backend="replay", checkpoint="fake")
    return RunConfig(
        run_name="test-v6",
        output_dir="runs",
        dataset=DatasetConfig(limit=1),
        expert_model=model,
        budget=BudgetConfig(
            max_steps=max_steps,
            max_base_executions=8,
            max_wall_time_seconds=10,
        ),
        workflow=WorkflowConfig(method=method, fixed_rounds=1, router="heuristic"),
        protocol=ProtocolConfig(
            version="v6", feedback_policy="sanitized_diagnostic_v2"
        ),
    )


class ProtocolV6Tests(unittest.TestCase):
    task = TaskSpec("Mbpp/1", "Write f", "f")

    def test_v6_configs_load_and_v5_remains_default(self):
        root = Path(__file__).parents[1]
        loaded = load_config(root / "configs" / "mbpp_e1_modal_v6.yaml")
        legacy = load_config(root / "configs" / "mbpp_e1.yaml")
        self.assertEqual(loaded.protocol.version, "v6")
        self.assertEqual(legacy.protocol.version, "v5")
        self.assertIsNone(loaded.protocol.finding_schema)

    def test_extended_finding_config_selects_matching_prompt_schema(self):
        root = Path(__file__).parents[1]
        loaded = load_config(
            root
            / "configs"
            / "mbpp_e2_hf_qwen25_coder_7b_v6_extended.yaml"
        )
        self.assertEqual(loaded.protocol.finding_schema, "extended_v2")
        captured = []

        def respond(messages):
            captured.extend(messages)
            return json.dumps(
                {
                    "findings": [
                        {
                            "finding_id": "logic-1",
                            "category": "logic",
                            "claim": "wrong branch",
                            "severity": "blocking",
                            "observation": "returns zero",
                            "expected_behavior": "return one",
                            "actual_behavior": "returns zero",
                            "trigger_condition": "positive input",
                            "repair_constraint": "preserve zero handling",
                            "input_class": "positive integer",
                            "code_span": {"start_line": 1, "end_line": 1},
                            "confidence": "high",
                        }
                    ]
                }
            )

        result = ExecutorPool(ReplayModelClient(respond)).run(
            "logic_reviewer",
            self.task,
            CodeArtifact("def f():\n    return 0", 1),
            protocol_context={"protocol_version": "v6", "task": {}},
            protocol_config=loaded.protocol,
        )
        system_prompt = captured[0]["content"]
        for field_name in (
            "severity",
            "observation",
            "expected_behavior",
            "actual_behavior",
            "trigger_condition",
            "repair_constraint",
            "input_class",
        ):
            self.assertIn(field_name, system_prompt)
            self.assertIn(field_name, result.finding_records[0])
        self.assertIn("at most 6", system_prompt)

    def test_gpt6_sol_router_config_uses_openrouter_json_mode(self):
        root = Path(__file__).parents[1]
        loaded = load_config(
            root / "configs" / "mbpp_e3_gpt6_sol_openrouter_modal_v6.yaml"
        )
        self.assertEqual(loaded.workflow.router, "model")
        self.assertEqual(loaded.router_model.checkpoint, "openai/gpt-6-sol")
        self.assertIsNone(loaded.router_model.temperature)
        self.assertIsNone(loaded.router_model.top_p)
        self.assertEqual(loaded.router_model.response_format, "json_object")

    def test_presentation_fingerprint_ignores_formatting_and_comments(self):
        left = "def f():\n    # note\n    return 1\n"
        right = "def f( ):\n\n  return 1\n"
        self.assertEqual(
            python_presentation_fingerprint(left)[0],
            python_presentation_fingerprint(right)[0],
        )

    def test_extended_findings_remain_optional_and_backward_compatible(self):
        claims, records = parse_structured_findings(
            json.dumps(
                {
                    "findings": [
                        {
                            "claim": "wrong result",
                            "category": "logic",
                            "confidence": "high",
                            "expected_behavior": "return the count",
                            "actual_behavior": "always returns zero",
                            "severity": "blocking",
                        },
                        {"claim": "legacy finding"},
                    ]
                }
            )
        )
        self.assertEqual(claims, ("wrong result", "legacy finding"))
        self.assertEqual(records[0]["expected_behavior"], "return the count")
        self.assertEqual(records[0]["severity"], "blocking")
        self.assertEqual(records[1]["confidence"], "unknown")

    def test_truncated_structured_findings_fail_closed(self):
        claims, records = parse_structured_findings(
            '{"findings":[{"finding_id":"edge-1","claim":"truncated'
        )
        self.assertEqual(claims, ())
        self.assertEqual(records, ())

    def test_structured_findings_are_capped_before_artifact_creation(self):
        payload = {
            "findings": [
                {"finding_id": f"logic-{index}", "claim": f"finding {index}"}
                for index in range(1, 6)
            ]
        }
        claims, records = parse_structured_findings(
            json.dumps(payload), max_findings=3
        )
        self.assertEqual(claims, ("finding 1", "finding 2", "finding 3"))
        self.assertEqual(len(records), 3)

    def test_capped_extended_sol_config_uses_three_findings_and_2048_tokens(self):
        root = Path(__file__).parents[1]
        loaded = load_config(
            root
            / "configs"
            / "mbpp_e3_gpt6_sol_hf_qwen25_coder_7b_v6_extended_cap3_2048.yaml"
        )
        self.assertEqual(loaded.expert_model.max_output_tokens, 2048)
        self.assertEqual(loaded.protocol.max_delivered_findings, 3)
        captured = []

        def respond(messages):
            captured.extend(messages)
            return json.dumps({"findings": [{"claim": "highest priority issue"}]})

        ExecutorPool(ReplayModelClient(respond)).run(
            "logic_reviewer",
            self.task,
            CodeArtifact("def f():\n    return 0", 1),
            protocol_context={"protocol_version": "v6", "task": {}},
            protocol_config=loaded.protocol,
        )
        self.assertIn("at most 3", captured[0]["content"])

    def test_executor_delivery_bounds_findings_but_keeps_full_artifact(self):
        ledger = ArtifactLedger()
        code = CodeArtifact("def f(): return 0", 1)
        findings = [
            {
                "finding_id": f"f-{index}",
                "category": "edge_case",
                "claim": ("boundary behavior " + str(index) + " ") * 40,
                "confidence": "medium",
            }
            for index in range(8)
        ]
        ledger.add(
            "edge_case_analysis",
            findings,
            producer_action="edge_case_analyst",
            producer_step=1,
            code=code,
            event_index=0,
        )
        config = ProtocolConfig(
            version="v6",
            max_delivered_findings=3,
            max_finding_chars=80,
        )
        payload = build_executor_payload(
            task=self.task,
            code=code,
            ledger=ledger,
            role_progress={},
            recent_events=[],
            config=config,
        )
        evidence = payload["current_state"]["evidence"]["edge_case_analysis"]
        self.assertEqual(len(ledger.latest["edge_case_analysis"].content), 8)
        self.assertEqual(len(evidence["content"]), 3)
        self.assertLessEqual(len(evidence["content"][0]["claim"]), 80)
        self.assertEqual(evidence["delivery_summary"]["total_findings"], 8)
        self.assertTrue(evidence["delivery_summary"]["truncated"])

    def test_optional_code_acknowledgment_falls_back_to_plain_code(self):
        code, addressed = parse_code_response(
            json.dumps(
                {
                    "code": "def f():\n    return 1",
                    "addressed_findings": ["logic-1", {"finding_id": "edge-2"}],
                }
            )
        )
        self.assertIn("return 1", code)
        self.assertEqual(addressed, ("logic-1", "edge-2"))
        plain_code, plain_addressed = parse_code_response("def f():\n    return 1")
        self.assertEqual(plain_code, "def f():\n    return 1")
        self.assertEqual(plain_addressed, ())

    def test_optional_acknowledgment_is_recorded_without_being_required(self):
        client = ReplayModelClient(
            [
                json.dumps(
                    {
                        "code": "def f():\n    return 1",
                        "addressed_findings": ["logic-1"],
                    }
                )
            ]
        )
        evaluator = FakeEvaluator()
        router = QueueRouter(["coder", "STOP"])
        result = WorkflowRunner(
            v6_config(max_steps=1),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
            router,
        ).run(self.task)
        executor_step = next(step for step in result.steps if not step.router_decision)
        self.assertEqual(executor_step.metadata["addressed_findings"], ["logic-1"])
        self.assertTrue(result.final_success)

    def test_candidate_scoped_artifacts_become_stale(self):
        ledger = ArtifactLedger()
        first = CodeArtifact("def f(): return 0", 1)
        second = CodeArtifact("def f(): return 1", 2)
        record = ledger.add(
            "logic_review",
            [{"claim": "wrong result"}],
            producer_action="logic_reviewer",
            producer_step=1,
            code=first,
            event_index=0,
        )
        task_record = ledger.add(
            "edge_case_analysis",
            [{"claim": "empty input"}],
            producer_action="edge_case_analyst",
            producer_step=2,
            code=None,
            event_index=1,
            scope="task_specification",
        )
        self.assertTrue(record.is_fresh(first))
        self.assertFalse(record.is_fresh(second))
        self.assertTrue(task_record.is_fresh(second))

    def test_repair_before_candidate_is_rejected_without_model_call(self):
        client = ReplayModelClient(["def f():\n    return 1"])
        evaluator = FakeEvaluator()
        router = QueueRouter(["repair_agent", "coder", "STOP"])
        result = WorkflowRunner(
            v6_config(),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
            router,
        ).run(self.task)

        executor_steps = [step for step in result.steps if not step.router_decision]
        self.assertTrue(executor_steps[0].metadata["action_rejected"])
        self.assertEqual(result.total_steps, 2)
        self.assertEqual(result.total_model_calls, 1)
        self.assertTrue(result.final_success)

    def test_duplicate_candidate_does_not_rerun_base(self):
        client = ReplayModelClient(
            [
                "def f():\n    return 0",
                "def f():\n    return 0",
                "def f():\n    return 1",
            ]
        )
        evaluator = FakeEvaluator()
        router = QueueRouter(["coder", "coder", "coder", "STOP"])
        result = WorkflowRunner(
            v6_config(max_steps=3),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
            router,
        ).run(self.task)

        executor_steps = [step for step in result.steps if not step.router_decision]
        self.assertTrue(executor_steps[1].metadata["duplicate_candidate"])
        self.assertFalse(executor_steps[1].base_test_ran)
        self.assertEqual(evaluator.calls, [(1, False), (2, False), (2, True)])
        self.assertTrue(result.final_success)

    def test_single_agent_retries_after_invalid_initial_candidate(self):
        client = ReplayModelClient(
            ["def wrong():\n    return 0", "def f():\n    return 1"]
        )
        evaluator = FakeEvaluator()
        result = WorkflowRunner(
            v6_config(method="e1", max_steps=2),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
        ).run(self.task)

        self.assertTrue(result.final_success)
        self.assertEqual(result.total_steps, 2)
        self.assertEqual(evaluator.calls, [(1, False), (1, True)])
        self.assertEqual(
            result.steps[0].metadata["status"], "contract_failure"
        )

    def test_nested_state_and_request_audit_are_recorded(self):
        client = ReplayModelClient(["def f():\n    return 1"])
        evaluator = FakeEvaluator()
        router = QueueRouter(["coder", "STOP"])
        result = WorkflowRunner(
            v6_config(max_steps=1),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
            router,
        ).run(self.task)

        state = router.states[0].to_router_payload()
        self.assertIn("current_state", state)
        self.assertIn("agent_profiles", state)
        self.assertNotIn("plus_passed", json.dumps(state).lower())
        requests = result.protocol_data["requests"]
        self.assertEqual(len(requests), 1)
        self.assertIn("messages", requests[0])
        self.assertIn("token_count_method", requests[0])

    def test_router_raw_output_is_recorded_for_audit(self):
        client = ReplayModelClient(["def f():\n    return 1"])
        evaluator = FakeEvaluator()
        router = RawQueueRouter(["coder", "STOP"])
        result = WorkflowRunner(
            v6_config(max_steps=1),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
            router,
        ).run(self.task)

        decisions = [step for step in result.steps if step.router_decision]
        self.assertEqual(
            json.loads(decisions[0].metadata["router_raw_output"])["action"],
            "coder",
        )

    def test_v6_logging_is_auditable_and_keeps_plus_private(self):
        client = ReplayModelClient(["def f():\n    return 1"])
        evaluator = FakeEvaluator()
        router = QueueRouter(["coder", "STOP"])
        result = WorkflowRunner(
            v6_config(max_steps=1),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
            router,
        ).run(self.task)

        with tempfile.TemporaryDirectory() as directory:
            RunLogger(directory).log_episode(result)
            episode_dir = Path(directory, "episodes", "Mbpp_1")
            self.assertTrue((episode_dir / "state_snapshots.jsonl").exists())
            self.assertTrue((episode_dir / "trajectory.jsonl").exists())
            self.assertTrue((episode_dir / "requests.jsonl").exists())
            self.assertTrue((episode_dir / "artifacts").is_dir())
            public = (episode_dir / "result.json").read_text(encoding="utf-8")
            private = (episode_dir / "private_final_eval.json").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("plus_passed", public)
            self.assertIn("plus_passed", private)

    def test_end_to_end_metrics_include_base_recovery_and_progress(self):
        client = ReplayModelClient(
            ["def f():\n    return 0", "def f():\n    return 1"]
        )
        evaluator = FakeEvaluator()
        router = QueueRouter(["coder", "repair_agent", "STOP"])
        result = WorkflowRunner(
            v6_config(max_steps=2),
            evaluator,
            ExecutorPool(client),
            SingleAgent(client),
            router,
        ).run(self.task)
        metrics = aggregate_metrics([result])
        self.assertEqual(metrics["quality"]["base_recovery_opportunities"], 1)
        self.assertEqual(metrics["quality"]["base_recovery_rate"], 1.0)
        self.assertGreater(metrics["routing"]["semantic_progress_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()

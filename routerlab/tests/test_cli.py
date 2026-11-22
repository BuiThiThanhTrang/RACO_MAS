from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from routerlab.cli import base_failure_manifest_command


class BaseFailureManifestTests(unittest.TestCase):
    def test_selects_initial_base_failures_in_run_order(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "dataset": "mbpp+",
                        "dataset_hash": "hash",
                        "task_ids": ["Mbpp/1", "Mbpp/2", "Mbpp/3"],
                    }
                ),
                encoding="utf-8",
            )
            rows = [
                {"task_id": "Mbpp/1", "initial_evaluation": {"base_passed": False}},
                {"task_id": "Mbpp/2", "initial_evaluation": {"base_passed": True}},
                {"task_id": "Mbpp/3", "initial_evaluation": {"base_passed": False}},
            ]
            (run_dir / "private_eval.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            output = run_dir / "failures.json"

            result = base_failure_manifest_command(
                SimpleNamespace(run_dir=str(run_dir), output=str(output), limit=2)
            )

            self.assertEqual(result, 0)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8"))["task_ids"],
                ["Mbpp/1", "Mbpp/3"],
            )

    def test_rejects_limit_larger_than_failure_count(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / "manifest.json").write_text(
                json.dumps({"dataset_hash": "hash", "task_ids": ["Mbpp/1"]}),
                encoding="utf-8",
            )
            (run_dir / "private_eval.jsonl").write_text(
                json.dumps(
                    {
                        "task_id": "Mbpp/1",
                        "initial_evaluation": {"base_passed": False},
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "only 1 initial Base failures"):
                base_failure_manifest_command(
                    SimpleNamespace(
                        run_dir=str(run_dir),
                        output=str(run_dir / "failures.json"),
                        limit=2,
                    )
                )


if __name__ == "__main__":
    unittest.main()

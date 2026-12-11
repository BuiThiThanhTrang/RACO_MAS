from __future__ import annotations

import json
from pathlib import Path

from .evaluator import aggregate


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


class RunStore:
    def __init__(self, path: Path, *, resume: bool = False):
        self.path = path
        if path.exists() and not resume:
            raise FileExistsError(f"Run already exists: {path}")
        path.mkdir(parents=True, exist_ok=True)
        self.public = path / "public_trace.jsonl"
        self.private = path / "private_eval.jsonl"
        self.completed: set[str] = set()
        if resume and self.private.exists():
            for line in self.private.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.completed.add(str(json.loads(line)["task_id"]))

    def write(self, public: dict, private: dict) -> None:
        append_jsonl(self.public, public)
        append_jsonl(self.private, private)
        self.completed.add(str(public["task_id"]))

    def summarize(self) -> dict:
        rows = [
            json.loads(line)["metrics"]
            for line in self.private.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] if self.private.exists() else []
        summary = aggregate(rows)
        (self.path / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary

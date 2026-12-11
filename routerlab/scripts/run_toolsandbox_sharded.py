"""Run an inventory in independent ToolSandbox processes and merge its checkpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

from routerlab.toolsandbox.config import load_config
from run_toolsandbox_remaining105 import (
    EVAL, ROOT, TRACE, encode, execute, progress, read_json, read_rows,
    source_digest, write_once,
)


def prepare(config_path: Path, run_id: str, workers: int):
    config = load_config(config_path)
    original = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = read_json(Path(config["dataset"]["manifest"]))
    episodes = manifest["episodes"]
    ids = [episode["task_id"] for episode in episodes]
    if len(ids) != len(set(ids)) or not 1 <= workers <= len(ids):
        raise ValueError("Expected unique task IDs and at least one task per worker")

    target = Path(config["output_dir"]).resolve() / config["run_name"] / run_id
    batch = target / "shards"
    digest = source_digest()
    write_once(batch / "batch.json", encode({
        "harness_digest": digest, "original_config": original,
        "dataset": config["dataset"], "task_ids": ids, "workers": workers,
    }))
    jobs = []
    for index in range(workers):
        folder = batch / f"{index + 1:02}"
        shard = episodes[index::workers]
        shard_manifest = folder / "manifest.json"
        shard_config = folder / "config.json"
        shard_output = folder / "output"
        write_once(shard_manifest, encode({**manifest, "episodes": shard}))
        write_once(shard_config, encode({
            **original, "dataset": {**original["dataset"], "manifest": str(shard_manifest)},
            "output_dir": str(shard_output),
        }))
        jobs.append((folder, shard_config, shard_output / config["run_name"] / "shard",
                     {episode["task_id"] for episode in shard}))
    return target, ids, jobs, digest


def execute_staggered(index: int, job: tuple) -> None:
    # Keep the import of the native scenario dependencies from starting in lockstep.
    time.sleep(index * 6)
    execute(job)


def merge(target: Path, ids: list[str], jobs: list[tuple]) -> None:
    for filename in (TRACE, EVAL):
        merged = {}
        for _, _, output, shard_ids in jobs:
            rows = read_rows(output / filename)
            if rows.keys() != shard_ids or merged.keys() & rows.keys():
                raise ValueError(f"Missing or duplicate task results in {output / filename}")
            merged.update(rows)
        if merged.keys() != set(ids):
            raise ValueError(f"Merged {filename} does not match the inventory")
        write_once(target / filename, "".join(json.dumps(merged[key], ensure_ascii=False) + "\n" for key in ids))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    target, ids, jobs, digest = prepare(args.config.resolve(), args.run_id, args.workers)

    def show_progress() -> None:
        completed = progress({"completed": jobs})["completed"]
        print(f"Completed {completed}/{len(ids)} tasks", flush=True)

    show_progress()
    if args.prepare_only:
        return 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(execute_staggered, index, job) for index, job in enumerate(jobs)}
        errors = []
        while pending:
            done, pending = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            for task in done:
                if error := task.exception():
                    errors.append(error)
                    print(error, flush=True)
            show_progress()
    if errors:
        return 1
    if source_digest() != digest:
        raise RuntimeError("Harness source changed during this run")
    merge(target, ids, jobs)
    subprocess.run([sys.executable, "-m", "routerlab.cli", "toolsandbox", "summarize",
                    "--run-dir", str(target)], cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

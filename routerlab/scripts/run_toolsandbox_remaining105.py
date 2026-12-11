"""Run disjoint pieces of the 105-task complement through the frozen ToolSandbox CLI."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

from routerlab.toolsandbox.config import load_config
from routerlab.toolsandbox.evaluator import aggregate


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "toolsandbox"
BATCH = RUNS / "_remaining105-v5-step12-tool16-s42"
MANIFESTS = ROOT / "manifests"
CONFIGS = ROOT / "configs" / "toolsandbox"
SPLITS = 4
METHODS = {
    "jev": (
        "remaining105_jev_cap7_evidence_only_step12_tool16_streaks.yaml",
        "state24-jev-v5-cap7-evidence-only-step12-tool16-streaks-s42",
    ),
    "deepseek": (
        "remaining105_deepseek_cap7_evidence_only_step12_tool16_streaks.yaml",
        "state24-deepseek-v5-cap7-evidence-only-step12-tool16-streaks-s42",
    ),
    "single": (
        "remaining105_single_step12_tool16.yaml",
        "state24-single-v5-step12-tool16-s42",
    ),
}
TRACE = "public_trace.jsonl"
EVAL = "private_eval.jsonl"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> dict:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {row["task_id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate task IDs in {path}")
    return by_id


def write_once(path: Path, value: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != value:
            raise ValueError(f"Existing batch artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="utf-8")
    temp.replace(path)


def encode(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def source_digest() -> str:
    h = hashlib.sha256()
    for file in sorted((ROOT / "src" / "routerlab").rglob("*.py")) + [
        MANIFESTS / "toolsandbox_state_dependency24_s42.json"
    ]:
        h.update(file.name.encode())
        h.update(hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def prepare() -> tuple[dict, dict, dict, str]:
    full = read_json(MANIFESTS / "toolsandbox_inventory_s42.json")
    prior = read_json(MANIFESTS / "toolsandbox_state_dependency24_s42.json")
    remaining_path = MANIFESTS / "toolsandbox_remaining105_s42.json"
    remaining = read_json(remaining_path)
    full_ids = [item["task_id"] for item in full["episodes"]]
    prior_ids = {item["task_id"] for item in prior["episodes"]}
    remaining_ids = [item["task_id"] for item in remaining["episodes"]]
    assert len(full_ids) == len(set(full_ids)) == 129 and len(prior_ids) == 24
    assert remaining["episodes"] == [item for item in full["episodes"] if item["task_id"] not in prior_ids]
    assert len(remaining_ids) == len(set(remaining_ids)) == 105
    jobs, previous, targets = {}, {}, {}
    digest = source_digest()
    metadata = {"harness_digest": digest, "task_ids": remaining_ids, "splits_per_method": SPLITS, "methods": {}}
    for method, (name, prior_run) in METHODS.items():
        cfg_file = CONFIGS / name
        cfg = load_config(cfg_file)
        assert Path(cfg["dataset"]["manifest"]) == remaining_path
        run_id = f"remaining105-{method}-v5-step12-tool16-s42"
        targets[method] = RUNS / cfg["run_name"] / run_id
        previous[method] = RUNS / cfg["run_name"] / prior_run
        for filename in (TRACE, EVAL):
            assert set(read_rows(previous[method] / filename)) == prior_ids
        metadata["methods"][method] = {
            "config_digest": hashlib.sha256(cfg_file.read_bytes()).hexdigest(),
            "previous_24": str(previous[method].relative_to(ROOT)),
            "remaining_105": str(targets[method].relative_to(ROOT)),
        }
        jobs[method] = []
        for index in range(SPLITS):
            folder = BATCH / f"{method}-{index + 1:02}"
            shard = remaining["episodes"][index::SPLITS]
            manifest = folder / "manifest.json"
            config = folder / "config.json"
            output_dir = folder / "output"
            output = output_dir / cfg["run_name"] / "shard"
            write_once(manifest, encode({**remaining, "episodes": shard}))
            child = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            child["dataset"]["manifest"] = str(manifest)
            child["output_dir"] = str(output_dir)
            write_once(config, encode(child))
            jobs[method].append((folder, config, output, {e["task_id"] for e in shard}))
    write_once(BATCH / "batch.json", encode(metadata))
    return jobs, previous, targets, digest


def execute(job: tuple) -> None:
    folder, config, output, ids = job
    log = folder / "worker.log"
    cmd = [sys.executable, "-m", "routerlab.cli", "toolsandbox", "run",
           "--config", str(config), "--run-id", "shard"]
    transient = ("getaddrinfo", "timed out", "HTTP Error 429", "HTTP Error 502",
                 "HTTP Error 503", "HTTP Error 504", "Connection reset")
    for attempt in range(3):
        pub, prv = (read_rows(output / f) for f in (TRACE, EVAL))
        if set(pub) != set(prv) or not set(prv) <= ids:
            raise ValueError(f"Inconsistent checkpoint in {output}; retained for inspection")
        if set(prv) == ids and (output / "summary.json").exists():
            return
        with log.open("ab") as handle:
            offset = handle.tell()
            result = subprocess.run(
                cmd + (["--resume"] if output.exists() else []),
                cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                env={
                    **os.environ, "PYTHONUTF8": "1", "POLARS_MAX_THREADS": "2",
                    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                },
                check=False,
            )
        if result.returncode == 0:
            assert set(read_rows(output / TRACE)) == set(read_rows(output / EVAL)) == ids
            return
        with log.open("rb") as handle:
            handle.seek(offset)
            tail = handle.read().decode("utf-8", errors="replace")[-4000:]
        if attempt == 2 or not any(text in tail for text in transient):
            raise RuntimeError(f"{folder.name} exited with code {result.returncode}; see {log}")
        time.sleep(30 * (attempt + 1))


def progress(jobs: dict) -> dict[str, int]:
    def count(path: Path) -> int:
        if not path.exists():
            return 0
        with path.open("rb") as handle:
            return sum(line.endswith(b"\n") for line in handle)

    return {method: sum(count(job[2] / EVAL) for job in shards) for method, shards in jobs.items()}


def merge(method: str, jobs: list[tuple], previous: Path, target: Path) -> dict:
    full = read_json(MANIFESTS / "toolsandbox_inventory_s42.json")
    full_ids = [item["task_id"] for item in full["episodes"]]
    remaining = read_json(MANIFESTS / "toolsandbox_remaining105_s42.json")
    ids = [item["task_id"] for item in remaining["episodes"]]
    for filename in (TRACE, EVAL):
        rows = {}
        for _, _, shard_output, shard_ids in jobs:
            data = read_rows(shard_output / filename)
            assert set(data) == shard_ids and not set(data).intersection(rows)
            rows.update(data)
        assert set(rows) == set(ids)
        text = "".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in ids)
        write_once(target / filename, text)
    new = read_rows(target / EVAL)
    old = read_rows(previous / EVAL)
    assert not new.keys() & old.keys()
    all_rows = {**old, **new}
    assert set(all_rows) == set(full_ids)
    summary = aggregate([new[i]["metrics"] for i in ids])
    combined = aggregate([all_rows[i]["metrics"] for i in full_ids])
    write_once(target / "summary.json", encode(summary))
    write_once(target / "summary_129.json", encode({
        **combined, "method": method, "prior_24": str(previous.relative_to(ROOT)),
        "remaining_105": str(target.relative_to(ROOT)),
    }))
    return {"remaining_105": summary, "combined_129": combined}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    jobs, previous, targets, digest = prepare()
    print(f"Harness {digest}, checkpoints {progress(jobs)}, {SPLITS} shards per method", flush=True)
    if args.prepare_only:
        return 0
    errors = []
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Interleave methods so a partial worker pool advances all three.
        futures = {
            pool.submit(execute, shards[i]): method
            for i in range(SPLITS) for method, shards in jobs.items()
        }
        pending = set(futures)
        successful = {m: 0 for m in jobs}
        while pending:
            done, pending = concurrent.futures.wait(pending, timeout=60, return_when="FIRST_COMPLETED")
            for future in done:
                method = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    errors.append(str(exc))
                    print(str(exc), flush=True)
                    continue
                successful[method] += 1
                if successful[method] == SPLITS:
                    if source_digest() != digest:
                        raise RuntimeError("Harness source/manifest changed during the batch")
                    results[method] = merge(method, jobs[method], previous[method], targets[method])
                    print(method, json.dumps(results[method]), flush=True)
            print("Completed new episodes:", progress(jobs), flush=True)
    if errors:
        return 1
    write_once(BATCH / "comparison.json", encode(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Explicit batch scheduling: one fresh process and one attempt per sample."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def make_plan(root, output, *, mode, sample_ids=(), split=None, limit=None,
              concurrency=1, config=None, system=None, score=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if mode not in {"end_to_end", "single_turn"}:
        raise ValueError("Unknown batch mode")
    if concurrency < 1 or (limit is not None and limit < 1):
        raise ValueError("Concurrency and limit must be positive")
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing attempts are never replayed")
    if mode == "end_to_end" and not output.is_relative_to(root):
        raise ValueError("E2E output must be inside the benchmark root")
    manifest = root / "manifest.json"
    rows = read(manifest)["samples"]
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate sample IDs")
    requested = set(sample_ids)
    if len(requested) != len(sample_ids):
        raise ValueError("Repeated --sample-id would replay a sample")
    if requested - set(ids):
        raise ValueError("Unknown sample IDs: " + ", ".join(sorted(requested - set(ids))))
    eligible = [row for row in rows if (
        row["split"] == "end_to_end" if mode == "end_to_end"
        else row["split"].startswith("single_turn/"))]
    if split:
        eligible = [row for row in eligible if row["split"] == split]
    if requested:
        selected_ids = {row["sample_id"] for row in eligible}
        if requested - selected_ids:
            raise ValueError("Requested sample does not belong to the selected mode/split")
        eligible = [row for row in eligible if row["sample_id"] in requested]
    if limit is not None:
        eligible = eligible[:limit]
    if not eligible:
        raise ValueError("No samples selected")
    config_path = Path(config).resolve() if config else root / "configs/runtime.example.json"
    if mode == "end_to_end":
        if not isinstance(read(config_path), dict):
            raise ValueError("Runtime configuration must be an object")
    jobs = []
    for row in eligible:
        ident = row["sample_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", ident):
            raise ValueError("Unsafe sample ID in manifest")
        sample = (root / row["path"]).resolve()
        if not sample.is_relative_to(root) or not (sample / "sample.json").is_file():
            raise ValueError("Missing or external sample directory: " + ident)
        destination = output / "samples" / ident
        command = [sys.executable, "-B", "-m", "gander_benchmark.cli", "--root", str(root)]
        if mode == "end_to_end":
            command += ["run-e2e", ident, "--output", str(destination), "--config", str(config_path)]
        else:
            command += ["run-snapshot", ident, "--output", str(destination / "prediction.json"),
                        "--system", system or "gander_benchmark.snapshots:qwen_gander"]
            if score:
                command.append("--score")
        jobs.append({"sample_id": ident, "split": row["split"], "sample_path": row["path"],
                     "output": str(destination), "command": command})
    return {"schema": "gander-explicit-batch-v1", "root": str(root), "output": str(output),
            "mode": mode, "concurrency": concurrency, "whole_episode_retries": False,
            "manifest_sha256": digest(manifest), "sample_count": len(jobs), "jobs": jobs,
            "runtime_config": ({"path": str(config_path), "sha256": digest(config_path)}
                               if mode == "end_to_end" else None)}


def sample_result(job, mode):
    path = Path(job["output"]) / ("attempt/summary.json" if mode == "end_to_end" else "prediction.json")
    if not path.is_file():
        return {"result_path": str(path), "result_present": False}
    try:
        result = read(path)
        return {"result_path": str(path), "result_present": True,
                "result_status": result.get("status") if mode == "end_to_end" else "prediction_written"}
    except (OSError, ValueError, AttributeError) as error:
        return {"result_path": str(path), "result_present": True,
                "result_status": "unreadable", "error_type": type(error).__name__}


def execute_plan(plan):
    """No retries, no source edits, and no interpretation of exit code as a score."""
    root, output = Path(plan["root"]), Path(plan["output"])
    if digest(root / "manifest.json") != plan["manifest_sha256"]:
        raise ValueError("Manifest changed after planning")
    config = plan.get("runtime_config")
    if config and digest(config["path"]) != config["sha256"]:
        raise ValueError("Configuration changed after planning")
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    write(output / "plan.json", {**plan, "created_at": now()})
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), str(root), environment.get("PYTHONPATH", "")])
    pending, active, records = deque(plan["jobs"]), {}, []

    def finish(process, item, *, interrupted=False):
        job, stdout, stderr, started = item
        stdout.close()
        stderr.close()
        record = {"sample_id": job["sample_id"], "pid": process.pid,
                  "process_status": "interrupted" if interrupted else (
                      "exited_zero" if process.returncode == 0 else "exited_nonzero"),
                  "returncode": process.returncode, "started_at": started, "finished_at": now(),
                  "attempts": 1, **sample_result(job, plan["mode"])}
        write(output / "results" / (job["sample_id"] + ".json"), record)
        records.append(record)

    interrupted = False
    try:
        while pending or active:
            while pending and len(active) < plan["concurrency"]:
                job = pending.popleft()
                stdout = (output / "logs" / (job["sample_id"] + ".stdout.log")).open("x")
                stderr = (output / "logs" / (job["sample_id"] + ".stderr.log")).open("x")
                try:
                    process = subprocess.Popen(job["command"], cwd=root, env=environment,
                        stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True)
                except Exception as error:
                    stdout.close()
                    stderr.close()
                    record = {"sample_id": job["sample_id"], "process_status": "launch_failed",
                              "error_type": type(error).__name__, "attempts": 1, "finished_at": now()}
                    write(output / "results" / (job["sample_id"] + ".json"), record)
                    records.append(record)
                    continue
                active[process] = (job, stdout, stderr, now())
            for process, item in list(active.items()):
                if process.poll() is not None:
                    finish(process, item)
                    del active[process]
            if active:
                time.sleep(.1)
    except BaseException:
        interrupted = True
        # Signal only child processes created by this scheduler. SIGINT gives
        # their asyncio/finally shutdown path an opportunity to preserve evidence.
        for process in active:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        for process, item in list(active.items()):
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            finish(process, item, interrupted=True)
        raise
    finally:
        summary = {"schema": "gander-explicit-batch-result-v1", "finished_at": now(),
                   "mode": plan["mode"], "selected": len(plan["jobs"]), "recorded": len(records),
                   "not_started": len(pending), "interrupted": interrupted,
                   "process_status_counts": dict(Counter(r["process_status"] for r in records)),
                   "result_status_counts": dict(Counter(
                       r.get("result_status", "missing") for r in records)),
                   "whole_episode_retries": False,
                   "note": "Process exit status is not task success or interaction accuracy."}
        write(output / "summary.json", summary)
    return summary


def main(mode, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan; do not create outputs or launch children")
    if mode == "end_to_end":
        parser.add_argument("--config", type=Path)
    else:
        parser.add_argument("--split", help="Exact manifest split: single_turn/interactions or single_turn/requests")
        parser.add_argument("--system", default="gander_benchmark.snapshots:qwen_gander")
        parser.add_argument("--score", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = make_plan(args.root, args.output, mode=mode, sample_ids=args.sample_id,
            limit=args.limit, concurrency=args.concurrency, config=getattr(args, "config", None),
            split=getattr(args, "split", None), system=getattr(args, "system", None),
            score=getattr(args, "score", False))
        value = {**plan, "dry_run": True, "children_started": 0} if args.dry_run else execute_plan(plan)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(value, ensure_ascii=False, indent=2))
    if not args.dry_run and any(key != "exited_zero" for key in value["process_status_counts"]):
        return 1
    return 0

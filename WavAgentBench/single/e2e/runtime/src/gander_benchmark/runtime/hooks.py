"""Evaluate native task acceptance while the original environment is alive."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Callable


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


class BeforeCleanupEvaluation:
    """Exactly once per live attempt, and before bundle.close() removes Docker.

    The snapshot is captured before tests can modify files. Evaluator failures
    remain null scores, not task failures; cleanup still proceeds. This wrapper
    runs in the original runtime's ``asyncio.to_thread(snapshot_environment)``.
    """
    def __init__(self, sample_dir: Path, evaluate: Callable, *, extra_context=None):
        self.sample_dir = Path(sample_dir)
        self.evaluate = evaluate
        self.extra_context = dict(extra_context or {})
        self.called = False
        self.result = None

    def wrap(self, snapshot_environment):
        def snapshot_and_evaluate(bundle, destination):
            snapshot_error = None
            try:
                snapshot = snapshot_environment(bundle, destination)
            except Exception as error:
                snapshot_error = error
                snapshot = {"status": "incomplete", "error_type": type(error).__name__}
            if not self.called:
                self.called = True
                run_dir = Path(bundle.config["run_dir"])
                state_path = run_dir / "state.json"
                state = json.loads(state_path.read_text()) if state_path.exists() else {}
                termination = state.get("ended")
                normal_reasons = {"gander_tasks_terminal", "no_task_created", "user_reported_complete",
                                  "source_user_ended", "source_conversation_ended"}
                if (state.get("source_user_ended") and isinstance(termination, dict)
                        and termination.get("reason") in normal_reasons):
                    termination = {"reason": "source_user_ended", "collection_termination": termination}
                def command_runner(argv, *, timeout=1200, env=None):
                    argv = list(argv)
                    if argv[0] == "docker":
                        argv[0] = bundle.config["docker_bin"]
                    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                                          env={**os.environ, **env} if env else None)
                def business_rpc(packet):
                    if packet.get("op") != "native_evaluate":
                        raise ValueError("Evaluation hook only permits the trusted native_evaluate operation")
                    # Original tools keep their original 120 second timeout.
                    # The final verifier may additionally call its native judge.
                    # Never serialize this packet: judge_config can carry a key.
                    business = bundle.business
                    with business.lock:
                        business.process.stdin.write((json.dumps(packet) + "\n").encode())
                        business.process.stdin.flush()
                        return business.receive(timeout=900).get("result")
                context = {
                    **self.extra_context,
                    "package_dir": str(self.sample_dir / "evaluation"),
                    "sample_dir": str(self.sample_dir),
                    "run_dir": str(run_dir),
                    "container_id": bundle.config["backend_container"],
                    "workspace": bundle.config["workspace"],
                    "docker_bin": bundle.config["docker_bin"],
                    "command_runner": command_runner,
                    "business_rpc": business_rpc if bundle.business else None,
                    "engine": bundle.business,
                    "termination": termination,
                    "source": json.loads((run_dir / "frozen/original_source.json").read_text()),
                }
                invoked = False
                try:
                    if snapshot_error is not None and getattr(snapshot_error, "unsafe_to_evaluate", False):
                        raise RuntimeError("Cannot evaluate while agent writers may still be active")
                    invoked = True
                    result = self.evaluate(context)
                    if not isinstance(result, dict):
                        raise TypeError("Native evaluator must return a JSON object")
                    if result.get("task_success") not in (None, 0, 1):
                        raise ValueError("Native task success must be 0, 1 or null")
                    self.result = result
                except Exception as error:
                    self.result = {"status": "evaluator_error", "task_success": None,
                                   "error_type": type(error).__name__, "error": str(error)}
                atomic_json(run_dir / "evaluation/task_result.json", self.result)
                atomic_json(run_dir / "evaluation/lifecycle.json", {
                    "phase": "after_snapshot_before_container_cleanup",
                    "backend_container": bundle.config["backend_container"],
                    "native_evaluator_called": invoked,
                    "snapshot_error": type(snapshot_error).__name__ if snapshot_error else None,
                    "evaluator_status": self.result.get("status"),
                })
            return snapshot
        return snapshot_and_evaluate


def simulator_failure_reason(state: dict) -> str | None:
    """A broken simulator cannot answer a backend waiting for user input.

    End this attempt as a technical failure rather than waiting indefinitely for
    that answer. This does not change any successful simulator decision/prompt.
    """
    failure = state.get("simulator_failure")
    if failure:
        return "simulator_unavailable_no_future_user_input"
    return None

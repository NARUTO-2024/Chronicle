"""Load explicitly frozen acceptance amendments; never infer them from a score."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def load_revision(package: Path, config: dict) -> dict | None:
    declaration = config.get("acceptance_revision")
    if not declaration:
        return None
    relative = Path(declaration["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Acceptance revision must be inside its evaluation package")
    path = package / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != declaration["sha256"]:
        raise ValueError("Acceptance revision digest mismatch")
    revision = json.loads(path.read_text())
    if revision["sample_id"] != package.parent.name:
        raise ValueError("Acceptance revision belongs to a different sample")
    script = package.parent / "script.json"
    if hashlib.sha256(script.read_bytes()).hexdigest() != revision["script_sha256"]:
        raise ValueError("Script changed after acceptance revision was frozen")
    return revision


def validate_task_result(result: dict) -> None:
    """Continuous ToolSandbox reward is not a binary completion declaration."""
    if result.get("status") not in {"ok", "evaluator_error"}:
        raise ValueError("Malformed evaluator response")
    if result["status"] != "ok":
        if result.get("task_success") is not None:
            raise ValueError("Evaluator failure cannot claim task success")
        return
    metric = result.get("score_metric", "binary")
    if metric in {"toolsandbox_native_similarity", "toolsandbox_revised_similarity"}:
        score = result.get("task_score")
        if (type(score) not in (int, float) or not math.isfinite(score)
                or not 0 <= score <= 1 or result.get("task_success") is not None):
            raise ValueError("Invalid ToolSandbox continuous result")
    elif type(result.get("task_success")) is not int or result["task_success"] not in (0, 1):
        raise ValueError("Binary evaluator did not produce 0 or 1")

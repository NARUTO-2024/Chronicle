"""Versioned, harness-independent tool-first single-turn evaluation.

Factories use the same module:callable convention as the E2E components.
The harness owns restoration, native dispatch and receipt serialization. The
controller never manufactures receipts or knows any harness tool names.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
from pathlib import Path
from typing import Protocol

PROTOCOL = "single_tool_first_receipt_v1"


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # New run directories only: never replace old predictions or scores.
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


@dataclass
class Generation:
    outputs: list[dict]
    raw_text: str | None = None
    complete: bool = True
    first_output_kind: str | None = None

    @property
    def tool_first(self):
        if self.first_output_kind is not None:
            if self.first_output_kind not in {"tool", "text", "empty"}:
                raise ValueError("Unknown frontend output kind")
            return self.first_output_kind == "tool"
        # Audio turn models provide exact decoded text (generation prefix is
        # supplied by the frontend). Structured API models preserve item order.
        if self.raw_text is not None:
            return self.raw_text.lstrip().startswith("<tool_call>")
        first = next((x for x in self.outputs if x.get("type") != "reasoning"), {})
        return first.get("type") in {"function_call", "invalid_function_call"}


class SnapshotHarness(Protocol):
    name: str

    def prepare(self) -> dict: ...
    def receipt_input(self, previous_input: dict, generation: Generation) -> tuple[dict, dict]: ...
    def candidate(self, generations: list[Generation], receipt: dict | None) -> dict: ...
    def close(self) -> None: ...


class SnapshotFrontend(Protocol):
    def generate(self, payload: dict, directory: Path) -> Generation: ...


def predict_window(*, harness: SnapshotHarness, frontend: SnapshotFrontend,
                   directory: Path, continuation=True) -> dict:
    """At most two generations; no new user turn or async worker result.

    Infrastructure failures propagate. Callers must not judge a partial window.
    A native rejection receipt is an observed outcome, not an infrastructure
    failure. Backend-return samples explicitly disable continuation.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        payload = harness.prepare()
        write(directory / "input-1.json", payload)
        first = frontend.generate(copy.deepcopy(payload), directory / "generation-1")
        write(directory / "generation-1.json", vars(first))
        if not first.complete:
            raise RuntimeError("First generation incomplete; do not score")
        generations, receipt = [first], None
        if continuation and first.tool_first:
            next_input, receipt = harness.receipt_input(copy.deepcopy(payload), first)
            write(directory / "receipt.json", receipt)
            write(directory / "input-2.json", next_input)
            second = frontend.generate(next_input, directory / "generation-2")
            write(directory / "generation-2.json", vars(second))
            if not second.complete:
                raise RuntimeError("Receipt continuation incomplete; do not score partial first output")
            generations.append(second)
        candidate = harness.candidate(generations, receipt)
        candidate.update(protocol=PROTOCOL, generation_count=len(generations),
                         first_output_tool_first=first.tool_first,
                         receipt_continuation_performed=receipt is not None)
        write(directory / "prediction.json", candidate)
        return candidate
    finally:
        harness.close()


def score_window(sample_dir, candidate, *, judge=None):
    """Select criteria by input type; receipts do not turn a backend input into a user input."""
    from .snapshots import load_snapshot
    from .judging import score_checklist, make_judge
    from .data import public_value
    if candidate.get("protocol") != PROTOCOL:
        raise ValueError("Candidate must use the receipt-window protocol")
    metadata = json.loads((Path(sample_dir) / "sample.json").read_text())
    if metadata["split"] == "single_turn/backend_returns":
        from .backend_snapshots import score_backend_candidate
        # This cut precedes the user's next answer. Only public reply quality
        # and persona fit apply; there is no user decision to forward yet.
        result = score_backend_candidate(sample_dir, candidate, judge=judge)
        result.update(score_dimension_count=2, inference_protocol=PROTOCOL)
        return result
    remote = judge or make_judge()
    policy = (
        "This single-turn protocol scores one causal handling window. If the first "
        "generation began with a tool call, native harness receipts were supplied "
        "and exactly one more frontend generation was collected. Judge both "
        "generations together; a public reply AFTER the synchronous receipt counts. "
        "Do not require public speech before or in the same generation as the call. "
        "If speech came first, only that generation is evaluated. A control receipt "
        "is not an asynchronous worker result or proof of task completion. Use the "
        "actual per-generation tool schemas and receipts below, not an imagined "
        "interface or mandatory call. Stage-2 calls are predictions, not executed. "
        "Use exactly the binary criteria in the supplied checklist."
    )
    def with_protocol(**kwargs):
        messages = copy.deepcopy(kwargs["messages"])
        messages[0]["content"] += "\n\n" + policy
        return remote(**{**kwargs, "messages": messages})
    result = score_checklist({"sample_dir": str(sample_dir), "judge": with_protocol,
                           "interaction": {"status": "ok", "mode": PROTOCOL,
                                           **load_snapshot(sample_dir),
                                           "candidate": public_value(candidate)}})
    result.update(score_dimension_count=len(result["items"]), inference_protocol=PROTOCOL)
    return result

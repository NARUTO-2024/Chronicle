"""Single-turn inputs are data. Historical tools are never replayed."""
from __future__ import annotations

import json
import os
import asyncio
from pathlib import Path

from .data import read, public_value
from .runtime.contracts import load_factory
from .snapshot_view import snapshot_file


def load_snapshot(sample_dir, *, recorded_only=False):
    """Load the frozen event prefix, including any audited speech-text revision.

    Backend evidence and event ordering remain collected facts; revised public
    speech is a derived text view, not evidence of a new execution.
    """
    path = Path(sample_dir)
    metadata = read(path / "sample.json")
    if metadata["split"] == "end_to_end":
        raise ValueError("Expected a single-turn sample")
    if metadata["split"] == "single_turn/backend_returns":
        from .backend_snapshots import load_backend_snapshot
        return load_backend_snapshot(path, recorded_only=recorded_only)
    history = read(snapshot_file(path, "history.json", recorded_only=recorded_only))
    history = history["events"] if isinstance(history, dict) else history
    return {"sample_id": metadata["sample_id"], "history": history,
            "current_user_input": read(path / "current_user_input.json"),
            "source_harness": "gander", "history_is_read_only": True}


def render(sample_dir, adapter="gander", *, recorded_only=False):
    if adapter == "gander":
        # Keep the original boundary structure without private reasoning.
        # Audited public speech revisions are synchronized with history/current
        # input; backend calls and execution evidence remain original.
        payload = read(snapshot_file(sample_dir, "frontend_input.gander.json", recorded_only=recorded_only))
        # Apply the current single-turn generation contract at the public input
        # boundary. Preserve frozen histories, tools and old inference evidence.
        # The live E2E frontend constructs its own instructions and does not use
        # this snapshot renderer.
        prompt = Path(__file__).resolve().parents[2] / "prompts/single_turn_public_reply.txt"
        payload["instructions"] += "\n\n" + prompt.read_text().strip()
        return payload
    # Checklist, persona, private agenda and gold outputs are not passed to adapters.
    payload = load_factory(adapter)(load_snapshot(sample_dir, recorded_only=recorded_only))
    if not isinstance(payload, dict):
        raise TypeError("Snapshot renderer must return a model input object")
    return payload


def qwen_gander(sample_dir, *, model="qwen3.8-max", trace=None, evidence_callback=None):
    """Predict one frontend turn with the reference harness schema, no tool execution.

    Names/arguments below are the model's actual output. The trusted user input
    binding is the documented Gander behavior, not a generated backend summary.
    """
    from .service_config import api_key, responses_url
    key = api_key()
    url = responses_url()
    inputs = render(sample_dir)
    root = next(p for p in Path(sample_dir).resolve().parents if (p / "runtime_resources.json").is_file())
    from .runtime.bootstrap import bind_runtime
    bind_runtime(root)
    from snapshot_runtime.qwen_frontend import NativeQwenResponsesClient
    async def predict():
        client = NativeQwenResponsesClient(api_key=key, upstream_url=url, timeout=240,
                                          trace=trace, max_http_attempts=6)
        try:
            return await client.complete({"model": model, **inputs, "stream": True})
        finally:
            await client.close()
    raw = asyncio.run(predict())
    # The native transport includes both the completed response and its SSE
    # evidence. Keep the evidence available without confusing that envelope
    # with the completed response itself.
    if evidence_callback is not None:
        evidence_callback(public_value(raw))
    raw = raw.get("response", raw)
    if raw.get("error") or raw.get("status") in {"failed", "incomplete", "cancelled"}:
        raise RuntimeError("Snapshot frontend response failed or is incomplete")
    if not isinstance(raw.get("output"), list):
        raise ValueError("Frontend response lacks an actual output list")
    output = public_value(raw["output"])
    if not output and raw.get("status") != "completed":
        raise ValueError("Empty output requires a genuinely completed frontend response")
    # A completed empty response is observed behavior, not a transport failure.
    # Backend deliveries have no current trusted USER text to bind or invent.
    current = load_snapshot(sample_dir).get("current_user_input")
    calls = validate_predicted_calls(output, inputs["tools"], current["text"] if current else None)
    return {"frontend_outputs": output, "backend_calls": calls,
            "harness": "gander", "backend_execution_performed": False,
            "response_status": raw.get("status"),
            "prediction_status": "output_observed" if output else "completed_empty_output"}


def validate_predicted_calls(output, tools, user_text):
    """Validate interface legality without inventing a successful runtime receipt."""
    import jsonschema
    schemas = {t["name"]: t["parameters"] for t in tools if t.get("type") == "function"}
    calls = []
    for item in output:
        if item.get("type") != "function_call":
            continue
        record = {"name": item.get("name"), "arguments": item.get("arguments"),
                  "call_id": item.get("call_id"), "execution_status": "prediction_only_not_executed"}
        try:
            if record["name"] not in schemas:
                raise ValueError("Unknown coordination function")
            arguments = json.loads(record["arguments"])
            jsonschema.validate(arguments, schemas[record["name"]])
            record.update(interface_schema_valid=True,
                          lifecycle_acceptance="not_executed_not_verified")
            if user_text is not None:
                record["binding_expected_if_executed"] = {"current_trusted_user_text": user_text}
        except (ValueError, TypeError, jsonschema.ValidationError) as error:
            record.update(interface_schema_valid=False, error_type=type(error).__name__,
                          lifecycle_acceptance="invalid_schema_cannot_dispatch")
        calls.append(record)
    return calls


def score_candidate(sample_dir, candidate, *, judge=None):
    from .judging import score_checklist
    snapshot = load_snapshot(sample_dir)
    if snapshot.get("trigger_type") == "backend":
        from .backend_snapshots import score_backend_candidate
        return score_backend_candidate(sample_dir, candidate, judge=judge)
    if not isinstance(candidate, dict) or "frontend_outputs" not in candidate:
        raise ValueError("Candidate must contain actual frontend_outputs; include backend_calls and binding evidence when present")
    actual = {key: public_value(candidate[key]) for key in
              ("frontend_outputs", "backend_calls", "harness", "backend_execution_performed", "binding_evidence") if key in candidate}
    context = {"sample_dir": str(sample_dir), "interaction": {"status": "ok", "mode": "single_turn_prediction",
               **snapshot, "candidate": actual}}
    if judge is not None:
        context["judge"] = judge
    return score_checklist(context)

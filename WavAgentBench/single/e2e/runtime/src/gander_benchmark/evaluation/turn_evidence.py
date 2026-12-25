"""Extract delivered user turns and their immediate, causally linked handling.

Only allowlisted frontend events are retained while streaming the private log.
The whole backend trace, private reasoning, future script and existing scores
are never passed to the judge. New backend context closes request selection,
not collection of outputs belonging to a request already selected.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from gander_benchmark.data import public_value

VERSION = "delivered-user-immediate-turn-evidence-v1"
FIELDS = {
    "trusted_turn_bound": ("turn_id", "text", "context_revision", "environment_ref"),
    "frontend_request": ("request_id", "reply_to_turn_id", "messages", "instructions", "tools",
                         "request_sha256", "backend_context_bindings"),
    "public_reply": ("request_id", "generation_request_id", "reply_to_turn_id", "text", "source_event_id",
                     "event_id", "delivery_id", "backend_evidence_ids"),
    "frontend_tool_call": ("request_id", "call_id", "name", "arguments", "raw_arguments", "trusted_turn_id"),
    "frontend_tool_result": ("request_id", "call_id", "trusted_turn_id", "result"),
    "frontend_context_received": ("backend_event_id", "message_index"),
    "frontend_error": ("reason", "error_type"),
}


def _read(path):
    return json.loads(path.read_text())


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _events(path):
    selected = []
    errors = []
    last_sequence = -1
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                errors.append(f"invalid_trace_json_line:{line_number}")
                continue
            kind = event.get("event_type")
            if kind not in FIELDS and kind != "frontend_response":
                continue
            seq = event.get("sequence")
            if type(seq) is not int or seq <= last_sequence:
                errors.append(f"invalid_or_nonmonotonic_trace_sequence:{line_number}")
                continue
            last_sequence = seq
            row = {"event_type": kind, "sequence": seq}
            if kind == "frontend_response":
                # Raw response/events may contain reasoning. Retain structural
                # completion evidence only, never the actual private response.
                response = event.get("response") or {}
                output = response.get("output")
                row.update(request_id=event.get("request_id"),
                           response_status=response.get("status"),
                           response_error=bool(response.get("error")),
                           output_is_list=isinstance(output, list),
                           output_call_ids=[part.get("call_id") for part in output or []
                                            if isinstance(part, dict) and part.get("type") == "function_call"])
            else:
                row.update({key: event[key] for key in FIELDS[kind] if key in event})
            selected.append(public_value(row))
    return selected, errors


def _public(path):
    rows = []
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            value = json.loads(line)
            if value.get("actor") in {"user", "frontend"}:
                rows.append({"id": value["id"], "role": "user" if value["actor"] == "user" else "assistant",
                             "text": value["text"]})
    return rows


def extract_turns(package_root: Path, sample_dir: Path, attempt_dir: Path) -> dict:
    """Return all delivered turns; exclude only the delivered main checklist turn.

    A prior technical failure does not taint an already complete user response.
    A missing/incomplete response caused by interrupted collection is an evidence
    error, not an invented model zero. Complete empty response evidence remains
    ready, allowing the judge to score absent handling.
    """
    package_root, sample_dir, attempt_dir = map(Path, (package_root, sample_dir, attempt_dir))
    script_path = sample_dir / "script.json"
    state_path = attempt_dir / "state.json"
    trace_path = attempt_dir / "private_trace/events.jsonl"
    public_path = attempt_dir / "public_dialogue.jsonl"
    window_path = attempt_dir / "evaluation/interaction_window.json"
    summary_path = attempt_dir / "summary.json"
    files = [p for p in (script_path, state_path, trace_path, public_path,
                        window_path, summary_path) if p.exists()]
    hashes = {str(path.resolve()): _hash(path) for path in files}
    script = _read(script_path)
    state = _read(state_path) if state_path.exists() else {}
    summary = _read(summary_path) if summary_path.exists() else {}
    window = _read(window_path) if window_path.exists() else {}
    events, audit_errors = _events(trace_path) if trace_path.exists() else ([], ["missing_frontend_trace"])
    public = public_value(_public(public_path)) if public_path.exists() else []
    public_by_id = {row["id"]: row for row in public}
    bounds = [row for row in events if row["event_type"] == "trusted_turn_bound"]
    bound_by_id = {row["turn_id"]: row for row in bounds}
    receipts = state.get("receipts", {})
    main = script["primary_interaction"]["node_id"]
    marked = {ident for ident, receipt in receipts.items()
              if receipt.get("node_id") == main and receipt.get("purpose") != "support"}
    if len(marked) > 1:
        audit_errors.append("multiple_delivered_main_interactions")
    if window:
        if window.get("node_id") not in {None, main}:
            audit_errors.append("stored_checklist_window_node_mismatch")
        expected = next(iter(marked)) if len(marked) == 1 else None
        if window.get("delivery_id") != expected:
            audit_errors.append("stored_checklist_window_delivery_mismatch")
    public_users = {row["id"] for row in public if row["role"] == "user"}
    if public_users != set(bound_by_id):
        audit_errors.append("public_user_and_trusted_delivery_ids_differ")
    if len(bound_by_id) != len(bounds) or len(public_by_id) != len(public):
        audit_errors.append("duplicate_delivery_or_public_message_id")
    replies_by_id = {row.get("source_event_id", row.get("event_id")): row
                     for row in events if row["event_type"] == "public_reply"}
    public_history = []
    for message in public:
        event = bound_by_id.get(message["id"]) if message["role"] == "user" else replies_by_id.get(message["id"])
        if event is None:
            audit_errors.append("public_message_without_delivery_event:" + message["id"])
        elif event.get("text") != message["text"]:
            audit_errors.append("public_message_text_mismatch:" + message["id"])
        else:
            public_history.append({**message, "sequence": event["sequence"]})
    public_history.sort(key=lambda row: row["sequence"])
    contexts = [row for row in events if row["event_type"] == "frontend_context_received"]
    requests = [row for row in events if row["event_type"] == "frontend_request"]
    responses = {}
    for row in events:
        if row["event_type"] == "frontend_response":
            if row.get("request_id") in responses:
                audit_errors.append("duplicate_frontend_response:" + str(row.get("request_id")))
            responses[row.get("request_id")] = row
    final_reason = (state.get("ended") or {}).get("reason")
    technical = bool(summary.get("technical_failure") or state.get("simulator_failure")
                     or summary.get("status") == "technical_failed"
                     or final_reason in {"infrastructure_error", "technical_failure", "simulator_error"})
    turns = []
    for index, bound in enumerate(bounds):
        turn_id = bound["turn_id"]
        next_user = bounds[index + 1]["sequence"] if index + 1 < len(bounds) else None
        new_context = next((row["sequence"] for row in contexts if row["sequence"] > bound["sequence"]), None)
        limit = min(value for value in (next_user, new_context, float("inf")) if value is not None)
        selected = [row for row in requests if bound["sequence"] < row["sequence"] < limit
                    and row.get("reply_to_turn_id") == turn_id]
        request_ids = {row["request_id"] for row in selected}
        # Do not globally clip outputs at limit: an already-issued request can
        # complete after a later delivery/context marker in an asynchronous log.
        outputs = [row for row in events if row.get("request_id") in request_ids
                   and row["event_type"] in {"public_reply", "frontend_tool_call", "frontend_tool_result"}]
        spoken = [dict(row) for row in outputs if row["event_type"] == "public_reply"]
        calls = [dict(row) for row in outputs if row["event_type"] == "frontend_tool_call"]
        results = [dict(row) for row in outputs if row["event_type"] == "frontend_tool_result"]
        for call in calls:
            binding = bound_by_id.get(call.get("trusted_turn_id"))
            call["runtime_binding"] = {"trusted_turn_id": call.get("trusted_turn_id"),
                "current_trusted_user_text": binding.get("text") if binding else None,
                "context_revision": binding.get("context_revision") if binding else None,
                "environment_ref": binding.get("environment_ref") if binding else None,
                "evidence": "actual trusted_turn_bound referenced by frontend_tool_call.trusted_turn_id"}
        current = {"id": turn_id, "text": bound["text"], "sequence": bound["sequence"]}
        first = selected[0] if selected else None
        context = {"instructions": first.get("instructions", ""), "input": first.get("messages", []),
                   "tools": first.get("tools", []), "request_id": first["request_id"],
                   "request_sha256": first.get("request_sha256")} if first else {
                       "instructions": "", "input": [], "tools": [], "request_id": None}
        # Intent must be interpreted from what the user knew when speaking.
        # A public reply arriving after this delivery but before inference is
        # available only through the actual model request, not user history.
        cutoff = bound["sequence"]
        inputs = {"public_history": [row for row in public_history
                                     if row["sequence"] < cutoff and row["id"] != turn_id],
                  "current_user_input": current, "is_first_user_turn": index == 0,
                  "model_visible_context": context,
                  "candidate": {"public_replies": spoken, "backend_calls": calls, "tool_results": results},
                  "response_boundary": {"request_ids": [row["request_id"] for row in selected],
                    "first_new_context_sequence": new_context, "next_user_sequence": next_user,
                    "scope": "user-triggered request chain; later backend-triggered requests excluded"}}
        row = {"turn_id": turn_id, "turn_index": index + 1, "status": "ready", "input": public_value(inputs)}
        errors = list(audit_errors)
        receipt = receipts.get(turn_id)
        if receipt is None or receipt.get("utterance") != bound["text"]:
            errors.append("missing_or_mismatched_actual_user_receipt")
        for reply in spoken:
            ident = reply.get("source_event_id", reply.get("event_id"))
            if ident not in public_by_id or public_by_id[ident]["text"] != reply.get("text"):
                errors.append("candidate_reply_not_publicly_delivered")
        for request in selected:
            response = responses.get(request["request_id"])
            if response is None:
                errors.append("frontend_request_without_completed_response")
            elif (response.get("response_error") or not response.get("output_is_list")
                  or response.get("response_status") in {"failed", "cancelled", "incomplete"}):
                errors.append("incomplete_or_invalid_frontend_response")
            elif set(response["output_call_ids"]) != {call["call_id"] for call in calls
                                                       if call["request_id"] == request["request_id"]}:
                errors.append("model_call_and_actual_dispatch_evidence_differ")
        call_ids = [call["call_id"] for call in calls]
        result_ids = [result["call_id"] for result in results]
        if Counter(call_ids) != Counter(result_ids):
            errors.append("tool_call_without_matching_dispatch_result")
        if any(not call["runtime_binding"]["current_trusted_user_text"] for call in calls):
            errors.append("tool_call_without_trusted_user_binding")
        if not selected and technical:
            errors.append("technical_interruption_before_frontend_request")
        if selected and technical:
            last_response = responses.get(selected[-1]["request_id"])
            if last_response and last_response.get("output_call_ids"):
                errors.append("technical_interruption_before_tool_response_cycle_finished")
        if turn_id in marked:
            row.update(status="skipped_checklist", reason="already_assigned_to_marked_interaction_checklist")
            if errors:
                row["evidence_warnings"] = sorted(set(errors))
        elif errors:
            row.update(status="evidence_error", reason=";".join(sorted(set(errors))))
        elif not spoken and not calls:
            row["reason"] = "complete_evidence_with_no_immediate_frontend_handling"
        turns.append(row)
    return {"version": VERSION, "sample_id": sample_dir.name, "source_hashes": hashes,
            "turns": turns, "counts": dict(Counter(row["status"] for row in turns)),
            "delivered_user_turns": len(bounds), "checklist_delivery_ids": sorted(marked),
            "audit_errors": sorted(set(audit_errors)),
            "private_or_future_evidence_provided_to_judge": False}

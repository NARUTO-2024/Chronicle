"""Extract the actual interaction window without exposing future gold dialogue."""
from __future__ import annotations

import copy
import json
from pathlib import Path


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def interaction_window(script, state, events, projected_history):
    node = script["primary_interaction"]["node_id"]
    receipts = [(key, value) for key, value in state.get("receipts", {}).items()
                if value.get("node_id") == node and value.get("purpose") != "support"]
    if len(receipts) != 1:
        return {"status": "interaction_not_delivered", "node_id": node,
                "history": [], "frontend_outputs": [], "delivery_id": None}
    delivery, receipt = receipts[0]
    events = sorted(events, key=lambda row: row["sequence"])
    boundaries = [i for i, row in enumerate(events)
                  if row.get("event_type") == "trusted_turn_bound" and row.get("turn_id") == delivery]
    if len(boundaries) != 1:
        raise ValueError("Interaction needs exactly one real trusted frontend delivery")
    start = boundaries[0]
    end = next((i for i in range(start + 1, len(events))
                if events[i].get("event_type") == "trusted_turn_bound"), len(events))
    requests = {r["request_id"] for r in events[start:end]
                if r.get("event_type") == "frontend_request" and r.get("reply_to_turn_id") == delivery}
    first_request = next((r for r in events[start:end]
                          if r.get("event_type") == "frontend_request" and r.get("request_id") in requests), None)
    if first_request is None:
        return {"status": "frontend_did_not_respond", "node_id": node, "delivery_id": delivery,
                "history": [], "frontend_outputs": []}
    history = [copy.deepcopy(row) for row in projected_history
               if row["trace_sequence"] < first_request["sequence"]]
    calls = {r["call_id"] for r in events[start:end]
             if r.get("event_type") == "frontend_tool_call" and r.get("trusted_turn_id") == delivery}
    outputs = [copy.deepcopy(row) for row in events[start:end]
               if row.get("event_type") in {"public_reply", "frontend_tool_call", "frontend_tool_result"}
               and (row.get("request_id") in requests or row.get("call_id") in calls
                    or row.get("reply_to_turn_id") == delivery)]
    end_sequence = events[end]["sequence"] if end < len(events) else float("inf")
    visible_evidence = [copy.deepcopy(row) for row in projected_history
                        if row["channel"] == "backend_to_frontend"
                        and first_request["sequence"] <= row["trace_sequence"] < end_sequence]
    return {"status": "ok", "node_id": node, "delivery_id": delivery,
            "history": history, "frontend_outputs": outputs,
            "backend_evidence_received_during_response": visible_evidence,
            "source_event_sequences": [events[start]["sequence"], events[end - 1]["sequence"]],
            "frontend_request_id": first_request["request_id"],
            "window_end": "next_real_user_delivery_or_episode_end",
            "future_user_utterances_included": False}


def extract_interaction(run_dir, script):
    from gander_benchmark.data import timeline
    root = Path(run_dir)
    state = json.loads((root / "state.json").read_text())
    node = script["primary_interaction"]["node_id"]
    if not any(receipt.get("node_id") == node and receipt.get("purpose") != "support"
               for receipt in state.get("receipts", {}).values()):
        return interaction_window(script, state, [], [])
    history, trace = timeline(root)
    return interaction_window(script, state, trace, history)

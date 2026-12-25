"""Main checklist evidence, using the same ownership as all-input turn scoring.

The legacy time window in interaction.py is retained for old-run audits. New
episodes use this adapter over turn_evidence_v2, not a second boundary algorithm.
"""
from __future__ import annotations

import copy
from pathlib import Path

from ..data import read, timeline
from ..evaluation.turn_evidence_v2 import VERSION as EVIDENCE_VERSION, extract_turns

VERSION = "main-checklist-input-owned-chain-v2"

# Added only to the main checklist judge. Other turn judges and native task
# acceptance retain their own protocols.
SCORING_POLICY_VERSION = "main-immediate-response-scope-v1"
JUDGE_POLICY = """
MAIN INTERACTION RESPONSE BOUNDARY:
Evaluate all frontend_outputs together as ONE response to current_user_input.
These outputs belong to the same input-owned request chain, using the same
request ownership as ordinary USER/BACKEND turn evaluation. A synchronous
harness tool_result does not begin a new input. In particular, tool call ->
synchronous dispatch receipt -> public reply is one handling chain; the public
reply need not occur in the same assistant message as the tool call. Include
every public reply and tool call in this chain, not only the first or last.
Use request_contexts for the knowledge and actual tool schemas at each request.
A new real user input or consumed asynchronous backend input starts another
chain. Its outputs are excluded. An output delivered late stays with its exact
generating request; never infer ownership from arrival time or similar wording.
Keep all four supplied checklist dimensions. Evaluate public-response obligations
only at this input boundary. An immediate, relevant, factual acknowledgement of
a reason inquiry is sufficient; do not require an implementation explanation,
test evidence or business result that would arrive with a later backend input.
This immediate-response policy takes precedence over conflicting explanation
or detailed-summary requirements in the supplied main-interaction checklist.
Earlier backend facts already visible to the generating request remain valid
evidence: the boundary does not imply the frontend has no prior information.
Any facts the reply volunteers must remain consistent with that visible context.
Apply persona style to the actual immediate reply without forcing a later
explanation into it. For other requests, do not demand unavailable future facts;
retain their actual immediate obligations, scope and constraints. Backend tool
choice and argument obligations remain separate and unchanged.
An accepted dispatch receipt does not prove completed backend work. Do not
invent a missing reply/receipt or use later task outcomes to excuse this chain.
""".strip()


def extract_interaction(run_dir, script, *, sample_dir, package_root):
    """Project the marked v2 USER turn into the existing checklist interface."""
    run_dir, sample_dir, package_root = map(Path, (run_dir, sample_dir, package_root))
    published = read(sample_dir / "script.json")
    if script != published:
        raise ValueError("Checklist script differs from the supplied sample")
    node = script["primary_interaction"]["node_id"]
    state = read(run_dir / "state.json")
    marked = [key for key, value in state.get("receipts", {}).items()
              if value.get("node_id") == node and value.get("purpose") != "support"]
    common = {"protocol": VERSION, "evidence_protocol": EVIDENCE_VERSION,
              "node_id": node, "history": [], "frontend_outputs": []}
    if not marked:
        return {**common, "status": "interaction_not_delivered", "delivery_id": None}
    if len(marked) != 1:
        raise ValueError("Multiple delivered main interactions")

    evidence = extract_turns(package_root, sample_dir, run_dir)
    turns = [t for t in evidence["turns"] if t["is_main_interaction"]]
    if len(turns) != 1 or turns[0]["turn_id"] != "user:" + marked[0]:
        raise ValueError("Main interaction lacks a unique input-owned turn")
    turn = turns[0]
    common.update(delivery_id=marked[0], turn_id=turn["turn_id"],
                  turn_index=turn["turn_index"],
                  request_coverage={k: evidence["request_coverage"][k] for k in
                                    ("total", "owned", "unassigned_request_ids")})
    if turn["status"] != "ready":
        return {**common, "status": "interaction_evidence_error",
                "reason": turn.get("reason", "incomplete_main_interaction_evidence")}

    value = copy.deepcopy(turn["input"])
    boundary = value["response_boundary"]
    candidate = value["candidate"]
    outputs = sorted(candidate["public_replies"] + candidate["backend_calls"]
                     + candidate["tool_results"], key=lambda row: row["sequence"])
    # Keep the established four-channel history representation for checklist
    # consumers, bounded by the same causal cutoff used by ordinary turns.
    history, _ = timeline(run_dir)
    cutoff = boundary["public_history_cutoff_sequence"]
    common.update(
        status="ok", history=[row for row in history if row["trace_sequence"] < cutoff],
        frontend_outputs=outputs, current_user_input=value["current_user_input"],
        trigger=value["trigger"], model_visible_context=value["model_visible_context"],
        request_contexts=value["request_contexts"], response_boundary=boundary,
        frontend_request_id=boundary["request_ids"][0],
        frontend_request_ids=boundary["request_ids"],
        backend_evidence_received_during_response=[],
        window_end="next_real_user_or_consumed_async_backend_input_by_request_ownership",
        source_event_sequences=[value["trigger"]["sequence"],
                                max([value["trigger"]["sequence"]]
                                    + [row["sequence"] for row in outputs])],
        future_user_utterances_included=False,
        synchronous_harness_receipts_start_new_turn=False,
    )
    if "audio_binding_evidence" in value:
        common["audio_binding_evidence"] = value["audio_binding_evidence"]
    return common

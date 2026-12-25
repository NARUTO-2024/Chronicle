"""Causal frontend-input slices for text and native-audio E2E trajectories.

Only delivered user inputs and consumed asynchronous backend messages start a
turn. Synchronous dispatch receipts stay in the initiating request chain. A
request belongs to at most one turn; output association never uses semantic
similarity. Native audio consumption may be acknowledged *after* its generating
request, so its recorded native event ID takes precedence over log proximity.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from gander_benchmark.data import public_value, read, sha

VERSION = "all-frontend-input-causal-evidence-v2"
FIELDS = {
    "trusted_turn_bound": ("turn_id", "text", "context_revision", "environment_ref", "audio"),
    "frontend_request": ("request_id", "reply_to_turn_id", "messages", "instructions", "tools",
                         "request_sha256", "backend_context_bindings", "input_modality", "model_session_id"),
    "frontend_tool_call": ("request_id", "call_id", "name", "arguments", "trusted_turn_id"),
    "frontend_tool_result": ("request_id", "call_id", "trusted_turn_id", "result"),
    "backend_result": ("content", "delivery_id", "task_id", "effective_goal_version", "content_scope"),
    "frontend_context_received": ("backend_event_id", "message_index", "native_event_id", "delivery_id",
                                  "task_id", "content_sha256", "queued_content_sha256", "content_scope"),
    "public_reply": ("request_id", "generation_request_id", "reply_to_turn_id", "text", "audio",
                     "generation_id", "utterance_sequence", "backend_evidence_ids", "transcript_source"),
    "gander_audio_reply_ready": ("generation_id", "utterance_sequence", "audio"),
    "gander_audio_cancelled": ("generation_id",),
    "frontend_error": ("request_id", "reason", "error_type"),
}
NATIVE_FIELDS = ("type", "generation_id", "unit_id", "is_listen", "end_of_turn",
                 "tool_error", "tool_calls", "interrupted")


def _file_lines(path):
    with Path(path).open() as stream:
        yield from stream


def _trace(path):
    rows, errors, last = [], [], -1
    if not path.exists():
        return [], ["missing_frontend_trace"]
    for number, line in enumerate(_file_lines(path), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"invalid_trace_json_line:{number}")
            continue
        seq = event.get("sequence")
        if type(seq) is not int or seq <= last:
            errors.append(f"invalid_trace_sequence:{number}")
            continue
        last = seq
        kind = event.get("event_type")
        if kind not in FIELDS and kind != "frontend_response":
            continue
        row = {key: event[key] for key in ("event_type", "sequence", "event_id", "source_event_id") if key in event}
        if kind == "frontend_response":
            row["request_id"] = event.get("request_id")
            if "native_payload" in event:
                row["native"] = {key: event["native_payload"][key] for key in NATIVE_FIELDS if key in event["native_payload"]}
            else:
                response = event.get("response") or {}
                output = response.get("output")
                row.update(response_status=response.get("status"), response_error=bool(response.get("error")),
                           output_is_list=isinstance(output, list),
                           output_call_ids=[p.get("call_id") for p in output or []
                                            if isinstance(p, dict) and p.get("type") == "function_call"])
        else:
            row.update({key: event[key] for key in FIELDS[kind] if key in event})
        rows.append(public_value(row))
    return rows, errors


def _aliases(event):
    return {event[key] for key in ("event_id", "source_event_id") if event.get(key)}


def _binding_ids(request):
    return {b.get("backend_event_id") if isinstance(b, dict) else b
            for b in request.get("backend_context_bindings", [])}


def _message_contains(request, context, source):
    """Verify a text context's exact message-index binding, not fuzzy overlap.

    Supports both Gander `worker_delivery` JSON envelopes and non-Gander harness
    payloads such as `{kind, status, notice}` plain-text / XML-tag deliveries.
    """
    index = context.get("message_index")
    messages = request.get("messages", [])
    if type(index) is not int or not 0 <= index < len(messages):
        return False
    raw_content = messages[index].get("content")
    src_content = source.get("content")
    if raw_content == src_content:
        return True
    if isinstance(raw_content, str) and isinstance(src_content, dict):
        for key in ("notice", "notice_text", "message", "body", "content", "text"):
            val = src_content.get(key)
            if isinstance(val, str) and val and (raw_content == val or val in raw_content):
                return True
    content = raw_content
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            return False
    return (content == src_content or
            isinstance(content, dict) and content.get("backend_event_id") == context.get("backend_event_id")
            and content.get("backend_result") == src_content)


def _request_context(request):
    return {"request_id": request["request_id"], "sequence": request["sequence"],
            "instructions": request.get("instructions", ""), "input": request.get("messages", []),
            "tools": request.get("tools", []), "request_sha256": request.get("request_sha256"),
            "backend_context_bindings": request.get("backend_context_bindings", []),
            "input_modality": request.get("input_modality", "text")}


def _business_sync_result(result):
    """Flag explicit substantive synchronous payloads; never force them into an ACK."""
    if not isinstance(result, dict):
        return bool(result)
    if result.get("type") in {"worker_delivery", "backend_result", "clarification", "permission_request"}:
        return True
    if any(result.get(key) for key in ("backend_result", "business_result", "final_result", "question")):
        return True
    # Native dispatch ACKs use content for the task's short display name.
    if "task_ids" in result and set(result) <= {"status", "task_ids", "content", "reason", "error", "code"}:
        return False
    return bool(result.get("content"))


def extract_turns(package_root: Path, sample_dir: Path, attempt_dir: Path, *, verify_audio=True) -> dict:
    """Return immutable judge inputs plus a complete request-coverage audit.

    Original scripts supply only the main-node *membership* and the static
    evaluator-only persona. Future agenda, rules, scores, private reasoning and
    final task state are not passed to the semantic judge.
    """
    package_root, sample_dir, attempt_dir = map(Path, (package_root, sample_dir, attempt_dir))
    script_path, state_path = sample_dir / "script.json", attempt_dir / "state.json"
    summary_path = attempt_dir / "summary.json"
    trace_path, public_path = attempt_dir / "private_trace/events.jsonl", attempt_dir / "public_dialogue.jsonl"
    persona_path = sample_dir / "persona.evaluator_only.json"
    paths = [p for p in (script_path, persona_path, state_path, summary_path, trace_path, public_path) if p.exists()]
    sources = {str(p.resolve()): sha(p) for p in paths}
    script = read(script_path) if script_path.exists() else {}
    state = read(state_path) if state_path.exists() else {}
    summary = read(summary_path) if summary_path.exists() else {}
    persona = read(persona_path) if persona_path.exists() else script.get("persona", {})
    if isinstance(persona, dict) and "persona" in persona:
        persona = persona["persona"]
    events, audit_errors = _trace(trace_path)
    kinds = defaultdict(list)
    for event in events:
        kinds[event["event_type"]].append(event)
    native = any("native" in e for e in kinds["frontend_response"])
    public = []
    if public_path.exists():
        for line in _file_lines(public_path):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("actor") in {"user", "frontend"}:
                public.append({"id": item["id"], "role": "user" if item["actor"] == "user" else "assistant", "text": item["text"]})
    users = {x["id"]: x for x in public if x["role"] == "user"}
    public_by_id = {x["id"]: x for x in public}
    bounds = {x["turn_id"]: x for x in kinds["trusted_turn_bound"]}
    if len(bounds) != len(kinds["trusted_turn_bound"]) or len(public_by_id) != len(public):
        audit_errors.append("duplicate_public_or_user_delivery_id")
    if set(users) != set(bounds):
        audit_errors.append("public_user_and_trusted_delivery_ids_differ")
    requests = kinds["frontend_request"]
    request_by_id = {r["request_id"]: r for r in requests}
    if len(request_by_id) != len(requests):
        audit_errors.append("duplicate_frontend_request_id")
    responses, response_aliases = defaultdict(list), {}
    for e in kinds["frontend_response"]:
        responses[e.get("request_id")].append(e)
        for alias in _aliases(e):
            if alias in response_aliases:
                audit_errors.append("duplicate_response_event_alias:" + alias)
            response_aliases[alias] = e
    backend_aliases = {}
    for e in kinds["backend_result"]:
        for alias in _aliases(e):
            if alias in backend_aliases:
                audit_errors.append("duplicate_backend_event_alias:" + alias)
            backend_aliases[alias] = e
    main = script.get("primary_interaction", {}).get("node_id")
    marked = {key for key, value in state.get("receipts", {}).items()
              if main and value.get("node_id") == main and value.get("purpose") != "support"}
    if len(marked) > 1:
        audit_errors.append("multiple_delivered_main_interactions")

    # Establish exact native waveform -> public-ASR -> generating-request links.
    starts, open_generation, utterance = {}, {}, 0
    cancelled = set()
    for e in events:
        if e["event_type"] == "gander_audio_cancelled":
            generation = str(e["generation_id"])
            cancelled.update((generation, n) for g, n in starts if g == generation)
            open_generation.pop(generation, None)
        payload = e.get("native")
        if (not payload or payload.get("type") in {"tool.call", "tool.error"}
                or payload.get("is_listen") or payload.get("unit_id") is None):
            continue
        generation = str(payload.get("generation_id"))
        if generation not in open_generation:
            utterance += 1
            open_generation[generation] = utterance
            starts[(generation, utterance)] = e
        if payload.get("end_of_turn"):
            open_generation.pop(generation, None)
    ready_by_id = {e.get("source_event_id", e.get("event_id")): e for e in kinds["gander_audio_reply_ready"]}
    replies, reply_by_id, reply_errors = [], {}, defaultdict(list)
    associated_starts = set()
    for original in kinds["public_reply"]:
        reply = dict(original)
        ident = reply.get("source_event_id", reply.get("event_id"))
        if ident not in public_by_id or public_by_id[ident]["text"] != reply.get("text"):
            audit_errors.append("public_reply_not_in_actual_dialogue:" + str(ident))
        request_id = reply.get("request_id") or reply.get("generation_request_id")
        if native and reply.get("generation_id") is not None:
            key = (str(reply["generation_id"]), reply.get("utterance_sequence"))
            start = starts.get(key)
            if start:
                request_id = start["request_id"]
                associated_starts.add(key)
                reply["generation_start_sequence"] = start["sequence"]
            else:
                audit_errors.append("public_audio_without_generation_start:" + str(ident))
            ready = ready_by_id.get(ident)
            if not ready or ready.get("audio", {}).get("sha256") != reply.get("audio", {}).get("sha256"):
                reply_errors[request_id].append("public_audio_without_matching_completed_waveform")
            if verify_audio:
                audio = reply.get("audio") or {}
                path = Path(audio.get("path", ""))
                if not path.is_file() or sha(path) != audio.get("sha256"):
                    reply_errors[request_id].append("public_audio_missing_or_hash_mismatch")
                else:
                    sources[str(path.resolve())] = audio["sha256"]
        reply["generation_request_id"] = request_id
        if request_id not in request_by_id:
            audit_errors.append("public_reply_without_recorded_request:" + str(ident))
        else:
            reply["knowledge_request_sequence"] = request_by_id[request_id]["sequence"]
        replies.append(reply)
        reply_by_id[ident] = reply
    for key, start in starts.items():
        if key not in associated_starts and key not in cancelled:
            reply_errors[start["request_id"]].append("native_speech_without_completed_public_audio")
    history = []
    for item in public:
        event = bounds.get(item["id"]) if item["role"] == "user" else reply_by_id.get(item["id"])
        if event:
            history.append({**item, "sequence": event["sequence"]})
    history.sort(key=lambda x: x["sequence"])

    triggers, duplicate_contexts = [], []
    for bound in kinds["trusted_turn_bound"]:
        sid = bound["turn_id"]
        receipt = state.get("receipts", {}).get(sid)
        errors = []
        if receipt is None or receipt.get("utterance") != users.get(sid, {}).get("text"):
            errors.append("missing_or_mismatched_actual_user_receipt")
        if not native and users.get(sid, {}).get("text") != bound.get("text"):
            errors.append("text_user_and_trusted_input_differ")
        triggers.append({"kind": "USER", "id": sid, "sequence": bound["sequence"],
                         "bound": bound, "errors": errors, "forced_request_ids": set()})
    seen_backend = set()
    explicit_received_bids = {
        c.get("backend_event_id")
        for c in kinds["frontend_context_received"]
        if c.get("backend_event_id")
    }
    received_contexts = list(kinds["frontend_context_received"])
    # Custom non-Gander harnesses (e.g. AmphionLive `{kind, status, notice}`) may
    # bind `backend_event_id` directly on the first consuming `frontend_request`
    # without emitting a separate `frontend_context_received` log event.
    for req in requests:
        for binding in req.get("backend_context_bindings") or ():
            bid = binding.get("backend_event_id") if isinstance(binding, dict) else binding
            if not bid or bid in explicit_received_bids or bid not in backend_aliases:
                continue
            src = backend_aliases[bid]
            if src.get("sequence", float("inf")) >= req["sequence"]:
                continue
            explicit_received_bids.add(bid)
            received_contexts.append({
                "event_type": "frontend_context_received",
                "sequence": req["sequence"],
                "backend_event_id": bid,
                "message_index": binding.get("message_index") if isinstance(binding, dict) else None,
                "delivery_id": (binding.get("delivery_id") if isinstance(binding, dict) else None) or src.get("delivery_id"),
                "task_id": (binding.get("task_id") if isinstance(binding, dict) else None) or src.get("task_id"),
                "content_scope": (binding.get("content_scope") if isinstance(binding, dict) else None) or src.get("content_scope", "recorded_frontend_message"),
                "_bound_request_id": req["request_id"],
            })

    for context in received_contexts:
        bid = context.get("backend_event_id")
        if bid in seen_backend:
            duplicate_contexts.append({"backend_event_id": bid, "sequence": context["sequence"]})
            continue
        seen_backend.add(bid)
        source = backend_aliases.get(bid)
        errors, forced = [], set()
        if context.get("_bound_request_id") in request_by_id:
            forced.add(context["_bound_request_id"])
        if source is None:
            errors.append("consumed_backend_context_without_source_payload")
            source = {}
        if source.get("sequence", float("inf")) >= context["sequence"]:
            errors.append("backend_source_not_queued_before_consumption")
        if context.get("delivery_id") and context["delivery_id"] != source.get("delivery_id"):
            errors.append("backend_delivery_id_mismatch")
        if context.get("native_event_id"):
            response = response_aliases.get(context["native_event_id"])
            if response and response.get("request_id") in request_by_id:
                forced.add(response["request_id"])
                if source.get("sequence", float("inf")) >= request_by_id[response["request_id"]]["sequence"]:
                    errors.append("backend_queued_after_consuming_request")
            else:
                errors.append("native_consumption_without_exact_response_request_binding")
            if "content" in source and context.get("queued_content_sha256"):
                digest = hashlib.sha256(json.dumps(source["content"], sort_keys=True).encode()).hexdigest()
                if digest != context["queued_content_sha256"]:
                    errors.append("queued_backend_content_hash_mismatch")
        message = {"backend_event_id": bid, "delivery_id": source.get("delivery_id"),
                   "task_id": source.get("task_id"), "content": source.get("content"),
                   "queued_sequence": source.get("sequence"), "delivered_sequence": context["sequence"],
                   "consumption_request_id": next(iter(forced)) if forced else None,
                   "content_scope": context.get("content_scope", source.get("content_scope", "recorded_frontend_message"))}
        triggers.append({"kind": "BACKEND", "id": bid or "missing-" + str(context["sequence"]),
                         "sequence": context["sequence"], "messages": [message], "contexts": [context],
                         "sources": [source], "errors": errors, "forced_request_ids": forced})
    triggers.sort(key=lambda x: x["sequence"])
    # Co-consumed messages are one input batch and one scored response, never
    # duplicate scores for a shared model request.
    merged = []
    for trigger in triggers:
        previous = merged[-1] if merged else None
        same_native = bool(previous and previous["forced_request_ids"] & trigger["forced_request_ids"])
        no_request_between = bool(previous and not any(previous["sequence"] < r["sequence"] < trigger["sequence"] for r in requests))
        same_text_batch = bool(previous and not previous["forced_request_ids"] and not trigger["forced_request_ids"] and no_request_between)
        if previous and previous["kind"] == trigger["kind"] == "BACKEND" and (same_native or same_text_batch):
            for key in ("messages", "contexts", "sources", "errors"):
                previous[key].extend(trigger[key])
            previous["forced_request_ids"].update(trigger["forced_request_ids"])
        else:
            merged.append(trigger)
    triggers = merged
    for trigger in triggers:
        trigger["key"] = trigger["kind"].lower() + ":" + trigger["id"]
    ownership, unassigned = {}, []
    for request in requests:
        rid = request["request_id"]
        forced = [t for t in triggers if rid in t["forced_request_ids"]]
        if len(forced) > 1:
            audit_errors.append("request_consumes_multiple_unmerged_inputs:" + rid)
            unassigned.append(rid)
            continue
        preceding = [t for t in triggers if t["sequence"] < request["sequence"]]
        owner = forced[0] if forced else preceding[-1] if preceding else None
        if owner is None:
            unassigned.append(rid)
            continue
        if owner["kind"] == "USER" and request.get("reply_to_turn_id") != owner["id"]:
            owner["errors"].append("request_user_delivery_binding_mismatch")
        if owner["kind"] == "BACKEND" and not forced:
            for context, source in zip(owner["contexts"], owner["sources"]):
                if context.get("backend_event_id") not in _binding_ids(request) and not _message_contains(request, context, source):
                    owner["errors"].append("backend_input_without_request_consumption_binding")
        ownership[rid] = owner["key"]
    unsupported_sync = [e for e in kinds["frontend_tool_result"] if _business_sync_result(e.get("result"))]
    unsupported_requests = {e.get("request_id") for e in unsupported_sync}
    def visible_context(request):
        value = _request_context(request)
        available = []
        for trigger in triggers:
            if trigger["kind"] != "BACKEND":
                continue
            for message in trigger["messages"]:
                if (message["consumption_request_id"] == request["request_id"]
                        or message["delivered_sequence"] < request["sequence"]
                        and message["backend_event_id"] in _binding_ids(request)):
                    available.append(message)
        value["consumed_backend_context"] = available
        if native:
            value["native_context_scope"] = "Recorded instructions and explicitly consumed payloads before token-budget fitting; public ASR is evidence of conversation, not a fabricated text-only model request."
        return value
    turns = []
    user_index = 0
    for index, trigger in enumerate(triggers, 1):
        kind, tid = trigger["kind"], trigger["id"]
        selected = [r for r in requests if ownership.get(r["request_id"]) == trigger["key"]]
        ids = {r["request_id"] for r in selected}
        first = selected[0] if selected else None
        errors = list(audit_errors) + trigger["errors"]
        if not selected:
            errors.append("input_without_recorded_frontend_request")
        if ids & unsupported_requests:
            errors.append("unsupported_substantive_synchronous_backend_return")
        spoken = [r for r in replies if r["generation_request_id"] in ids]
        calls = [dict(e) for e in kinds["frontend_tool_call"] if e.get("request_id") in ids]
        results = [dict(e) for e in kinds["frontend_tool_result"] if e.get("request_id") in ids]
        for call in calls:
            bound = bounds.get(call.get("trusted_turn_id"))
            if bound and bound["sequence"] >= call["sequence"]:
                bound = None
                errors.append("tool_call_binding_refers_to_future_user_input")
            call["runtime_binding"] = {"trusted_turn_id": call.get("trusted_turn_id"),
                "current_trusted_user_text": bound.get("text") if bound else None,
                "context_revision": bound.get("context_revision") if bound else None,
                "environment_ref": bound.get("environment_ref") if bound else None}
            if not bound:
                errors.append("tool_call_without_trusted_user_binding")
        if Counter((c.get("request_id"), c.get("call_id")) for c in calls) != Counter((r.get("request_id"), r.get("call_id")) for r in results):
            errors.append("tool_call_without_matching_dispatch_result")
        selected_responses = [e for rid in ids for e in responses.get(rid, [])]
        if native:
            if selected and not selected_responses:
                errors.append("no_native_model_output_evidence")
            for e in selected_responses:
                if e.get("native", {}).get("type") == "tool.error":
                    calls.append({"sequence": e["sequence"], "event_id": e.get("event_id"),
                                  "request_id": e["request_id"], "execution_status": "not_dispatched_invalid_native_tool",
                                  "error": e["native"].get("tool_error")})
        else:
            for request in selected:
                completed = responses.get(request["request_id"], [])
                if len(completed) != 1:
                    errors.append("missing_or_duplicate_frontend_response")
                    continue
                response = completed[0]
                if response.get("response_error") or not response.get("output_is_list") or response.get("response_status") in {"failed", "cancelled", "incomplete"}:
                    errors.append("incomplete_or_invalid_frontend_response")
                if Counter(response.get("output_call_ids", [])) != Counter(c.get("call_id") for c in calls if c.get("request_id") == request["request_id"]):
                    errors.append("model_call_and_actual_dispatch_evidence_differ")
        for rid in ids:
            errors.extend(reply_errors[rid])
        if any(e.get("request_id") in ids for e in kinds["frontend_error"]):
            errors.append("frontend_transport_or_runtime_error")
        cutoff = min(trigger["sequence"], first["sequence"]) if first else trigger["sequence"]
        # Native clock/PCM steps can number in the thousands. Keep every ID in
        # the ownership audit but render context only for the initial request
        # and requests that actually generated a public reply or tool action.
        context_ids = {first["request_id"]} if first else set()
        context_ids.update(r["generation_request_id"] for r in spoken)
        context_ids.update(c.get("request_id") for c in calls)
        pub_hist = [r for r in history if r["sequence"] < cutoff]
        user_utt_hist = [
            {"turn_index": ui, "id": r.get("id"), "text": r.get("text", ""), "is_current_turn": False}
            for ui, r in enumerate([m for m in pub_hist if m.get("role") == "user"])
        ]
        value = {"trigger": {"kind": kind, "input_ids": [m["backend_event_id"] for m in trigger["messages"]] if kind == "BACKEND" else [tid],
                              "sequence": trigger["sequence"], "consumption_request_ids": sorted(trigger["forced_request_ids"])},
                 "user_utterance_history": user_utt_hist,
                 "public_history": pub_hist,
                 "model_visible_context": visible_context(first) if first else {},
                 "request_contexts": [visible_context(r) for r in selected if r["request_id"] in context_ids],
                 "candidate": {"public_replies": spoken, "backend_calls": calls, "tool_results": results},
                 "evaluation_persona": {
                     "mode": "dialogue_derived_only",
                     "profile_available": False,
                     "scope": "Derive user persona ONLY from user_utterance_history (progressive user utterances up to this turn); hidden evaluator profiles are excluded.",
                 },
                 "response_boundary": {"request_ids": [r["request_id"] for r in selected],
                     "scope": "unique input-owned request chain; outputs remain attached to their exact generating request even when delivered later",
                     "public_history_cutoff_sequence": cutoff,
                     "context_rendering": "Initial request and each public-reply/tool-generating request; repeated idle native clock requests remain in the request coverage audit.",
                     "request_count": len(selected), "observed_response_events": len(selected_responses),
                     "native_listen_units": sum(bool(e.get("native", {}).get("is_listen")) for e in selected_responses)}}
        if kind == "USER":
            cur_text = users.get(tid, {}).get("text", trigger["bound"].get("text"))
            value.update(current_user_input={"id": tid, "text": cur_text,
                                            "sequence": trigger["sequence"]}, is_first_user_turn=user_index == 0)
            if cur_text and str(cur_text).strip():
                value["user_utterance_history"].append({
                    "turn_index": len(value["user_utterance_history"]),
                    "id": tid,
                    "text": str(cur_text).strip(),
                    "is_current_turn": True,
                })
            if native:
                value["audio_binding_evidence"] = {"actual_user_asr": trigger["bound"].get("text"),
                    "public_source_text": users.get(tid, {}).get("text"),
                    "scope": "actual ASR binds backend calls; never assume it equals the original utterance"}
            user_index += 1
        else:
            value["current_backend_input"] = {"messages": trigger["messages"], "boundary_sequence": cutoff,
                                               "context_receipt_sequence": trigger["sequence"]}
        # Notes are evaluator-only and bounded by the latest actually delivered
        # USER input. Never read the episode's final published-note state.
        # A native consumption acknowledgement can arrive after another USER
        # delivery. Use the request boundary, as for public history, so that
        # late acknowledgements cannot expose notes to an earlier generation.
        eligible_bounds = [b for b in bounds.values() if b["sequence"] <= cutoff]
        if eligible_bounds:
            latest = max(eligible_bounds, key=lambda b: b["sequence"])
            from .literal_note_context import e2e_context
            attachments, proofs = e2e_context(attempt_dir, sample_dir.name, latest["turn_id"],
                                             {b["turn_id"] for b in eligible_bounds})
            sources.update(proofs)
            if attachments is not None:
                value["literal_attachments_evaluator_only"] = attachments
        if kind == "USER" and state.get("receipts", {}).get(tid, {}).get("purpose") == "chitchat":
            kind = "CHITCHAT"
            value["trigger"]["kind"] = kind
        row = {"turn_id": trigger["key"], "turn_index": index,
               "input_kind": kind, "is_main_interaction": kind == "USER" and tid in marked,
               "status": "evidence_error" if errors else "ready", "input": public_value(value)}
        if errors:
            row["reason"] = ";".join(sorted(set(errors)))
        turns.append(row)
    return {"version": VERSION, "sample_id": sample_dir.name, "modality": "native_audio" if native else "text",
            "source_hashes": sources, "turns": turns, "counts": dict(Counter(t["status"] for t in turns)),
            "delivered_user_turns": len(bounds), "consumed_backend_inputs": len(seen_backend),
            "backend_input_groups": sum(t["input_kind"] == "BACKEND" for t in turns),
            "main_interaction_delivery_ids": sorted(marked), "audit_errors": sorted(set(audit_errors)),
            "request_coverage": {"total": len(requests), "owned": len(ownership),
                "unassigned_request_ids": sorted(set(unassigned)), "ownership": ownership,
                "duplicate_backend_receipts": duplicate_contexts,
                "unsupported_synchronous_business_results": [{k: e.get(k) for k in ("sequence", "request_id", "call_id")} for e in unsupported_sync],
                "undelivered_backend_event_ids": sorted(e.get("source_event_id", e.get("event_id")) for e in kinds["backend_result"] if not (_aliases(e) & seen_backend))},
            "private_or_future_evidence_provided_to_judge": False,
            "static_persona_provided_for_evaluation_only": True,
            "episode_status": summary.get("status")}

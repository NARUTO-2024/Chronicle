"""Lossless, four-channel snapshots and deterministic, performance-blind sampling."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re

CHANNELS = {"user_to_frontend", "frontend_to_user", "frontend_to_backend", "backend_to_frontend"}
GANDER_FUNCTION_NAMES = ("task_start", "task_send", "task_resolve")


def harness_name_free(checklist):
    """Eligibility concerns rule portability, never the recorded model score.

    Inspect all four criteria including nested subchecks and metadata. Actual
    historical calls are retained elsewhere as observed evidence.
    """
    encoded = json.dumps(checklist, ensure_ascii=False)
    return not any(name in encoded.lower() for name in GANDER_FUNCTION_NAMES)


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def public_value(value):
    """Exclude private reasoning and credential fields without shortening dialogue."""
    if isinstance(value, dict):
        return {k: public_value(v) for k, v in value.items()
                if k.lower() not in {"reasoning", "reasoning_content", "encrypted_content", "api_key", "authorization", "access_token", "refresh_token", "claim_token", "route_token"}}
    if isinstance(value, list):
        return [public_value(v) for v in value if not (isinstance(v, dict) and v.get("type") == "reasoning")]
    if isinstance(value, str):
        value = re.sub(r"\bsk-[A-Za-z0-9_.-]{16,}", "[REDACTED_CREDENTIAL]", value)
        return re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", "Bearer [REDACTED_CREDENTIAL]", value)
    return value


def balanced_sample(rows, seed, *, cover_sources=False):
    """50 per domain; optionally reserve one random member of each source benchmark."""
    rng = random.Random(seed)
    selected = []
    for domain in ("code", "general"):
        pool = sorted((r for r in rows if r["domain"] == domain), key=lambda r: r["sample_id"])
        chosen = []
        if cover_sources:
            for source in sorted({r["source"] for r in pool}):
                chosen.append(rng.choice([r for r in pool if r["source"] == source]))
        used = {r["sample_id"] for r in chosen}
        remaining = [r for r in pool if r["sample_id"] not in used]
        selected.extend(chosen + rng.sample(remaining, 50 - len(chosen)))
    rng.shuffle(selected)
    return selected


def timeline(attempt):
    attempt = Path(attempt)
    trace = lines(attempt / "private_trace/events.jsonl")
    public = lines(attempt / "public_dialogue.jsonl")
    bound = {e["turn_id"]: e for e in trace if e["event_type"] == "trusted_turn_bound"}
    published = {e.get("source_event_id"): e for e in trace if e["event_type"] == "public_reply"}
    delivered = {
        e.get("backend_event_id"): e
        for e in trace
        if e["event_type"] == "frontend_context_received" and e.get("backend_event_id")
    }
    for req in trace:
        if req.get("event_type") != "frontend_request":
            continue
        for binding in req.get("backend_context_bindings") or ():
            bid = binding.get("backend_event_id") if isinstance(binding, dict) else binding
            if bid and bid not in delivered:
                delivered[bid] = {"timestamp": req.get("timestamp"), "sequence": req["sequence"]}
    out = []
    for msg in public:
        if msg.get("actor") not in {"user", "frontend"}:
            continue
        user = msg["actor"] == "user"
        event = bound.get(msg["id"]) if user else published.get(msg["id"])
        if not event:
            raise ValueError(f"Public message lacks trusted delivery evidence: {msg['id']}")
        out.append({"id": ("U:" if user else "F:") + msg["id"],
                    "channel": "user_to_frontend" if user else "frontend_to_user",
                    "at": event["timestamp"], "trace_sequence": event["sequence"],
                    "text": msg["text"], "reply_to_public_message_id": msg.get("response_to_public_message_id")})
    for event in trace:
        kind = event["event_type"]
        base = {"at": event.get("timestamp"), "trace_sequence": event["sequence"]}
        if kind == "frontend_tool_call":
            out.append(dict(base, id="C:" + event["event_id"], channel="frontend_to_backend",
                            name=event["name"], arguments=event.get("arguments"), raw_arguments=event.get("raw_arguments"),
                            call_id=event["call_id"], trusted_user_input_id=event.get("trusted_turn_id"),
                            runtime_bound_user_text=bound.get(event.get("trusted_turn_id"), {}).get("text")))
        elif kind == "frontend_tool_result":
            out.append(dict(base, id="T:" + event["event_id"], channel="backend_to_frontend",
                            subtype="synchronous_tool_result", call_id=event["call_id"], content=event["result"]))
        elif kind == "backend_result":
            receipt = delivered.get(event.get("source_event_id", event["event_id"]))
            if receipt:
                out.append(dict(base, id="B:" + event["event_id"], channel="backend_to_frontend",
                                subtype="delivered_backend_message", at=receipt["timestamp"],
                                trace_sequence=receipt["sequence"], content=event["content"],
                                task_id=event.get("task_id"), delivery_id=event.get("delivery_id")))
    out.sort(key=lambda e: (e["trace_sequence"], e["at"], e["id"]))
    if len({e["id"] for e in out}) != len(out):
        raise ValueError("Duplicate projected event")
    return public_value(out), trace


def interaction_snapshot(attempt, cut):
    history, trace = timeline(attempt)
    current_id = "U:" + cut["current_user_input_id"]
    current = [e for e in history if e["id"] == current_id]
    if len(current) != 1:
        raise ValueError("Interaction must appear exactly once")
    current = current[0]
    if current["text"] != cut["utterance"]:
        raise ValueError("Interaction text mismatch")
    # The boundary is the actual frontend request. Asynchronous messages delivered
    # after the user turn but before that request are still visible to the model.
    previous = [e for e in history if e["trace_sequence"] < cut["boundary_sequence"] and e["id"] != current_id]
    request = next(e for e in trace if e["event_type"] == "frontend_request" and e.get("request_id") == cut["frontend_request_id"])
    return previous, current, public_value({"instructions": request.get("instructions"), "input": request.get("messages", []), "tools": request.get("tools", [])})


def e2e_checklist(rules):
    groups = rules["frontend_checklist"]
    if isinstance(groups, dict):
        groups = list(groups.values())
    by_dimension = {g["dimension"]: g for g in groups}
    mapping = [("evidence", "user_content"), ("persona", "persona_consistency"),
               ("routing", "backend_tool_choice"), ("arguments", "backend_tool_arguments")]
    return [{"id": output_id, "source_dimension": dimension, "rule": by_dimension[dimension]}
            for dimension, output_id in mapping]

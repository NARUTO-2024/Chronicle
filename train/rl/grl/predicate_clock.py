"""Pair native simulation clocks and authored UUID streams, scoped to the isolated worker."""

import hashlib
import json
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from pathlib import Path

from .io import append, read, rows
from .predicate_tape import actors


def _legacy_event_clocks(root):
    """Index pre-clock-schema event timestamps from the original checkpoint."""
    with closing(sqlite3.connect((root / "ledger.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = {}
        for owner, payload in db.execute("SELECT owner_id, payload FROM entities WHERE kind = 'realtime_context'"):
            event = json.loads(payload)
            events[owner, event["session_id"], event["seq"]] = event
    public = read(root / "cut.json")["simulator"].get("public_dialogue.jsonl", [])
    return events, public


def _legacy_frontend_time(frame, events, public, positions):
    """Only reconstruct timestamp fields for native events present at this cut."""
    frontend = frame.f_locals["self"]
    if frame.f_code.co_name == "_run":
        item = frame.f_locals["item"]
        if frontend._latest_turn_id == item["turn_id"]:
            return next((m["timestamp"] for m in public
                         if m.get("id") == item["turn_id"] and "timestamp" in m), None)
        event = events.get((frontend.owner_id, frontend.session_id, frontend.coordinator._context_seq + 1))
        if event and event["kind"] == "audio_transcript" and event["text"] == item["text"].strip():
            return event["timestamp_ms"] / 1000
    if frame.f_code.co_name == "_generate":
        i = positions.get("legacy_public_reply", 0)
        positions["legacy_public_reply"] = i + 1
        replies = [m for m in public if m.get("role") == "assistant"]
        if i < len(replies) and replies[i].get("text") == frame.f_locals["text"]:
            return replies[i].get("timestamp")
    if frame.f_code.co_name == "_record_realtime_context":
        event = events.get((frontend.owner_id, frontend.session_id, frontend._context_seq))
        if event and all(event[k] == frame.f_locals[k] for k in ("kind", "role", "text")):
            return event["timestamp_ms"] / 1000
    return None


def install(config, seed):
    import os

    root = Path(os.environ["GRL_PREDICATE_TAPE"])
    child = bool(config.get("sibling_cut"))
    original_time = time.time
    original_uuid = uuid.uuid4
    uuid_counts = {}
    clocks = {}
    positions = {}
    sources = (
        "/train_collect/",
        "/gander_e2e/",
        "/gander_sim/",
        "/snapshot_runtime/",
        "/gander_runtime/",
        "/CVPR-becnhmark-multi/",
        "/grl/fast_simulator.py",
    )
    # Old cuts may contain collect.py progress polls and lack frontend event times.
    # Keep the original site keys for causal simulator clocks across both schemas.
    schema = root / "event_clock_version"
    legacy = child and not schema.exists()
    if not child:
        schema.write_text("2\n")
    legacy_events = _legacy_event_clocks(root) if legacy else None
    if child and (root / "clocks.jsonl").is_file():
        for row in rows(root / "clocks.jsonl"):
            clocks.setdefault(row["site"], []).append(row["value"])

    def site(frame):
        name = frame.f_code.co_filename
        for marker in sources:
            if marker in name:
                return (
                    name.split(marker, 1)[1]
                    + ":"
                    + str(frame.f_code.co_firstlineno)
                    + ":"
                    + str(frame.f_lineno)
                )
        return None

    def native_uuid():
        key = site(sys._getframe(1))
        if key is None:
            return original_uuid()
        ordinal = uuid_counts.get(key, 0)
        uuid_counts[key] = ordinal + 1
        material = json.dumps([seed, key, ordinal]).encode()
        return uuid.UUID(bytes=hashlib.sha256(material).digest()[:16], version=4)

    def simulation_time():
        frame = sys._getframe(1)
        name = frame.f_code.co_filename
        # Multitask collect.run only reads the clock for started_at, status
        # polling and finished_at. Poll counts can change during prefix replay.
        if name.endswith("/CVPR-becnhmark-multi/collect.py"):
            return original_time()
        frontend_event = name.endswith("/snapshot_runtime/qwen_frontend.py") and frame.f_code.co_name in (
            "_run", "_generate"
        )
        # The native coordinator records frontbrain replies using contracts.now_ms.
        # Key the observation by the event producer, not by a shared clock helper.
        if name.endswith("/gander_runtime/contracts.py") and frame.f_code.co_name == "now_ms":
            caller = frame.f_back
            if (caller.f_code.co_filename.endswith("/gander_runtime/task_tools_online.py")
                    and caller.f_code.co_name == "_record_realtime_context"):
                frame = caller
                frontend_event = True
            elif child and actors.released:
                return original_time() + actors.clock_offset
        causal_fast_sim = (
            name.endswith("/grl/fast_simulator.py")
            and frame.f_code.co_name == "_causal_observation_time"
        )
        if (
            not frontend_event
            and not causal_fast_sim
            and "/gander_sim/" not in name
            and not name.endswith(
                ("/coverage.py", "/collect.py", "/supervision.py", "/coordination.py")
            )
        ):
            return original_time()
        if frontend_event and legacy and not actors.released:
            saved = _legacy_frontend_time(frame, *legacy_events, positions)
            # Receipt times absent at the cut were never available to the parent
            # simulator. All requests and the actual decision are still compared.
            return original_time() if saved is None else saved
        key = site(frame)
        if not key:
            return original_time()
        n = positions.get(key, 0)
        positions[key] = n + 1
        if child and not actors.released:
            if n >= len(clocks.get(key, [])):
                raise ValueError(f"Simulator causal clock stream diverged at {key}, observation {n + 1}, captured {len(clocks.get(key, []))}")
            return clocks[key][n]
        now = original_time()
        if child:
            return now + actors.clock_offset
        if not actors.released:
            append(root / "clocks.jsonl", {"site": key, "value": now})
        return now

    actors.clock_offset = 0.0
    uuid.uuid4 = native_uuid
    time.time = simulation_time

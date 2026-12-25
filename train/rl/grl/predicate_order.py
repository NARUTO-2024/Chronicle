"""Deterministic causal ordering and framework matcher replay for sibling prefix cuts."""

import asyncio
import base64
import copy
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from .contracts import canonical_hash
from .io import append, read, rows, sha256_file


def has_public_reply(output):
    """Match QwenFrontend._generate's exact non-empty public message condition."""
    texts = [
        part.get("text", "")
        for message in (output or ())
        if isinstance(message, dict) and message.get("type") == "message"
        for part in message.get("content", [])
        if isinstance(part, dict) and part.get("type") == "output_text"
    ]
    return bool("\n".join(texts).strip())


def _parse_user_sim_calls(folder):
    """Parse multitask user_simulator-*.json requests when present."""
    files = sorted(folder.glob("user_simulator-*.json"))
    if not files:
        return None
    calls = []
    for index, path in enumerate(files):
        record = read(path)
        req = record.get("request") or {}
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            return None  # Single-task Responses API format, not multitask Chat format.
        last = messages[-1].get("content")
        if not isinstance(last, str):
            return None
        try:
            body = json.loads(last)
        except ValueError:
            return None
        phase = body.get("phase")
        if phase not in ("CLASSIFY", "SCORE", "DECIDE", "GENERATE"):
            return None
        inp = body.get("input") or {}
        new_pub = []
        if len(messages) >= 2 and isinstance(messages[-2].get("content"), str):
            try:
                prev = json.loads(messages[-2]["content"])
                if isinstance(prev, dict) and isinstance(prev.get("new_public_messages"), list):
                    new_pub = [m.get("id") for m in prev["new_public_messages"] if isinstance(m, dict)]
            except ValueError:
                pass
        action = None
        if record.get("status") == "complete" and record.get("payload"):
            try:
                msg = json.loads(base64.b64decode(record["payload"]).decode("utf-8"))
                content = json.loads(msg.get("content") or "{}")
                action = content.get("action")
            except (ValueError, KeyError, TypeError):
                pass
        calls.append(
            {
                "index": index,
                "status": record.get("status"),
                "phase": phase,
                "pub_rev": inp.get("public_revision"),
                "task_statuses": (inp.get("execution") or {}).get("task_statuses"),
                "new_pub": new_pub,
                "action": action,
            }
        )
    return calls


def _group_sim_iterations(calls, user_turns):
    """Group sequential multitask simulator calls into events.drive iterations."""
    iters = []
    i = 0
    n = len(calls)
    while i < n:
        assess_indices = []
        while i < n and calls[i]["phase"] in ("CLASSIFY", "SCORE"):
            assess_indices.append(calls[i]["index"])
            i += 1
        if i >= n:
            iters.append(
                {
                    "assess": assess_indices,
                    "decide": None,
                    "generate": None,
                    "pub_rev": None,
                    "task_statuses": None,
                    "outcome": "assess_only",
                    "turn_id": None,
                }
            )
            break
        if calls[i]["phase"] != "DECIDE":
            raise ValueError(f"Unexpected simulator phase {calls[i]['phase']} at index {i}")
        dec = calls[i]
        i += 1
        gen = None
        if i < n and calls[i]["phase"] == "GENERATE":
            gen = calls[i]
            i += 1
            # Consume any retry GENERATE calls belonging to the same attempt loop.
            while i < n and calls[i]["phase"] == "GENERATE":
                gen = calls[i]
                i += 1
        iters.append(
            {
                "assess": assess_indices,
                "decide": dec["index"],
                "generate": gen["index"] if gen else None,
                "generate_all": [c["index"] for c in calls[dec["index"] + 1 : i]],
                "pub_rev": dec["pub_rev"],
                "task_statuses": dec["task_statuses"] or {},
                "action": dec["action"],
                "outcome": None,
                "turn_id": None,
            }
        )

    # Determine each iteration's outcome (wait, interrupted_decide, discarded_generate, delivered).
    turn_idx = 0
    for idx, it in enumerate(iters):
        if it["decide"] is None:
            continue
        if it["action"] != "speak":
            it["outcome"] = "wait"
            continue
        if it["generate"] is None:
            it["outcome"] = "interrupted_decide"
            continue
        # GENERATE ran. Did it deliver user_turns[turn_idx] or get discarded?
        if turn_idx >= len(user_turns):
            it["outcome"] = "discarded_generate"
            continue
        candidate_turn = user_turns[turn_idx]
        next_gen_start = next(
            (other["generate_all"][0] for other in iters[idx + 1 :] if other.get("generate_all")),
            len(calls),
        )
        later_new_pubs = [
            mid for c in calls[it["generate"] + 1 : next_gen_start] for mid in c["new_pub"]
        ]
        is_last_gen = all(other.get("generate") is None for other in iters[idx + 1 :])
        if candidate_turn in later_new_pubs or is_last_gen:
            it["outcome"] = "delivered"
            it["turn_id"] = candidate_turn
            turn_idx += 1
        else:
            it["outcome"] = "discarded_generate"
    if turn_idx != len(user_turns):
        raise ValueError(
            f"Simulator tape matched {turn_idx}/{len(user_turns)} user turns during legacy schedule reconstruction"
        )
    return iters


def _load_ledger_facts(folder):
    """Extract ordered context events, runs, tasks, worker events, and deliveries from ledger.sqlite."""
    ledger_path = (folder / "ledger.sqlite").resolve()
    with closing(sqlite3.connect(ledger_path.as_uri() + "?mode=ro", uri=True)) as db:
        ctx_user = []
        ctx_reply = []
        runs = []
        tasks = {}
        deliveries = {}
        for rowid, kind, eid, payload in db.execute(
            "SELECT rowid, kind, entity_id, payload FROM entities ORDER BY rowid"
        ):
            obj = json.loads(payload)
            if kind == "realtime_context":
                if obj.get("kind") == "audio_transcript":
                    ctx_user.append((obj["timestamp_ms"], obj["seq"], obj))
                elif obj.get("kind") == "frontbrain_reply":
                    ctx_reply.append((obj["timestamp_ms"], obj["seq"], obj))
            elif kind == "run":
                runs.append((obj.get("started_at_ms") or 0, rowid, obj))
            elif kind == "task":
                tasks[eid] = obj
            elif kind == "delivery":
                deliveries[eid] = obj
        worker_events = []
        for rowid, eid, payload in db.execute(
            "SELECT rowid, event_id, payload FROM worker_events ORDER BY rowid"
        ):
            obj = json.loads(payload)
            worker_events.append((obj.get("created_at_ms") or 0, rowid, eid, obj))
    ctx_user.sort(key=lambda x: x[1])
    ctx_reply.sort(key=lambda x: x[1])
    runs.sort(key=lambda x: (x[0], x[1]))
    worker_events.sort(key=lambda x: (x[0], x[1]))
    return {
        "ctx_user": ctx_user,
        "ctx_reply": ctx_reply,
        "runs": runs,
        "tasks": tasks,
        "deliveries": deliveries,
        "worker_events": worker_events,
    }


def _build_harness_events(cut, policy, facts):
    """Build time-ordered harness/frontend/backbrain events from policy.jsonl + ledger.sqlite."""
    cut_seq = cut["seq"]
    decisions = policy[:cut_seq]
    ctx_user = facts["ctx_user"]
    ctx_reply = facts["ctx_reply"]
    runs = facts["runs"]
    tasks = facts["tasks"]
    deliveries = facts["deliveries"]
    worker_events = facts["worker_events"]

    user_seqs = [i + 1 for i, d in enumerate(decisions) if d["input_event"]["source"] == "user"]
    reply_seqs = [
        i + 1
        for i, d in enumerate(decisions)
        if i + 1 < cut_seq and has_public_reply(d["candidate"]["output"])
    ]
    if len(user_seqs) != len(ctx_user):
        raise ValueError(f"Legacy cut user turn count mismatch: {len(user_seqs)} vs {len(ctx_user)}")
    if len(reply_seqs) != len(ctx_reply):
        raise ValueError(f"Legacy cut public reply count mismatch: {len(reply_seqs)} vs {len(ctx_reply)}")

    user_ts = {seq: ctx_user[idx][0] for idx, seq in enumerate(user_seqs)}
    reply_ts = {seq: ctx_reply[idx][0] for idx, seq in enumerate(reply_seqs)}

    # Match harness decisions (immediately following task tool calls) to newly started runs.
    run_idx = 0
    harness_run_for_seq = {}
    for seq in range(1, cut_seq + 1):
        d = decisions[seq - 1]
        if d["input_event"]["source"] == "harness":
            prev_calls = [
                p for p in decisions[seq - 2]["candidate"]["output"] if p.get("type") == "function_call"
            ]
            # Check if previous tool call created a task/run (task_start or task_send with ok receipt).
            started_runs = []
            for call in prev_calls:
                if call.get("name") in ("task_start", "task_send") and run_idx < len(runs):
                    started_runs.append(runs[run_idx][2])
                    run_idx += 1
            if started_runs:
                harness_run_for_seq[seq] = started_runs

    timeline = []
    order_tie = 0

    def add(ts, kind, key, meta=None):
        nonlocal order_tie
        order_tie += 1
        timeline.append((ts, order_tie, kind, key, meta or {}))

    last_start = 0
    last_end = 0
    for seq in range(1, cut_seq + 1):
        d = decisions[seq - 1]
        ie = d["input_event"]
        src = ie["source"]
        if src == "user":
            ts = user_ts[seq]
            turn_id = ie["input_id"]
            add(ts, "user_delivery", turn_id, {"seq": seq})
            add(ts + 1, "policy_enter", seq, {"source": "user", "turn_id": turn_id})
            last_start = ts + 1
        elif src == "harness":
            started = harness_run_for_seq.get(seq, [])
            run_ts = max((r.get("started_at_ms") or 0 for r in started), default=0)
            ts = max(last_start + 1, run_ts)
            add(
                ts,
                "policy_enter",
                seq,
                {"source": "harness", "started_tasks": [r["task_id"] for r in started]},
            )
            last_start = ts
        elif src == "backend":
            delivery_id = ie["input_id"].removeprefix("backend-")
            deliv = deliveries.get(delivery_id) or {}
            deliv_ts = deliv.get("created_at_ms") or 0
            ts = max(last_end + 1, deliv_ts + 1)
            add(ts, "delivery_claim", delivery_id, {"seq": seq})
            add(ts + 1, "policy_enter", seq, {"source": "backend", "delivery_id": delivery_id})
            last_start = ts + 1
        else:
            raise ValueError(f"Unsupported input source in policy.jsonl: {src}")

        if seq in reply_ts:
            r_ts = max(last_start + 1, reply_ts[seq])
            add(r_ts, "public_reply", seq)
            last_end = r_ts
        else:
            last_end = last_start

    for ts, _rowid, event_id, obj in worker_events:
        tid = obj.get("task_id")
        final_status = (tasks.get(tid) or {}).get("status", "completed")
        payload = obj.get("payload") or {}
        if isinstance(payload, dict) and payload.get("status"):
            final_status = payload["status"]
        add(ts, "worker_event", event_id, {"task_id": tid, "status": final_status})

    timeline.sort(key=lambda item: (item[0], item[1]))
    return timeline


def build_legacy_schedule(folder):
    """Reconstruct a complete deterministic causal schedule for cuts captured without causal_order.jsonl."""
    folder = Path(folder)
    cut = read(folder / "cut.json")
    policy = list(rows(folder / "policy.jsonl"))
    facts = _load_ledger_facts(folder)
    harness_events = _build_harness_events(cut, policy, facts)

    user_turns = [
        d["input_event"]["input_id"]
        for d in policy[: cut["seq"]]
        if d["input_event"]["source"] == "user"
    ]
    cut_turn = user_turns[-1] if user_turns else None

    sim_calls = _parse_user_sim_calls(folder)
    if sim_calls is None:
        # Single-task (or non-multitask) legacy cut: schedule harness events and user enqueues cleanly.
        schedule = []
        pending_accept = None
        for idx_h, (_ts, _tie, kind, key, _meta) in enumerate(harness_events):
            if pending_accept is not None and kind in ("user_delivery", "public_reply"):
                schedule.append(("sim_user_accepted", pending_accept))
                pending_accept = None
            if kind == "user_delivery":
                schedule.append(("sim_enqueue", key))
            schedule.append((kind, key))
            if kind == "user_delivery" and key != cut_turn:
                pending_accept = key
            elif kind == "policy_enter" and pending_accept is not None:
                # Emit acceptance after user's decision (and any immediate harness follow-up).
                nxt_is_harness = (
                    idx_h + 1 < len(harness_events)
                    and harness_events[idx_h + 1][2] == "policy_enter"
                    and harness_events[idx_h + 1][4].get("source") == "harness"
                )
                if not nxt_is_harness:
                    schedule.append(("sim_user_accepted", pending_accept))
                    pending_accept = None
        if pending_accept is not None:
            schedule.append(("sim_user_accepted", pending_accept))
        return schedule

    # Multitask legacy cut: interleave simulator iterations with harness events by exact (pub_rev, task_statuses).
    sim_iters = _group_sim_iterations(sim_calls, user_turns)
    public_dialogue = cut.get("simulator", {}).get("public_dialogue.jsonl") or []
    replies_before_turn = {}
    seen_assistant = 0
    for msg in public_dialogue:
        role = msg.get("role")
        if role == "assistant":
            seen_assistant += 1
        elif role == "user" and msg.get("id"):
            replies_before_turn[msg["id"]] = seen_assistant

    schedule = []
    pub_count = 0
    emitted_replies = 0
    task_statuses = {}
    enqueued_turns = set()
    bound_turns = []
    accepted_turns = set()
    h_idx = 0
    s_idx = 0
    pending_return = None

    def flush_ready_accepted(*, before_next_reply=False, target_pub=None):
        nonlocal pub_count
        progressed = False
        for t in bound_turns:
            if t == cut_turn or t in accepted_turns:
                continue
            req_replies = replies_before_turn.get(t, 0)
            if emitted_replies < req_replies:
                continue
            if before_next_reply:
                if emitted_replies == req_replies:
                    schedule.append(("sim_user_accepted", t))
                    accepted_turns.add(t)
                    pub_count += 1
                    progressed = True
            elif target_pub is not None and pub_count < target_pub:
                schedule.append(("sim_user_accepted", t))
                accepted_turns.add(t)
                pub_count += 1
                progressed = True
        return progressed

    def emit_harness_step():
        nonlocal h_idx, pub_count, emitted_replies
        if h_idx >= len(harness_events):
            raise ValueError(
                f"Legacy schedule exhausted harness events while waiting for simulator iteration {s_idx}"
            )
        _ts, _tie, kind, key, meta = harness_events[h_idx]
        if kind == "public_reply":
            flush_ready_accepted(before_next_reply=True)
        h_idx += 1
        schedule.append((kind, key))
        if kind == "user_delivery":
            bound_turns.append(key)
        elif kind == "policy_enter":
            for tid in meta.get("started_tasks", ()):
                task_statuses[tid] = "running"
        elif kind == "public_reply":
            emitted_replies += 1
            pub_count += 1
        elif kind == "worker_event":
            tid = meta.get("task_id")
            if tid:
                task_statuses[tid] = meta.get("status", "completed")

    def drain_preceding_backend_claims_for(turn_id):
        """Preserve frontend._queue FIFO order when a backend delivery is popped before turn_id."""
        nonlocal h_idx
        delivery_pos = None
        for idx_h in range(h_idx, len(harness_events)):
            if harness_events[idx_h][2] == "user_delivery" and harness_events[idx_h][3] == turn_id:
                delivery_pos = idx_h
                break
        if delivery_pos is None:
            return
        last_claim_end = None
        for idx_h in range(h_idx, delivery_pos):
            kind, _key, meta = harness_events[idx_h][2], harness_events[idx_h][3], harness_events[idx_h][4]
            if kind == "delivery_claim":
                end = idx_h
                if (
                    idx_h + 1 < delivery_pos
                    and harness_events[idx_h + 1][2] == "policy_enter"
                    and harness_events[idx_h + 1][4].get("source") == "backend"
                ):
                    end = idx_h + 1
                last_claim_end = end
        if last_claim_end is None:
            return
        # Only drain if every event up to last_claim_end leaves (pub_count, task_statuses) unchanged.
        for idx_h in range(h_idx, last_claim_end + 1):
            kind, meta = harness_events[idx_h][2], harness_events[idx_h][4]
            if kind not in ("delivery_claim", "policy_enter") or meta.get("started_tasks"):
                return
        while h_idx <= last_claim_end:
            emit_harness_step()

    guard = 0
    while h_idx < len(harness_events) or s_idx < len(sim_iters) or pending_return is not None:
        guard += 1
        if guard > 10000:
            raise ValueError("Legacy schedule reconstruction exceeded iteration bound")

        if s_idx < len(sim_iters):
            nxt = sim_iters[s_idx]
            req_pub = nxt["pub_rev"]
            req_tasks = nxt["task_statuses"]

            if pending_return is not None:
                if req_pub is not None and task_statuses == req_tasks:
                    flush_ready_accepted(target_pub=req_pub)
                if req_pub is None or (pub_count == req_pub and task_statuses == req_tasks):
                    schedule.append(pending_return)
                    pending_return = None
                    continue
                emit_harness_step()
                continue

            if req_pub is not None and task_statuses == req_tasks:
                flush_ready_accepted(target_pub=req_pub)
            if req_pub is None or (pub_count == req_pub and task_statuses == req_tasks):
                if nxt["outcome"] == "delivered" and nxt["turn_id"]:
                    drain_preceding_backend_claims_for(nxt["turn_id"])
                for idx in nxt["assess"]:
                    schedule.append(("sim_call", idx))
                if nxt["decide"] is not None:
                    schedule.append(("sim_call", nxt["decide"]))
                    if nxt["outcome"] == "interrupted_decide":
                        pending_return = ("sim_decide_return", nxt["decide"])
                    else:
                        schedule.append(("sim_decide_return", nxt["decide"]))
                        if nxt["generate"] is not None:
                            for g_idx in nxt["generate_all"]:
                                schedule.append(("sim_call", g_idx))
                            if nxt["outcome"] == "discarded_generate":
                                pending_return = ("sim_generate_return", nxt["generate"])
                            elif nxt["outcome"] == "delivered":
                                schedule.append(("sim_generate_return", nxt["generate"]))
                                schedule.append(("sim_enqueue", nxt["turn_id"]))
                                enqueued_turns.add(nxt["turn_id"])
                s_idx += 1
                continue
        elif pending_return is not None:
            # No further simulator iterations; emit pending return once any state change has happened.
            if h_idx < len(harness_events):
                emit_harness_step()
                continue
            schedule.append(pending_return)
            pending_return = None
            continue

        # Need harness progress before the next simulator iteration can run.
        if h_idx < len(harness_events):
            _ts, _tie, kind, key, _meta = harness_events[h_idx]
            if kind == "user_delivery" and key not in enqueued_turns:
                raise ValueError(
                    f"Harness expects user_delivery {key} before simulator enqueued it "
                    f"(state pub={pub_count}, tasks={task_statuses}, next_sim={sim_iters[s_idx] if s_idx < len(sim_iters) else None})"
                )
            emit_harness_step()
        else:
            raise ValueError(
                f"Unmatched simulator state at iter {s_idx}: current=({pub_count}, {task_statuses}), "
                f"expected=({sim_iters[s_idx]['pub_rev']}, {sim_iters[s_idx]['task_statuses']})"
            )

    return schedule


class OrderCoordinator:
    """Record parent causal order and enforce exact deterministic interleaving on child prefix replay."""

    def __init__(self, folder, *, child, timeout=180.0):
        self.folder = Path(folder)
        self.child = bool(child)
        self.timeout = float(timeout)
        self.frozen = False
        self.active = False
        self.schedule = []
        self.index = 0
        self.recorded_kinds = set()
        self._changed = asyncio.Event()
        self._path = self.folder / "causal_order.jsonl"
        if self.child:
            if self._path.is_file():
                self.schedule = [(row["kind"], row["key"]) for row in rows(self._path)]
            else:
                self.schedule = build_legacy_schedule(self.folder)
            self.recorded_kinds = {kind for kind, _ in self.schedule}
            self.active = bool(self.schedule)

    def _notify(self):
        ev = self._changed
        self._changed = asyncio.Event()
        ev.set()

    def freeze(self):
        self.frozen = True

    def release(self):
        self.active = False
        self._notify()

    def has_kind(self, kind):
        return kind in self.recorded_kinds

    def record(self, kind, key):
        if self.child or self.frozen:
            return
        append(self._path, {"kind": kind, "key": key})

    def is_next_claim(self, delivery_id=None):
        if not self.active:
            return True
        if self.index >= len(self.schedule):
            return False
        kind, key = self.schedule[self.index]
        if kind != "delivery_claim":
            return False
        return delivery_id is None or key == delivery_id

    async def wait(self, kind, key, *, hold_if_unscheduled=False):
        if not self.active:
            return
        target = (kind, key)
        if not hold_if_unscheduled and target not in self.schedule[self.index :]:
            expected = self.schedule[self.index] if self.index < len(self.schedule) else None
            raise ValueError(
                f"Causal replay order diverged: unexpected {target} at step {self.index}, expected {expected}"
            )
        while self.active:
            if self.index < len(self.schedule) and self.schedule[self.index] == target:
                return
            ev = self._changed
            try:
                await asyncio.wait_for(ev.wait(), timeout=self.timeout)
            except TimeoutError as exc:
                expected = self.schedule[self.index] if self.index < len(self.schedule) else None
                raise TimeoutError(
                    f"Causal replay stalled waiting for {target} at step {self.index}; next expected is {expected}"
                ) from exc

    def advance(self, kind, key):
        if not self.active:
            return
        if self.index < len(self.schedule) and self.schedule[self.index] == (kind, key):
            self.index += 1
            self._notify()

    def is_next(self, kind, key):
        return self.active and self.index < len(self.schedule) and self.schedule[self.index] == (kind, key)

    async def wait_until_drained(self, *, timeout=None):
        limit = self.timeout if timeout is None else float(timeout)
        while self.active and self.index < len(self.schedule):
            ev = self._changed
            try:
                await asyncio.wait_for(ev.wait(), timeout=limit)
            except TimeoutError as exc:
                expected = self.schedule[self.index] if self.index < len(self.schedule) else None
                raise TimeoutError(
                    f"Causal replay stalled before cut at step {self.index}; next expected is {expected}"
                ) from exc

    async def step(self, kind, key, *, hold_if_unscheduled=False):
        if not self.child:
            self.record(kind, key)
            return
        if not self.active:
            return
        await self.wait(kind, key, hold_if_unscheduled=hold_if_unscheduled)
        self.advance(kind, key)


class FrameworkMatcherTape:
    """Deterministic prefix replay for multitask framework_matcher (eligible / verify) calls."""

    def __init__(self, folder, *, child):
        self.folder = Path(folder)
        self.child = bool(child)
        self.frozen = False
        self._tape_path = self.folder / "framework_matcher.jsonl"
        self._tape = list(rows(self._tape_path)) if (self.child and self._tape_path.is_file()) else None
        self._tape_index = 0
        self._legacy_eligible = None
        self._legacy_verify = None
        self._eligible_index = 0
        self._verify_index = 0
        if self.child and self._tape is None:
            self._load_legacy_evidence()

    def _load_legacy_evidence(self):
        evidence = self.folder / "replay_evidence"
        source = evidence / "SOURCE.json"
        if not source.is_file():
            return
        manifest = read(source)
        hashes = manifest.get("sha256") or {}
        for rel in ("multitask/node_matching.jsonl", "multitask/generation_verification.jsonl"):
            path = evidence / rel
            if not path.is_file() or sha256_file(path) != hashes.get(rel):
                raise ValueError(f"Pinned replay evidence missing or hash mismatch: {rel}")
        self._legacy_eligible = list(rows(evidence / "multitask/node_matching.jsonl"))
        self._legacy_verify = [
            row
            for row in rows(evidence / "multitask/generation_verification.jsonl")
            if not row.get("deferred") and "attachments" in row
        ]

    def record(self, messages, response):
        if self.child or self.frozen:
            return
        append(
            self._tape_path,
            {"request_hash": canonical_hash(messages), "response": response},
        )

    def replay(self, messages):
        if not self.child:
            return None
        if self._tape is not None:
            if self._tape_index >= len(self._tape):
                raise ValueError("Framework matcher tape exhausted before cut")
            entry = self._tape[self._tape_index]
            if entry["request_hash"] != canonical_hash(messages):
                raise ValueError(f"Framework matcher request differs at index {self._tape_index}")
            self._tape_index += 1
            return entry["response"]
        if self._legacy_eligible is None or self._legacy_verify is None:
            return None
        if not messages or len(messages) < 2:
            return None
        system_text = messages[0].get("content") or ""
        try:
            packet = json.loads(messages[1].get("content") or "{}")
        except ValueError:
            return None
        if "eligible_ids" in system_text and "candidates" in packet and "public_history" in packet:
            if self._eligible_index >= len(self._legacy_eligible):
                raise ValueError("Legacy node_matching replay evidence exhausted before cut")
            row = self._legacy_eligible[self._eligible_index]
            expected_count = row.get("public_message_count")
            actual_count = len(packet["public_history"])
            if expected_count != actual_count:
                raise ValueError(
                    f"Legacy node_matching mismatch at index {self._eligible_index}: "
                    f"expected public_message_count={expected_count}, got {actual_count}"
                )
            self._eligible_index += 1
            return {"role": "assistant", "content": json.dumps(row["result"], ensure_ascii=False)}
        if "candidate" in packet and "current_rule" in packet:
            if self._verify_index >= len(self._legacy_verify):
                raise ValueError("Legacy generation_verification replay evidence exhausted before cut")
            row = self._legacy_verify[self._verify_index]
            if row.get("utterance") != packet.get("candidate"):
                raise ValueError(
                    f"Legacy generation_verification utterance mismatch at index {self._verify_index}"
                )
            self._verify_index += 1
            return {"role": "assistant", "content": json.dumps(row["check"], ensure_ascii=False)}
        return None


_ADAPTER_EVENT_ID = re.compile(r"^adapter-(\d+)$")


class SingleE2ETape:
    """Deterministic prefix replay for single-task e2e_v6 Runner/Adapter/Experience boundaries."""

    def __init__(self, folder, *, child, order=None, timeout=180.0):
        self.folder = Path(folder)
        self.child = bool(child)
        self.order = order
        self.timeout = float(timeout)
        self.frozen = False
        self.released = False
        self._path = self.folder / "e2e_events.jsonl"
        self._tape = list(rows(self._path)) if (self.child and self._path.is_file()) else None
        self._index = 0
        self._changed = asyncio.Event()
        self.active = bool(self.child and self._tape is not None)
        self.last_replayed_serial = 0
        self.last_replayed_execution_status = None
        self._prepared_drain = None
        self._prepared_exp_view = None

    def _notify(self):
        ev = self._changed
        self._changed = asyncio.Event()
        ev.set()

    def freeze(self):
        self.frozen = True

    def release(self):
        self.released = True
        self.active = False
        self._prepared_drain = None
        self._prepared_exp_view = None
        self._notify()

    @property
    def recording(self):
        return not self.child and not self.frozen and not self.released

    @property
    def exhausted(self):
        return self.active and self._index >= len(self._tape)

    def record(self, op, **fields):
        if not self.recording:
            return None
        idx = self._index
        self._index += 1
        append(self._path, {"idx": idx, "op": op, **fields})
        if self.order is not None:
            self.order.record("e2e_step", idx)
        return idx

    def peek(self):
        if not self.active or self._index >= len(self._tape):
            return None
        return self._index, self._tape[self._index]

    def observe_replayed_event(self, event):
        match = _ADAPTER_EVENT_ID.fullmatch(str(event.get("event_id", "")))
        if match:
            self.last_replayed_serial = max(self.last_replayed_serial, int(match.group(1)))
        if event.get("type") == "execution_status" and isinstance(event.get("status"), dict):
            self.last_replayed_execution_status = copy.deepcopy(event["status"])

    def advance(self, idx):
        if not self.active:
            return
        if self._index != idx:
            raise ValueError(f"Single-task E2E replay cursor diverged: advancing {idx}, at {self._index}")
        self._index += 1
        if self.order is not None and self.order.active and self.order.has_kind("e2e_step"):
            self.order.advance("e2e_step", idx)
        self._notify()

    async def wait_order(self, idx):
        if not self.active or self.released:
            return
        if self.order is not None and self.order.active and self.order.has_kind("e2e_step"):
            await self.order.wait("e2e_step", idx)

    async def wait_released(self, *, timeout=None):
        if self.released or not self.child:
            return
        ev = self._changed
        if timeout is None:
            await ev.wait()
        else:
            try:
                await asyncio.wait_for(ev.wait(), timeout=timeout)
            except TimeoutError:
                return

    async def wait_until_drained(self, *, timeout=None):
        limit = self.timeout if timeout is None else float(timeout)
        while self.active and self._index < len(self._tape):
            ev = self._changed
            try:
                await asyncio.wait_for(ev.wait(), timeout=limit)
            except TimeoutError as exc:
                nxt = self._tape[self._index] if self._index < len(self._tape) else None
                raise TimeoutError(
                    f"Single-task E2E replay stalled at step {self._index}/{len(self._tape)}: {nxt and nxt.get('op')}"
                ) from exc

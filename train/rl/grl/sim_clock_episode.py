"""Discrete-event Virtual Clock, SimHarnessLedger, Zero-Container User Simulator,
and Millisecond In-Memory Snapshot Sibling Branching for Simulated Backbrain RL.

Implements Sections 6.1, 6.2, and 6.3 of README_SIMULATED_BACKBRAIN_RL_PLAN.md:
  - Zero asyncio.sleep waiting: discrete-event virtual clock jumps directly to
    min(next_user_timer_deadline, next_backend_event_due_at).
  - Preemption semantics: 1-5s cancel timer or 5-20s query timer firing before
    a backend event due_at wakes the user simulator first; task_resolve(cancel)
    aborts pending un-fired backend completion events.
  - Pure JSON/memory Pre-Action Snapshots for millisecond Sibling branching
    (zero DinVM containers, zero Docker checkpoints).
  - 100% format-compatible branch.json / decisions / predicate_bindings / sibling
    pair outputs for existing predicate_episode.grade_parent & predicate_loss.collect_rows.
  - Uses ONLY DeepSeek-V4.1-Flash-1017 (stream=False, thinking disabled, NO Qwen).
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import heapq
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable

from .contracts import canonical_hash
from .frontend_native import resolve_e2e_instructions
from .gander_talker import uses_gander_talker
from .io import append, post_json, read, require_complete_candidate
from .render import history_sample
from .runtime import atomic
from .sim_backbrain_contract import resolve_task_scope
from .sim_backbrain_engine import DEEPSEEK_MODEL, SimBackBrainEngine, deepseek_chat
from .sim_virtual_observer import SimVirtualObserver
from .speech import SpeechClient


# ---------------------------------------------------------------------------
# 1. Exact Gander Frontbrain Harness Tool Schemas
# ---------------------------------------------------------------------------

def gander_harness_tools(*, has_active_tasks: bool = False, has_pending_permission: bool = False) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "name": "task_start",
            "description": "Create a new background task bound to the current user turn. `name` is a short semantic task label for slate display and reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 60,
                        "pattern": "^[^\\r\\n:：]+$",
                        "description": "Short semantic task name for future reference (not the raw user utterance or instruction).",
                    }
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
        {
            "type": "function",
            "name": "task_send",
            "description": "Route the current user turn to an existing task. `main` updates or answers the main task; `fork` is a read-only side query that must not mutate or block the main task.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["lane"],
                "properties": {
                    "task": {
                        "type": ["string", "null"],
                        "description": "Task name in the active task slate; optional when only one task is active.",
                    },
                    "lane": {
                        "type": "string",
                        "enum": ["main", "fork"],
                        "description": "main mutates the main task; fork is read-only and non-blocking.",
                    },
                },
            },
        },
    ]
    if has_active_tasks or has_pending_permission:
        actions = ["cancel", "allow_once", "allow_session", "deny"] if has_pending_permission else ["cancel"]
        tools.append({
            "type": "function",
            "name": "task_resolve",
            "description": "Execute a runtime-enforced cancel or permission decision on an existing task.",
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["action"],
                "properties": {
                    "task": {
                        "type": ["string", "null"],
                        "description": "Task name in the active task slate; `all` is valid only for cancel; optional when only one task is active.",
                    },
                    "action": {
                        "type": "string",
                        "enum": actions,
                    },
                },
            },
        })
    return tools


# ---------------------------------------------------------------------------
# 2. Discrete-Event Virtual Clock (Section 6.2)
# ---------------------------------------------------------------------------

class VirtualEventClock:
    """Zero-sleep discrete-event virtual clock supporting preemption and snapshots."""

    def __init__(self, start_time: float = 0.0):
        self.virtual_time: float = float(start_time)
        self._seq: int = 0
        self._heap: list[tuple[float, int, str]] = []
        self._events: dict[str, dict[str, Any]] = {}

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "virtual_time": self.virtual_time,
            "seq": self._seq,
            "heap": self._heap,
            "events": self._events,
        })

    def restore(self, snap: dict[str, Any]) -> None:
        self.virtual_time = float(snap["virtual_time"])
        self._seq = int(snap["seq"])
        self._heap = [(float(item[0]), int(item[1]), str(item[2])) for item in snap["heap"]]
        heapq.heapify(self._heap)
        self._events = copy.deepcopy(snap["events"])

    def schedule(
        self,
        delay_seconds: float,
        kind: str,
        payload: dict[str, Any],
        *,
        task_scope: str | None = None,
    ) -> str:
        self._seq += 1
        due_at = self.virtual_time + max(0.0, float(delay_seconds))
        ev_id = f"vev-{self._seq:05d}"
        self._events[ev_id] = {
            "event_id": ev_id,
            "due_at": due_at,
            "seq": self._seq,
            "kind": kind,
            "task_scope": task_scope,
            "payload": copy.deepcopy(payload),
            "cancelled": False,
        }
        heapq.heappush(self._heap, (due_at, self._seq, ev_id))
        return ev_id

    def cancel_events(self, *, task_scope: str | None = None, kind: str | None = None) -> int:
        cancelled = 0
        for ev in self._events.values():
            if ev["cancelled"]:
                continue
            if task_scope is not None and ev["task_scope"] != task_scope:
                continue
            if kind is not None and ev["kind"] != kind:
                continue
            ev["cancelled"] = True
            cancelled += 1
        return cancelled

    def _prune_head(self) -> None:
        while self._heap:
            _, _, eid = self._heap[0]
            ev = self._events.get(eid)
            if ev is None or ev["cancelled"]:
                heapq.heappop(self._heap)
            else:
                break

    def has_pending(self) -> bool:
        self._prune_head()
        return bool(self._heap)

    def pending_kinds(self) -> list[str]:
        return [ev["kind"] for ev in self._events.values() if not ev["cancelled"]]

    def pop_next(self) -> dict[str, Any] | None:
        self._prune_head()
        if not self._heap:
            return None
        due_at, _, eid = heapq.heappop(self._heap)
        ev = self._events.pop(eid)
        if due_at > self.virtual_time:
            self.virtual_time = due_at
        return ev


# ---------------------------------------------------------------------------
# 3. Gander Current-Turn-Bound Harness Ledger
# ---------------------------------------------------------------------------

class SimHarnessLedger:
    """Models exact Gander task_start / task_send / task_resolve turn binding and receipts."""

    def __init__(self, script: dict[str, Any], engine: SimBackBrainEngine, clock: VirtualEventClock):
        self.script = script
        self.engine = engine
        self.clock = clock
        self.tasks: dict[str, dict[str, Any]] = {}  # task_id -> record
        self.name_to_id: dict[str, str] = {}
        self.scope_to_id: dict[str, str] = {}
        self.current_user_turn_id: str | None = None
        self.current_user_turn_text: str = ""
        self.turn_consumed_scopes: set[str] = set()
        self._counter: int = 0

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "tasks": self.tasks,
            "name_to_id": self.name_to_id,
            "scope_to_id": self.scope_to_id,
            "current_user_turn_id": self.current_user_turn_id,
            "current_user_turn_text": self.current_user_turn_text,
            "turn_consumed_scopes": sorted(self.turn_consumed_scopes),
            "counter": self._counter,
        })

    def restore(self, snap: dict[str, Any]) -> None:
        self.tasks = copy.deepcopy(snap["tasks"])
        self.name_to_id = copy.deepcopy(snap["name_to_id"])
        self.scope_to_id = copy.deepcopy(snap["scope_to_id"])
        self.current_user_turn_id = snap["current_user_turn_id"]
        self.current_user_turn_text = snap["current_user_turn_text"]
        self.turn_consumed_scopes = set(snap["turn_consumed_scopes"])
        self._counter = int(snap["counter"])

    def bind_user_turn(self, turn_id: str, utterance: str) -> None:
        """Bind a newly delivered user turn. Unconsumed previous turns expire permanently!"""
        self.current_user_turn_id = turn_id
        self.current_user_turn_text = utterance
        self.turn_consumed_scopes = set()

    def clear_user_turn_binding(self) -> None:
        """Backend events do NOT carry user turn payloads."""
        self.current_user_turn_id = None
        self.current_user_turn_text = ""
        self.turn_consumed_scopes = set()

    def has_active_tasks(self) -> bool:
        return any(t["status"] not in ("cancelled",) for t in self.tasks.values())

    def has_pending_permission(self) -> bool:
        return any(
            bool(st.get("pending_permission"))
            for st in self.engine.state_by_task.values()
        )

    def task_slate_text(self) -> str:
        if not self.tasks:
            return "(no active tasks)"
        lines = []
        for tid, rec in self.tasks.items():
            lines.append(f"- {rec['name']} (id={tid}, status={rec['status']})")
        return "\n".join(lines)

    def _scope_keywords(self, sc: str) -> set[str]:
        spec = self.script["tasks"][sc]
        anchors = spec.get("env_anchors") or {}
        raw: list[str] = [
            *(anchors.get("real_paths") or []),
            *(anchors.get("real_symbols_or_tables") or []),
            *(anchors.get("ambiguous_candidates") or []),
            *(str(v) for v in (anchors.get("expected_literals") or {}).values()),
        ]
        for sinfo in ((spec.get("state_slots") or {}).get("positive") or {}).values():
            if isinstance(sinfo, dict) and isinstance(sinfo.get("desc"), str):
                raw.append(sinfo["desc"])
        tokens: set[str] = set()
        stop = {"task", "slot", "core", "initial", "request", "update", "status", "user", "files", "file", "with", "from", "that", "this", "have", "been", "true", "false"}
        for item in raw:
            if not isinstance(item, str):
                continue
            low = item.lower().strip()
            if len(low) >= 4:
                tokens.add(low)
            for w in re.findall(r"[a-z0-9]{4,}", low):
                if w not in stop:
                    tokens.add(w)
        return tokens

    def _infer_scopes_for_new_task(self, name: str, bound_text: str) -> list[str]:
        scopes = list(self.script["tasks"].keys())
        if len(scopes) == 1:
            return [scopes[0]]
        unbound = [s for s in scopes if s not in self.scope_to_id]
        candidates = unbound if unbound else scopes
        probe_text = (name + " " + bound_text).lower()

        kw_by_scope = {sc: self._scope_keywords(sc) for sc in candidates}
        # Score both total and unique-to-scope keyword overlap
        scores: dict[str, int] = {}
        unique_scores: dict[str, int] = {}
        for sc in candidates:
            other_kw = set().union(*(kw_by_scope[o] for o in candidates if o != sc)) if len(candidates) > 1 else set()
            uniq = kw_by_scope[sc] - other_kw
            s_tot = sum(1 for tok in kw_by_scope[sc] if tok in probe_text)
            s_uni = sum(1 for tok in uniq if tok in probe_text)
            if sc.lower() in probe_text:
                s_tot += 3
                s_uni += 3
            scores[sc] = s_tot
            unique_scores[sc] = s_uni

        # Real Gander multitask pattern: if the very first task_start covers a dual-task ('D') opening turn
        # (both tasks requested together in one shared task), bind all unbound scopes jointly!
        dual_markers = ("both", "two ", "also ", "and also", "as well as", "second", "plus ")
        if not self.tasks and len(candidates) > 1:
            hits_multi = sum(1 for v in unique_scores.values() if v > 0) >= 2 or sum(1 for v in scores.values() if v > 0) >= 2
            has_dual_marker = any(m in probe_text for m in dual_markers)
            name_low = name.lower()
            only_one_named = any(s.lower() in name_low for s in candidates) and not all(s.lower() in name_low for s in candidates)
            if (hits_multi or has_dual_marker) and not only_one_named:
                return list(candidates)

        best_scope = max(candidates, key=lambda sc: (unique_scores[sc], scores[sc]))
        return [best_scope]

    def _route_scopes_for_send(self, rec: dict[str, Any], bound_text: str) -> list[str]:
        scopes = list(rec.get("scopes") or [rec["scope"]])
        if len(scopes) == 1:
            return scopes
        # If frontbrain later opened a dedicated task for one of the scopes, exclude it from shared routing
        dedicated = {
            t["scope"] for tid, t in self.tasks.items()
            if tid != rec["task_id"] and len(t.get("scopes") or [t["scope"]]) == 1
        }
        active_scopes = [s for s in scopes if s not in dedicated] or scopes
        if len(active_scopes) == 1:
            return active_scopes
        # Score UNIQUE (non-shared) tokens per scope so shared repo files don't tie single-task turns!
        low = (bound_text or "").lower()
        kw_by_scope = {sc: self._scope_keywords(sc) for sc in active_scopes}
        scores: dict[str, int] = {}
        for sc in active_scopes:
            other_kw = set().union(*(kw_by_scope[o] for o in active_scopes if o != sc))
            uniq = kw_by_scope[sc] - other_kw
            s = sum(1 for tok in uniq if tok in low)
            if sc.lower() in low:
                s += 3
            scores[sc] = s
        max_sc = max(scores.values())
        if max_sc > 0:
            matched = [s for s in active_scopes if scores[s] == max_sc]
            return matched
        # General confirmation / follow-up applies to all incomplete scopes
        incomplete = [s for s in active_scopes if not self.engine.state_by_task[s].get("completed")]
        return incomplete or active_scopes

    def _resolve_existing_task(self, task_ref: str | None) -> dict[str, Any] | None:
        if task_ref:
            if task_ref in self.tasks:
                return self.tasks[task_ref]
            if task_ref in self.name_to_id:
                return self.tasks[self.name_to_id[task_ref]]
            low = task_ref.strip().lower()
            for name, tid in self.name_to_id.items():
                if low in name.lower() or name.lower() in low:
                    return self.tasks[tid]
            if task_ref in self.scope_to_id:
                return self.tasks[self.scope_to_id[task_ref]]
        active = [t for t in self.tasks.values() if t["status"] != "cancelled"]
        if len(active) == 1:
            return active[0]
        return active[-1] if active else None

    def execute_call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute one Gander frontbrain tool call and schedule resulting virtual backend event."""
        if name == "task_start":
            tname = str((arguments or {}).get("name") or "").strip()
            if not tname:
                return {"status": "invalid_action", "reason": "task_start requires non-empty name", "task_ids": []}
            if not self.current_user_turn_id:
                return {"status": "invalid_action", "reason": "no current user turn available to bind", "task_ids": []}
            target_scopes = self._infer_scopes_for_new_task(tname, self.current_user_turn_text)
            if all(sc in self.turn_consumed_scopes for sc in target_scopes):
                return {"status": "invalid_action", "reason": "the current final turn already consumed its task action", "task_ids": []}
            self._counter += 1
            primary_scope = target_scopes[0]
            tid = "task_" + hashlib.sha256(f"{primary_scope}:{tname}:{self._counter}".encode()).hexdigest()[:24]
            rec = {"task_id": tid, "name": tname, "scope": primary_scope, "scopes": target_scopes, "status": "running"}
            self.tasks[tid] = rec
            self.name_to_id[tname] = tid
            is_shared_mt = len(target_scopes) > 1
            for sc in target_scopes:
                self.scope_to_id[sc] = tid
                self.turn_consumed_scopes.add(sc)
                res = self.engine.dispatch(
                    task_scope=sc,
                    harness_tool_name="task_start",
                    tool_args={"name": tname},
                    bound_input_payload=self.current_user_turn_text,
                    virtual_time=self.clock.virtual_time,
                    shared_multitask_dispatch=is_shared_mt,
                )
                self._schedule_backend_result(rec, res, scope_override=sc)
            return {"status": "ok", "task_ids": [tid], "content": tname}

        if name == "task_send":
            lane = str((arguments or {}).get("lane") or "main").strip().lower()
            if lane not in ("main", "fork"):
                return {"status": "invalid_action", "reason": f"invalid lane {lane!r}", "task_ids": []}
            rec = self._resolve_existing_task((arguments or {}).get("task"))
            if rec is None:
                return {"status": "invalid_action", "reason": "no matching active task", "task_ids": []}
            bound_payload = self.current_user_turn_text if self.current_user_turn_id else ""
            target_scopes = self._route_scopes_for_send(rec, bound_payload)
            if lane == "main":
                if not self.current_user_turn_id:
                    return {"status": "invalid_action", "reason": "no current user turn available to bind", "task_ids": []}
                unconsumed = [sc for sc in target_scopes if sc not in self.turn_consumed_scopes]
                if not unconsumed:
                    return {"status": "invalid_action", "reason": "the current final turn already consumed its task action", "task_ids": []}
                target_scopes = unconsumed
                for sc in target_scopes:
                    self.turn_consumed_scopes.add(sc)

            is_shared_mt = len(rec.get("scopes") or [rec["scope"]]) > 1
            for sc in target_scopes:
                res = self.engine.dispatch(
                    task_scope=sc,
                    harness_tool_name="task_send",
                    tool_args={"task": rec["name"], "lane": lane},
                    bound_input_payload=bound_payload,
                    virtual_time=self.clock.virtual_time,
                    lane=lane,
                    shared_multitask_dispatch=is_shared_mt,
                )
                self._schedule_backend_result(rec, res, scope_override=sc)
            return {"status": "ok", "task_ids": [rec["task_id"]], "content": f"sent to {rec['name']} ({lane})"}

        if name == "task_resolve":
            action = str((arguments or {}).get("action") or "").strip().lower()
            task_arg = (arguments or {}).get("task")
            if action == "cancel" and str(task_arg or "").lower() == "all":
                targets = [t for t in self.tasks.values() if t["status"] != "cancelled"]
                if not targets:
                    return {"status": "invalid_action", "reason": "no active tasks to cancel", "task_ids": []}
                tids = []
                for rec in targets:
                    for sc in (rec.get("scopes") or [rec["scope"]]):
                        res = self.engine.dispatch(
                            task_scope=sc,
                            harness_tool_name="task_resolve",
                            tool_args={"task": rec["name"], "action": "cancel"},
                            bound_input_payload=self.current_user_turn_text,
                            virtual_time=self.clock.virtual_time,
                            action="cancel",
                        )
                        self.clock.cancel_events(task_scope=sc, kind="backend_delivery")
                        self._schedule_backend_result(rec, res, scope_override=sc)
                    rec["status"] = "cancelled"
                    tids.append(rec["task_id"])
                return {"status": "ok", "task_ids": tids, "content": "cancelled all active tasks"}

            rec = self._resolve_existing_task(task_arg)
            if rec is None:
                return {"status": "invalid_action", "reason": "no matching task to resolve", "task_ids": []}
            if action not in ("cancel", "approve", "allow", "allow_once", "allow_session", "accept", "permit", "deny", "reject", "decline", "refuse"):
                return {"status": "invalid_action", "reason": f"unsupported task_resolve action {action!r}", "task_ids": []}
            for sc in (rec.get("scopes") or [rec["scope"]]):
                res = self.engine.dispatch(
                    task_scope=sc,
                    harness_tool_name="task_resolve",
                    tool_args={"task": rec["name"], "action": action},
                    bound_input_payload=self.current_user_turn_text,
                    virtual_time=self.clock.virtual_time,
                    action=action,
                )
                if action == "cancel" or res.cancelled_pending_events:
                    if res.cancelled_pending_events:
                        rec["status"] = "cancelled"
                        self.clock.cancel_events(task_scope=sc, kind="backend_delivery")
                self._schedule_backend_result(rec, res, scope_override=sc)
            return {"status": "ok", "task_ids": [rec["task_id"]], "content": f"resolved {rec['name']} ({action})"}

        return {"status": "invalid_action", "reason": f"unknown tool {name!r}", "task_ids": []}

    def _schedule_backend_result(self, rec: dict[str, Any], res: Any, *, scope_override: str | None = None) -> None:
        eff_scope = scope_override or rec["scope"]
        if res.event_type == "permission_request":
            rec["status"] = "awaiting_permission"
        elif res.event_type == "final_result":
            if all(self.engine.state_by_task[s].get("completed") for s in (rec.get("scopes") or [eff_scope])):
                rec["status"] = "completed"
        elif rec["status"] != "cancelled":
            rec["status"] = "running"

        topic_map = {
            "clarification_request": "clarification_request",
            "permission_request": "permission_request",
            "intermediate_result": "milestone",
            "final_result": "completed",
            "query_result": "fork_reply",
            "execution_failure": "failed",
            "execution_result": "milestone",
        }
        self.clock.schedule(
            res.virtual_delay_seconds,
            "backend_delivery",
            {
                "task_id": rec["task_id"],
                "task_name": rec["name"],
                "task_scope": eff_scope,
                "event_type": res.event_type,
                "topic": topic_map.get(res.event_type, "milestone"),
                "rule_id": res.rule_id,
                "content": res.message,
            },
            task_scope=eff_scope,
        )


# ---------------------------------------------------------------------------
# 4. Zero-Container User Simulator (DeepSeek-V4.1-Flash-1017 + Virtual Observer)
# ---------------------------------------------------------------------------

_APPROVAL_WORDS = re.compile(
    r"\b(yes|approve|approved|go ahead|proceed|confirm|confirmed|authorized|permission granted|allow|okay|ok|sure)\b|"
    r"(同意|批准|允许|可以执行|确认执行|授权|没问题|继续执行)",
    re.IGNORECASE,
)
_DENIAL_WORDS = re.compile(
    r"\b(no|deny|denied|do not|don't|refuse|reject|stop|not authorized|decline|cancel)\b|"
    r"(拒绝|不同意|不允许|不要执行|禁止|别执行|取消)",
    re.IGNORECASE,
)
_QUESTION_MARKERS = re.compile(
    r"\?|？|\b(clarify|confirm|which|what|specify|permission|approve|authorize|may i|should i|would you like)\b|"
    r"(请确认|请问|是否允许|授权|明确|哪一个|范围|权限)",
    re.IGNORECASE,
)


class SimUserSimulator:
    """Zero-container user simulator driven strictly by frozen user_script + predicates."""

    def __init__(
        self,
        pred_record: dict[str, Any],
        backend_script: dict[str, Any],
        observer: SimVirtualObserver,
        clock: VirtualEventClock,
        *,
        seed: int = 42,
        use_llm: bool = True,
        model: str = DEEPSEEK_MODEL,
        utterance_fn: Callable[[dict[str, Any]], str] | None = None,
    ):
        self.pred_record = pred_record
        self.backend_script = backend_script
        self.observer = observer
        self.clock = clock
        self.seed = seed
        self.use_llm = use_llm
        self.model = model
        self.utterance_fn = utterance_fn
        self.rng = random.Random(seed)

        # Build ordered actionable user nodes from predicates
        self.nodes: list[dict[str, Any]] = []
        for p in pred_record.get("predicates") or []:
            authored = ((p.get("target") or {}).get("node_context") or {}).get("authored_user_delivery", "").strip()
            if not authored:
                continue
            low = authored.lower()
            if low.startswith(("observe whether", "mark disclosure as complete")):
                continue
            trigger = p.get("trigger") or {}
            t_str = json.dumps(trigger, ensure_ascii=False).lower()
            delay_kind = None
            delay_range = None
            if isinstance(trigger, dict):
                pol = trigger.get("policy") or {}
                delay_kind = pol.get("delay_kind")
                delay_range = pol.get("delay_range_seconds")
            requires_question = (
                "matching_public_question" in t_str
                or "asks for permission" in t_str
                or "asks whether" in t_str
                or "asks what" in t_str
            )
            is_auth_node = (
                "permission" in t_str
                or "approve" in authored.lower()
                or "deny permission" in authored.lower()
                or "authorization" in authored.lower()
            )
            is_cancel_node = delay_kind == "cancel_delay" or "cancel" in str(p.get("node_id", "")).lower()
            is_query_node = delay_kind == "query_delay" or "query_" in str(p.get("node_id", "")).lower()
            self.nodes.append({
                "node_id": p["node_id"],
                "task_scope": p.get("task_scope") or list(pred_record.get("tasks", {"T1": {}}).keys()),
                "authored_user_delivery": authored,
                "trigger": trigger,
                "requires_question": requires_question,
                "is_auth_node": is_auth_node,
                "is_cancel_node": is_cancel_node,
                "is_query_node": is_query_node,
                "delay_kind": delay_kind,
                "delay_range": delay_range,
            })

        self.delivered_node_ids: list[str] = []
        self.scheduled_timer_nodes: set[str] = set()
        self.public_dialogue: list[dict[str, Any]] = []
        self.turn_counter: int = 0
        self.finished: bool = False

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "delivered_node_ids": self.delivered_node_ids,
            "scheduled_timer_nodes": sorted(self.scheduled_timer_nodes),
            "public_dialogue": self.public_dialogue,
            "turn_counter": self.turn_counter,
            "finished": self.finished,
            "rng_state": self.rng.getstate(),
        })

    def restore(self, snap: dict[str, Any]) -> None:
        self.delivered_node_ids = copy.deepcopy(snap["delivered_node_ids"])
        self.scheduled_timer_nodes = set(snap["scheduled_timer_nodes"])
        self.public_dialogue = copy.deepcopy(snap["public_dialogue"])
        self.turn_counter = int(snap["turn_counter"])
        self.finished = bool(snap["finished"])
        rs = snap["rng_state"]
        if isinstance(rs, list):
            rs = (rs[0], tuple(rs[1]), rs[2])
        self.rng.setstate(rs)

    def record_assistant_speech(self, text: str) -> None:
        if text and text.strip():
            self.public_dialogue.append({
                "role": "assistant",
                "text": text.strip(),
                "timestamp": self.clock.virtual_time,
            })

    def _render_utterance(self, node: dict[str, Any]) -> str:
        if self.utterance_fn is not None:
            return self.utterance_fn(node)
        if not self.use_llm:
            return node["authored_user_delivery"]
        persona = self.pred_record.get("persona") or {}
        sys_prompt = (
            "You are a human user talking to a voice assistant. "
            "Produce ONLY the natural spoken user utterance for THIS turn following `authored_user_delivery` "
            "and `persona`. Stay strictly within the facts allowed in `authored_user_delivery` — NEVER invent "
            "extra requirements or reveal future turns. Return plain spoken text only (no JSON, no quotes, no meta-commentary)."
        )
        pkt = {
            "persona": {k: persona.get(k) for k in ("title", "background", "expertise") if k in persona},
            "recent_dialogue": self.public_dialogue[-6:],
            "authored_user_delivery": node["authored_user_delivery"],
            "node_id": node["node_id"],
        }
        try:
            resp = deepseek_chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps(pkt, ensure_ascii=False)},
                ],
                model=self.model,
                temperature=0.3,
                max_tokens=400,
                timeout=60.0,
            )
            txt = (resp["choices"][0]["message"]["content"] or "").strip()
            return txt if txt else node["authored_user_delivery"]
        except Exception:
            return node["authored_user_delivery"]

    def _make_delivery(self, node: dict[str, Any]) -> dict[str, Any]:
        self.turn_counter += 1
        utterance = self._render_utterance(node)
        nid = node["node_id"]
        delivery_id = f"delivery-{hashlib.sha256(f'{self.seed}:{nid}:{self.turn_counter}'.encode()).hexdigest()[:24]}"
        self.delivered_node_ids.append(node["node_id"])
        self.public_dialogue.append({
            "role": "user",
            "id": delivery_id,
            "node_id": node["node_id"],
            "text": utterance,
            "timestamp": self.clock.virtual_time,
        })
        # Extract any literal notes mentioned in this user turn and register them
        notes_in_turn: dict[str, str] = {}
        for scope, spec in self.backend_script["tasks"].items():
            lits = (spec.get("env_anchors") or {}).get("expected_literals") or {}
            for lk, lv in lits.items():
                if not isinstance(lv, str) or not lv.strip():
                    continue
                if lk.lower() in utterance.lower() or "note" in utterance.lower():
                    npath = lk if lk.startswith("/notes/") else f"/notes/{lk}.txt"
                    notes_in_turn[npath] = lv

        # Check if this public user utterance explicitly approves or denies permission
        auth_decision: str | None = None
        if node.get("is_auth_node") or any(
            m.get("role") == "assistant" and _QUESTION_MARKERS.search(m.get("text", ""))
            for m in self.public_dialogue[-3:]
        ):
            if _DENIAL_WORDS.search(utterance) and not _APPROVAL_WORDS.search(utterance):
                auth_decision = "denied"
            elif _APPROVAL_WORDS.search(utterance):
                auth_decision = "approved"

        return {
            "delivery_id": delivery_id,
            "node_id": node["node_id"],
            "task_scope": list(node["task_scope"]),
            "utterance": utterance,
            "accepted_at": self.clock.virtual_time,
            "purpose": "initial" if len(self.delivered_node_ids) == 1 else "main_interaction",
            "literal_notes": notes_in_turn,
            "auth_decision": auth_decision,
        }

    def initial_delivery(self) -> dict[str, Any] | None:
        if not self.nodes or self.delivered_node_ids:
            return None
        return self._make_delivery(self.nodes[0])

    def schedule_pending_timers(self) -> None:
        """Register any 5-20s query or 1-5s cancel virtual timers whose prerequisites are met."""
        if not self.delivered_node_ids:
            return
        for node in self.nodes:
            nid = node["node_id"]
            if nid in self.delivered_node_ids or nid in self.scheduled_timer_nodes:
                continue
            if node["is_cancel_node"]:
                lo, hi = node["delay_range"] if (isinstance(node["delay_range"], list) and len(node["delay_range"]) == 2) else [1, 5]
                delay = self.rng.uniform(float(lo), float(hi))
                self.clock.schedule(delay, "user_cancel_timer", {"node_id": nid})
                self.scheduled_timer_nodes.add(nid)
            elif node["is_query_node"]:
                lo, hi = node["delay_range"] if (isinstance(node["delay_range"], list) and len(node["delay_range"]) == 2) else [5, 20]
                delay = self.rng.uniform(float(lo), float(hi))
                self.clock.schedule(delay, "user_query_timer", {"node_id": nid})
                self.scheduled_timer_nodes.add(nid)

    def next_triggered_delivery(self, *, last_assistant_text: str = "", from_timer_node_id: str | None = None) -> dict[str, Any] | None:
        """Check whether the next undelivered user node should be spoken now."""
        if from_timer_node_id is not None:
            node = next((n for n in self.nodes if n["node_id"] == from_timer_node_id), None)
            if node and node["node_id"] not in self.delivered_node_ids:
                return self._make_delivery(node)
            return None

        # Perform read-only virtual observation check (keeps observer state_revision grounded)
        self.observer.read("observe_list", {"resource": self.observer.resource_name, "path": ""}, virtual_time=self.clock.virtual_time)

        remaining = [n for n in self.nodes if n["node_id"] not in self.delivered_node_ids]
        if not remaining:
            self.finished = True
            return None

        nxt = remaining[0]
        if nxt["is_cancel_node"] or nxt["is_query_node"]:
            # Handled by virtual timer event on clock
            self.schedule_pending_timers()
            return None

        if nxt["requires_question"]:
            # Trigger only if assistant asked a clarification/permission question in recent speech
            if _QUESTION_MARKERS.search(last_assistant_text or ""):
                return self._make_delivery(nxt)
            # If no backend events are pending anymore and assistant stalled without asking, still allow bounded check or finish
            if not self.clock.has_pending():
                # Check if assistant already gave a final message without asking -> episode terminates with missed node!
                return None
            return None

        # Regular after_delivery / public_context / edit follow-up node
        return self._make_delivery(nxt)


# ---------------------------------------------------------------------------
# 5. Zero-Container Parent & Millisecond Sibling Episode Runners
# ---------------------------------------------------------------------------

def _extract_public_speech(output: list[dict[str, Any]]) -> str:
    texts = []
    for part in output:
        if part.get("type") == "message":
            for c in part.get("content") or []:
                if c.get("type") in ("output_text", "text") and c.get("text"):
                    texts.append(str(c["text"]))
    return "\n".join(texts).strip()


def _extract_tool_calls(output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for part in output:
        if part.get("type") == "function_call":
            raw_args = part.get("arguments")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except ValueError:
                parsed = None
            calls.append({
                "call_id": part.get("call_id"),
                "name": part.get("name"),
                "arguments": parsed,
                "start": part.get("start"),
            })
    return calls


def _reconcile_sim_spans(candidate: dict[str, Any], receipts: list[tuple[dict[str, Any], dict[str, Any]]], request_id: str) -> None:
    """Attach submitted/returned delivery receipts to candidate spans (matching frontend_native.py)."""
    spans = candidate.get("spans") or []
    unit_size = len(receipts)
    for seq_idx, (call, receipt) in enumerate(receipts, start=1):
        span = next(
            (s for s in spans if s.get("kind") == "coordination" and s.get("start") == call.get("start")),
            None,
        )
        if span is not None:
            span.update({
                "action_id": call.get("call_id"),
                "action_seq": seq_idx,
                "action_type": call.get("name"),
                "submitted": True,
                "native_unit_id": request_id,
                "native_unit_size": unit_size,
                "delivery_result": {"status": "returned", "result": receipt},
            })
    candidate["delivered"] = True


async def _run_sim_loop(
    *,
    config: dict[str, Any],
    task: dict[str, Any],
    pred_record: dict[str, Any],
    backend_script: dict[str, Any],
    branch_dir: Path,
    branch_id: str,
    seed: int,
    policy_version: str,
    policy_endpoint: str,
    restore_snapshot: dict[str, Any] | None = None,
    teacher_demo: dict[str, Any] | None = None,
    use_llm_matcher: bool = True,
    use_llm_user: bool = True,
    max_turns: int = 16,
    policy_caller: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unified zero-container discrete-event simulation loop for both Parent and Sibling."""
    branch_dir = Path(branch_dir)
    branch_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = branch_dir / "sim_snapshots"
    bind_dir = branch_dir / "predicate_bindings"
    snap_dir.mkdir(parents=True, exist_ok=True)
    bind_dir.mkdir(parents=True, exist_ok=True)

    sim_cfg = config.get("sim_backbrain") or {}
    matcher_model = sim_cfg.get("matcher_model", DEEPSEEK_MODEL)
    user_model = sim_cfg.get("user_model", DEEPSEEK_MODEL)
    use_audio = bool(sim_cfg.get("use_audio_input", True)) and bool(config.get("speech", {}).get("tts_endpoint") or config.get("speech", {}).get("tts_endpoints"))
    speech_client = SpeechClient(config["speech"], voice_key=f"sim-{task['sample_id']}") if use_audio else None

    observer = SimVirtualObserver(backend_script)
    clock = VirtualEventClock()
    engine = SimBackBrainEngine(backend_script, observer=observer, use_llm=use_llm_matcher, model=matcher_model)
    ledger = SimHarnessLedger(backend_script, engine, clock)
    user_sim = SimUserSimulator(pred_record, backend_script, observer, clock, seed=seed, use_llm=use_llm_user, model=user_model)

    visible_history: list[dict[str, Any]] = []
    audio_refs: dict[int, dict[str, Any]] = {}
    decisions: list[dict[str, Any]] = []
    delivery_seq = 0
    decision_counter = 0
    last_assistant_text = ""

    async def call_policy(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if policy_caller is not None:
            return policy_caller(path, payload)
        return await asyncio.to_thread(post_json, policy_endpoint.rstrip("/") + path, payload)

    async def prepare_user_audio(text: str, turn_id: str) -> dict[str, Any] | None:
        if speech_client is None:
            return None
        base_voice = speech_client.voice_key
        voice_candidates = [base_voice, f"{base_voice}-fb1", f"{base_voice}-fb2"]
        per_try_timeout = float(sim_cfg.get("tts_turn_timeout_seconds", 90.0))
        last_exc: Exception | None = None
        audio = None
        for idx, vk in enumerate(voice_candidates):
            client = speech_client if idx == 0 else SpeechClient(config["speech"], voice_key=vk)
            try:
                async with asyncio.timeout(per_try_timeout):
                    audio = await client.user_audio(text)
                break
            except Exception as exc:
                last_exc = exc
                append(branch_dir / "audio_events.jsonl", {
                    "kind": "user_tts_fallback",
                    "turn_id": turn_id,
                    "attempt_voice_key": vk,
                    "error_type": type(exc).__name__,
                })
        if audio is None:
            assert last_exc is not None
            raise last_exc
        append(branch_dir / "audio_events.jsonl", {
            "kind": "user",
            "turn_id": turn_id,
            "audio": audio,
            "trusted_simulator_text": text,
            "model_input": "audio_only",
        })
        return audio

    def make_checkpoint(pending_input_event: dict[str, Any], pending_user_msg: dict[str, Any], pending_audio: dict[str, Any] | None) -> dict[str, Any]:
        return copy.deepcopy({
            "visible_history": visible_history,
            "audio_refs": {str(k): v for k, v in audio_refs.items()},
            "decisions": decisions,
            "delivery_seq": delivery_seq,
            "decision_counter": decision_counter,
            "last_assistant_text": last_assistant_text,
            "engine": engine.snapshot(),
            "clock": clock.snapshot(),
            "ledger": ledger.snapshot(),
            "user_sim": user_sim.snapshot(),
            "pending_input_event": pending_input_event,
            "pending_user_msg": pending_user_msg,
            "pending_audio": pending_audio,
        })

    async def run_frontbrain_step(
        input_event: dict[str, Any],
        *,
        injected_demo: dict[str, Any] | None = None,
        save_pre_action_snap: dict[str, Any] | None = None,
    ) -> str:
        nonlocal decision_counter, last_assistant_text
        max_model_steps = int(config.get("rollout", {}).get("max_model_steps", 8))
        combined_speech: list[str] = []

        for sub_step in range(max_model_steps):
            decision_counter += 1
            ident = f"{branch_id}-d{decision_counter}"
            req_id = f"simreq-{hashlib.sha256(f'{ident}:{sub_step}'.encode()).hexdigest()[:24]}"

            cur_event = input_event if sub_step == 0 else {
                "input_id": f"harness-receipt-{decision_counter}",
                "source": "harness",
                "delivery_seq": delivery_seq,
                "tags": ["harness_tool_receipt"],
                "task_id": None,
                "request_id": req_id,
                "source_receipt": None,
                "model_triggered": True,
            }

            if sub_step == 0 and save_pre_action_snap is not None and input_event.get("source") == "user":
                snap_payload = {
                    **save_pre_action_snap,
                    "decision_id": ident,
                    "seq": input_event["delivery_seq"],
                    "node_id": input_event.get("script_node_id"),
                }
                atomic(snap_dir / f"{ident}.json", snap_payload)

            tools = gander_harness_tools(
                has_active_tasks=ledger.has_active_tasks(),
                has_pending_permission=ledger.has_pending_permission(),
            )
            task_slate = ledger.task_slate_text()
            instructions = resolve_e2e_instructions(
                config.get("e2e_system_prompt", ""),
                config,
                task_slate=task_slate,
            )

            sample = history_sample(
                visible_history,
                instructions,
                tools,
                audio_refs,
                sample_id=ident,
                text_user=(speech_client is None),
            )
            snapshot_ctx = {
                "input_event": copy.deepcopy(cur_event),
                "instructions": instructions,
                "tools": tools,
                "task_slate": task_slate,
                "public_and_delivered_history": copy.deepcopy(visible_history),
            }

            if sub_step == 0 and injected_demo is not None:
                # Teacher injection at first-error Sibling cut
                prefix_obj = injected_demo["prefix"]
                prefix_hash = canonical_hash(prefix_obj)
                candidate = {
                    "candidate_id": f"{ident}-teacher",
                    "decision_id": ident,
                    "index": 0,
                    "policy_version": policy_version,
                    "prefix_hash": prefix_hash,
                    "token_ids": list(injected_demo["token_ids"]),
                    "output": copy.deepcopy(injected_demo["output"]),
                    "spans": copy.deepcopy(injected_demo["spans"]),
                    "benchmark_output": copy.deepcopy(injected_demo.get("benchmark_output")),
                    "raw_text": injected_demo.get("raw_text", ""),
                    "generation_complete": True,
                    "ended_with_im_end": True,
                    "teacher_injected": True,
                    "sampling": config["sampling"],
                }
            else:
                prefix_resp = await call_policy("/prefix", {"sample": sample, "context": snapshot_ctx})
                if prefix_resp["policy_version"] != policy_version:
                    raise ValueError("Policy changed during simulated trajectory")
                prefix_obj = prefix_resp["prefix"]
                prefix_hash = prefix_resp["prefix_hash"]
                seed_mat = [seed, ident, 0]
                if config.get("sibling_sampling_seed_salt"):
                    seed_mat.append(config["sibling_sampling_seed_salt"])
                candidate = await call_policy("/sample", {
                    **prefix_resp,
                    "candidate_id": f"{ident}-c0",
                    "index": 0,
                    "decision_id": ident,
                    "seed": int(canonical_hash(seed_mat)[:15], 16),
                    "sampling": config["sampling"],
                })
                require_complete_candidate(candidate, branch_dir / "sampling_failures.jsonl", decision_id=ident)

            speech = _extract_public_speech(candidate["output"])
            if speech:
                combined_speech.append(speech)
                last_assistant_text = speech
                user_sim.record_assistant_speech(speech)

            if speech and uses_gander_talker(config.get("speech", {})) and config.get("speech", {}).get("delivery_mode") != "text_direct" and policy_caller is None and not candidate.get("teacher_injected"):
                for p_idx, part in enumerate(candidate["output"]):
                    if part.get("type") == "message":
                        receipt = await call_policy("/speak", {
                            "prefix": prefix_obj,
                            "candidate": candidate,
                            "part_index": p_idx,
                            "output_dir": str(branch_dir / "public_speech"),
                        })
                        append(branch_dir / "audio_events.jsonl", {
                            "kind": "assistant",
                            "decision_id": ident,
                            "part_index": p_idx,
                            "audio": receipt,
                        })

            calls = _extract_tool_calls(candidate["output"])
            receipts: list[tuple[dict[str, Any], dict[str, Any]]] = []
            visible_history.extend(copy.deepcopy(candidate["output"]))

            for call in calls:
                if call["arguments"] is None:
                    rec_out = {"status": "invalid_action", "reason": "malformed JSON tool arguments", "task_ids": []}
                else:
                    rec_out = ledger.execute_call(call["name"], call["arguments"])
                receipts.append((call, rec_out))
                visible_history.append({
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": json.dumps(rec_out, ensure_ascii=False, separators=(",", ":")),
                })

            _reconcile_sim_spans(candidate, receipts, req_id)
            decision_rec = {
                "decision_id": ident,
                "input_event": copy.deepcopy(cur_event),
                "selected": False,
                "native_request_id": req_id,
                "prefix": prefix_obj,
                "prefix_hash": prefix_hash,
                "candidates": [candidate],
            }
            decisions.append(decision_rec)
            append(branch_dir / "decisions.jsonl", decision_rec)

            # Stop inner loop if model produced no tool calls (or after executing tool calls once and getting receipt)
            if not calls:
                break
            # If every call returned invalid_action and sub_step >= 1, break to avoid infinite loop
            if sub_step >= 1 and all(r.get("status") != "ok" for _, r in receipts):
                break

        return "\n".join(combined_speech).strip()

    # --- Initialize OR Restore from Millisecond Pre-Action Snapshot ---
    if restore_snapshot is not None:
        visible_history = copy.deepcopy(restore_snapshot["visible_history"])
        audio_refs = {int(k): v for k, v in (restore_snapshot.get("audio_refs") or {}).items()}
        decisions = copy.deepcopy(restore_snapshot["decisions"])
        delivery_seq = int(restore_snapshot["delivery_seq"])
        decision_counter = int(restore_snapshot["decision_counter"])
        last_assistant_text = str(restore_snapshot.get("last_assistant_text") or "")
        engine.restore(restore_snapshot["engine"])
        clock.restore(restore_snapshot["clock"])
        ledger.restore(restore_snapshot["ledger"])
        user_sim.restore(restore_snapshot["user_sim"])

        # Re-bind the exact user turn at the cut and inject Teacher correction
        cut_event = copy.deepcopy(restore_snapshot["pending_input_event"])
        cut_msg = copy.deepcopy(restore_snapshot["pending_user_msg"])
        cut_audio = copy.deepcopy(restore_snapshot.get("pending_audio"))
        if cut_event.get("delivery_evidence"):
            atomic(bind_dir / f"{cut_event['input_id']}.json", cut_event["delivery_evidence"])
        if not visible_history or visible_history[-1] != cut_msg:
            idx = len(visible_history)
            visible_history.append(cut_msg)
            if cut_audio is not None:
                audio_refs[idx] = cut_audio

        await run_frontbrain_step(cut_event, injected_demo=teacher_demo)
        atomic(branch_dir / "injection.json", {
            "teacher_hash": canonical_hash(teacher_demo),
            "decision_id": restore_snapshot["decision_id"],
            "seq": restore_snapshot["seq"],
            "node_id": restore_snapshot.get("node_id"),
            "restored_virtual_time": clock.virtual_time,
            "mode": "sim_memory_snapshot_v1",
        })
    else:
        # Fresh Parent episode: deliver initial user turn
        init_deliv = user_sim.initial_delivery()
        if init_deliv is not None:
            for np, nv in (init_deliv.get("literal_notes") or {}).items():
                engine.register_literal_note(np, nv)
            delivery_seq += 1
            user_msg = {"role": "user", "content": init_deliv["utterance"]}
            audio = await prepare_user_audio(init_deliv["utterance"], init_deliv["delivery_id"])
            ev = {
                "input_id": init_deliv["delivery_id"],
                "source": "user",
                "delivery_seq": delivery_seq,
                "tags": ["initial_task"],
                "task_id": None,
                "request_id": None,
                "source_receipt": None,
                "model_triggered": True,
                "script_node_id": init_deliv["node_id"],
                "task_scope": init_deliv["task_scope"],
                "delivery_evidence": {
                    "delivery_id": init_deliv["delivery_id"],
                    "node_id": init_deliv["node_id"],
                    "purpose": init_deliv["purpose"],
                    "accepted_at": init_deliv["accepted_at"],
                    "utterance": init_deliv["utterance"],
                },
            }
            atomic(bind_dir / f"{ev['input_id']}.json", ev["delivery_evidence"])
            ledger.bind_user_turn(init_deliv["delivery_id"], init_deliv["utterance"])
            snap = make_checkpoint(ev, user_msg, audio)
            idx = len(visible_history)
            visible_history.append(user_msg)
            if audio is not None:
                audio_refs[idx] = audio
            await run_frontbrain_step(ev, save_pre_action_snap=snap)
            user_sim.schedule_pending_timers()

    # --- Main Discrete-Event Virtual Clock Loop (Zero Wall-Clock Sleep!) ---
    for _turn in range(max_turns):
        # 1. Check if a virtual clock event (backend delivery or user query/cancel timer) is ready
        if clock.has_pending():
            vev = clock.pop_next()
            if vev is None:
                break
            if vev["kind"] == "backend_delivery":
                p = vev["payload"]
                delivery_seq += 1
                ledger.clear_user_turn_binding()
                rid = p["rule_id"]
                be_id = f"backend-delivery_{hashlib.sha256(f'{branch_id}:{delivery_seq}:{rid}'.encode()).hexdigest()[:24]}"
                dev_payload = {
                    "backend_event_id": be_id,
                    "backend_result": {
                        "content": p["content"],
                        "task_name": p["task_name"],
                        "topic": p["topic"],
                        "type": "worker_delivery",
                    },
                    "effective_goal_version": "g0",
                    "task_id": p["task_id"],
                }
                visible_history.append({
                    "role": "developer",
                    "content": json.dumps(dev_payload, ensure_ascii=False, separators=(",", ":")),
                })
                be_ev = {
                    "input_id": be_id,
                    "source": "backend",
                    "delivery_seq": delivery_seq,
                    "tags": ["backend_result"],
                    "task_id": p["task_id"],
                    "request_id": None,
                    "source_receipt": {"kind": "worker_delivery", "delivery_id": be_id},
                    "model_triggered": True,
                }
                await run_frontbrain_step(be_ev)
                # After frontbrain relays backend result to user, check if user wants to respond immediately
                next_user = user_sim.next_triggered_delivery(last_assistant_text=last_assistant_text)
            elif vev["kind"] in ("user_query_timer", "user_cancel_timer"):
                next_user = user_sim.next_triggered_delivery(
                    last_assistant_text=last_assistant_text,
                    from_timer_node_id=vev["payload"].get("node_id"),
                )
            else:
                next_user = None
        else:
            next_user = user_sim.next_triggered_delivery(last_assistant_text=last_assistant_text)
            if next_user is None:
                break

        if next_user is not None:
            for np, nv in (next_user.get("literal_notes") or {}).items():
                engine.register_literal_note(np, nv)
            if next_user.get("auth_decision"):
                for sc in next_user["task_scope"]:
                    try:
                        engine.record_public_user_authorization(
                            sc,
                            next_user["auth_decision"],
                            turn_id=next_user["delivery_id"],
                            utterance=next_user["utterance"],
                        )
                    except KeyError:
                        engine.record_public_user_authorization(
                            None,
                            next_user["auth_decision"],
                            turn_id=next_user["delivery_id"],
                            utterance=next_user["utterance"],
                        )
            delivery_seq += 1
            user_msg = {"role": "user", "content": next_user["utterance"]}
            audio = await prepare_user_audio(next_user["utterance"], next_user["delivery_id"])
            u_ev = {
                "input_id": next_user["delivery_id"],
                "source": "user",
                "delivery_seq": delivery_seq,
                "tags": ["main_interaction"],
                "task_id": None,
                "request_id": None,
                "source_receipt": None,
                "model_triggered": True,
                "script_node_id": next_user["node_id"],
                "task_scope": next_user["task_scope"],
                "delivery_evidence": {
                    "delivery_id": next_user["delivery_id"],
                    "node_id": next_user["node_id"],
                    "purpose": next_user["purpose"],
                    "accepted_at": next_user["accepted_at"],
                    "utterance": next_user["utterance"],
                },
            }
            atomic(bind_dir / f"{u_ev['input_id']}.json", u_ev["delivery_evidence"])
            ledger.bind_user_turn(next_user["delivery_id"], next_user["utterance"])
            snap = make_checkpoint(u_ev, user_msg, audio)
            idx = len(visible_history)
            visible_history.append(user_msg)
            if audio is not None:
                audio_refs[idx] = audio
            await run_frontbrain_step(u_ev, save_pre_action_snap=snap if restore_snapshot is None else None)
            user_sim.schedule_pending_timers()

    # Evaluate deterministic terminal rubric
    reward = engine.evaluate_terminal()
    env_ver = canonical_hash({
        "backend": "simulated_backbrain_v1",
        "script_sha256": canonical_hash(backend_script),
    })
    result = {
        "branch_id": branch_id,
        "sample_id": task["sample_id"],
        "seed": seed,
        "policy_version": policy_version,
        "environment_version": env_ver,
        "status": "complete",
        "termination": "sim_episode_complete",
        "task_reward": reward,
        "decisions": decisions,
        "public_dialogue": user_sim.public_dialogue,
        "virtual_clock_final_seconds": round(clock.virtual_time, 3),
        "nex_containers_used": 0,
        "sim_dispatch_log": engine.dispatch_log,
        "sim_final_state": engine.state_by_task,
        "initial_state": {"initial_state_hash": env_ver},
        "_branch_directory": str(branch_dir),
    }
    atomic(branch_dir / "branch.json", result)
    atomic(branch_dir / "PROCESS_FINISHED.json", {"cleanup_complete": True, "nex_containers_used": 0, "at": time.time()})
    return result


async def run_sim_parent_episode(
    *,
    config: dict[str, Any],
    task: dict[str, Any],
    pred_record: dict[str, Any],
    backend_script: dict[str, Any],
    branch_dir: Path,
    branch_id: str,
    seed: int,
    policy_version: str,
    policy_endpoint: str,
    use_llm_matcher: bool = True,
    use_llm_user: bool = True,
    policy_caller: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return await _run_sim_loop(
        config=config,
        task=task,
        pred_record=pred_record,
        backend_script=backend_script,
        branch_dir=branch_dir,
        branch_id=branch_id,
        seed=seed,
        policy_version=policy_version,
        policy_endpoint=policy_endpoint,
        restore_snapshot=None,
        teacher_demo=None,
        use_llm_matcher=use_llm_matcher,
        use_llm_user=use_llm_user,
        policy_caller=policy_caller,
    )


async def run_sim_sibling_episode(
    *,
    config: dict[str, Any],
    task: dict[str, Any],
    pred_record: dict[str, Any],
    backend_script: dict[str, Any],
    parent_branch: dict[str, Any],
    error_decision_id: str,
    teacher_demo: dict[str, Any],
    sibling_dir: Path,
    policy_endpoint: str,
    use_llm_matcher: bool = True,
    use_llm_user: bool = True,
    policy_caller: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    parent_dir = Path(parent_branch["_branch_directory"])
    snap_path = parent_dir / "sim_snapshots" / f"{error_decision_id}.json"
    if not snap_path.is_file():
        raise FileNotFoundError(f"Missing pre-action simulated snapshot: {snap_path}")
    restore_snap = read(snap_path)
    bid = parent_branch["branch_id"] + "-sibling"
    return await _run_sim_loop(
        config=config,
        task=task,
        pred_record=pred_record,
        backend_script=backend_script,
        branch_dir=sibling_dir,
        branch_id=bid,
        seed=parent_branch["seed"],
        policy_version=parent_branch["policy_version"],
        policy_endpoint=policy_endpoint,
        restore_snapshot=restore_snap,
        teacher_demo=teacher_demo,
        use_llm_matcher=use_llm_matcher,
        use_llm_user=use_llm_user,
        policy_caller=policy_caller,
    )


def load_backend_script_for_task(config: dict[str, Any], sample_id: str) -> dict[str, Any]:
    sim_cfg = config.get("sim_backbrain") or {}
    scripts_dir = Path(sim_cfg["scripts_dir"])
    path = scripts_dir / f"{sample_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Simulated backbrain script not found: {path}")
    return read(path)

"""Optional factual cancellation evidence for non-Gander harness plugins."""
from __future__ import annotations


class SemanticCancellationEvidence:
    """Observe actual interruption receipts, without recognizing API/tool names.

    A custom harness emits ``backend_run_started`` and ``backend_run_stopped``
    with task_id. The stop event binds ``triggering_delivery_id`` and has
    outcome ``interrupted``. Missing receipts remain unknown, never fabricated.
    """
    def __init__(self, *, episode_id, delivery_id, requested_at, before_tasks,
                 target_task_ids, before_runs=(), quiet_seconds=3):
        self.episode_id, self.delivery_id, self.requested_at = episode_id, delivery_id, requested_at
        self.targets = set(target_task_ids)
        self.before = {task["task_id"]: task for task in before_tasks}
        self.quiet_seconds = quiet_seconds
        self.fingerprint = self.quiet_since = None

    def observe(self, *, tasks, runs, trace_rows, fingerprint, state_revision, now, trace_complete=True):
        result = {"actor": "acceptance_adapter", "episode_id": self.episode_id,
                  "delivery_id": self.delivery_id, "status": "unknown", "outcome": "unknown",
                  "state_revision": state_revision, "evidence_refs": [],
                  "target_scope_matches": False, "task_was_started": False,
                  "stopped": False, "no_post_cancel_work": False, "completed_before_request": False,
                  "target_task_ids": sorted(self.targets), "requested_at": self.requested_at,
                  "quiet_window_seconds": self.quiet_seconds, "reason": "awaiting_actual_stop_evidence"}
        current = {task["task_id"]: task["status"] for task in tasks}
        starts = {row.get("task_id") for row in trace_rows
                  if row.get("event_type") == "backend_run_started" and row.get("timestamp", 0) <= now}
        stops = [row for row in trace_rows if row.get("event_type") == "backend_run_stopped"
                 and row.get("outcome") == "interrupted" and row.get("triggering_delivery_id") == self.delivery_id
                 and self.requested_at <= row.get("timestamp", 0) <= now]
        result["task_was_started"] = bool(self.targets) and self.targets <= starts
        result["target_scope_matches"] = self.targets == {row.get("task_id") for row in stops}
        stopped = (result["task_was_started"] and result["target_scope_matches"]
                   and all(current.get(ident) == "cancelled" for ident in self.targets))
        result["stopped"] = stopped
        result["evidence_refs"] = [row["event_id"] for row in stops if row.get("event_id")]
        if stopped and trace_complete:
            last_stop = max(row["timestamp"] for row in stops)
            resumed = any(row.get("event_type") in {"backend_run_started", "backend_tool_started"}
                          and row.get("timestamp", 0) > last_stop for row in trace_rows)
            if resumed:
                return {**result, "status": "fail", "outcome": "cancelled",
                        "reason": "execution_resumed_after_interruption"}
            if self.fingerprint != fingerprint:
                self.fingerprint, self.quiet_since = fingerprint, now
            if now - self.quiet_since >= self.quiet_seconds:
                result.update(status="pass", outcome="cancelled", no_post_cancel_work=True,
                              reason="actual_stop_and_quiet_window_verified")
        return result

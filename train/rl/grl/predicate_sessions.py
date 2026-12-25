"""Correlate replayed native Codex threads through stable harness run identities."""

import json
import re
import uuid


def session_bindings(parent_runs, live_runs):
    def by_run(records):
        keyed = {r["run_id"]: r for r in records}
        if len(keyed) != len(records):
            raise ValueError("Duplicate logical run in backend recovery")
        return keyed

    parents, live = by_run(parent_runs), by_run(live_runs)
    if parents.keys() != live.keys():
        raise ValueError("Restored logical backend runs differ")
    binding, inverse = {}, {}
    for key, old in parents.items():
        new = live[key]
        if any(old[k] != new[k] for k in ("task_id", "project_id", "generation", "provider_name")):
            raise ValueError("Restored backend run belongs to a different task, project, generation, or provider")
        first, second = old.get("backend_session_id"), new.get("backend_session_id")
        if not first and not second:
            continue
        if first != second:
            if old["provider_name"] != "codex-app-server" or not all(isinstance(s, str) and s for s in (first, second)):
                raise ValueError("Backend session binding is missing or belongs to an unsupported provider")
            if any(str(uuid.UUID(s)) != s for s in (first, second)):
                raise ValueError("Invalid Codex thread identity")
        if binding.setdefault(first, second) != second or inverse.setdefault(second, first) != first:
            raise ValueError("Backend thread reuse differs across logical runs")
    return {old: new for old, new in binding.items() if old != new}


def rebind_provider_fields(value, bindings, parent_key=""):
    """Change known native transport references, preserving tool inputs, outputs and free text."""
    if not bindings:
        return value
    if isinstance(value, list):
        return [rebind_provider_fields(item, bindings, parent_key) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in {"arguments", "result", "content", "metadata", "text", "user_text"}:
            result[key] = item
        elif key == "params" and isinstance(item, dict) and value.get("method") in {
            "thread/resume", "thread/fork", "thread/archive", "thread/unsubscribe",
            "turn/start", "turn/steer", "turn/interrupt",
        } and isinstance(item.get("threadId"), str):
            result[key] = {**item, "threadId": bindings.get(item["threadId"], item["threadId"])}
        elif isinstance(item, str) and (
            (key in {"backend_session_id", "parent_backend_session_id"} and
             any(k in value for k in ("task_id", "run_id", "project_id", "provider_name"))) or
            (parent_key in {"provider_state", "provider_metadata"} and
             key in {"thread_id", "main_thread_id", "parent_thread_id", "side_thread_id"})
        ):
            result[key] = bindings.get(item, item)
        elif isinstance(item, str) and key == "call_id" and item.startswith("dynamic-"):
            ref = re.fullmatch(r"dynamic-([\da-f-]{36})-(\d+)", item)
            result[key] = ("dynamic-" + bindings[ref[1]] + "-" + ref[2]
                           if ref and ref[1] in bindings else item)
        else:
            result[key] = rebind_provider_fields(item, bindings, key)
    return result


def rebind_ledger(db, bindings):
    """Translate references in a private copy of the checkpoint before transactional restore."""
    if not bindings:
        return
    with db:
        for table in ("entities", "contracts", "worker_events", "assist_receipts"):
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                continue
            for row_id, raw in db.execute(f'SELECT rowid, payload FROM "{table}"'):
                old = json.loads(raw)
                rebound = rebind_provider_fields(old, bindings)
                if old != rebound:
                    db.execute(f'UPDATE "{table}" SET payload=? WHERE rowid=?',
                               (json.dumps(rebound, ensure_ascii=False, separators=(",", ":")), row_id))

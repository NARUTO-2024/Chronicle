"""Recover the Gander control-plane cut, never the final mutable ledger state."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sqlite3

BENCH = Path(__file__).resolve().parents[2]
VENDOR = BENCH / "vendor/gander_e2e/vendor"
CORE = ("coordination.py", "contracts.py", "gateway.py", "lean_realtime.py",
        "supervision.py", "task_tools_online.py", "providers/codex.py")


class StateUnavailable(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locate_cut(sample):
    sample = Path(sample)
    meta, provenance = read(sample / "sample.json"), read(sample / "provenance.json")
    if meta["split"] != "single_turn/requests":
        raise StateUnavailable("No verified per-input Gander control cut for " + meta["split"])
    source = Path(provenance["source_directory"])
    attempt = Path(read(source / "provenance.json")["attempt_dir"])
    ident = read(sample / "current_user_input.json")["id"].removeprefix("U:")
    matches = [json.loads(x) for x in (attempt / "checkpoint_index.jsonl").read_text().splitlines()
               if x.strip() and json.loads(x).get("input_id") == ident]
    if len(matches) != 1:
        raise StateUnavailable("Expected exactly one cut matching the current user ID")
    cut = Path(matches[0]["path"])
    if not cut.resolve().is_relative_to(attempt.resolve() / "checkpoints"):
        raise StateUnavailable("Cut is outside the source attempt")
    return attempt, cut, ident


def compile_cut(sample):
    """Supplement missing fields only with records committed before the cut.

    The final DB is opened read-only. Its mutable tasks/runs/interactions are
    NEVER used: those come from the hashed cut. Project/context records must
    already have their final committed value at the cut; contracts are immutable
    revisions. Anything absent or updated later fails closed.
    """
    sample = Path(sample)
    attempt, cut, ident = locate_cut(sample)
    manifest = read(cut / "manifest.json")
    if manifest["user_input_id"] != ident or manifest["current_user_input_delivered_at_cut"]:
        raise StateUnavailable("Not a before-current-input cut")
    hashes = {}
    for name in ("runtime_state.json", "current_user_input.json", "frontend_history.raw.json"):
        hashes[str(cut / name)] = digest(cut / name)
        if hashes[str(cut / name)] != manifest["files"][name]:
            raise StateUnavailable("Cut hash mismatch: " + name)
    state = read(cut / "runtime_state.json")
    for key in ("tasks", "runs", "interactions", "deliveries", "provider_commands"):
        if not isinstance(state.get(key), list):
            raise StateUnavailable("Missing captured control state: " + key)
    if state["trace_sequence"] != manifest["trace_sequence"]:
        raise StateUnavailable("Cut sequence mismatch")
    at_ms = int(state["captured_at"] * 1000)
    fingerprint = read(attempt / "frozen/runtime_manifest.json")["files"]
    runtime_hashes = {}
    for name in CORE:
        rel = "vendor/gander_runtime/gander_runtime/" + name
        path = VENDOR / "gander_runtime/gander_runtime" / name
        actual = digest(path)
        recorded = fingerprint.get(rel)
        if isinstance(recorded, dict):
            recorded = recorded.get("sha256")
        if actual != recorded:
            raise StateUnavailable("Native runtime differs from source: " + name)
        runtime_hashes[str(path)] = actual
    owner = state["owner_id"]
    db = attempt / "private_trace/ledger.sqlite3"
    con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        extra = []
        for row in con.execute("SELECT * FROM entities WHERE owner_id=? AND kind IN ('project','turn','realtime_context') AND updated_at_ms<=? ORDER BY updated_at_ms", (owner, at_ms)):
            value = json.loads(row["payload"])
            extra.append({"kind": row["kind"], "entity_id": row["entity_id"],
                          "owner_id": owner, "value": value, "updated_at_ms": row["updated_at_ms"]})
        projects = {x["entity_id"] for x in extra if x["kind"] == "project"}
        if any(t["project_id"] not in projects for t in state["tasks"]):
            raise StateUnavailable("A referenced project's value at the cut is unavailable")
        contracts = []
        for task in state["tasks"]:
            rows = list(con.execute("SELECT * FROM contracts WHERE task_id=? AND revision<=? AND created_at_ms<=? ORDER BY revision",
                                    (task["task_id"], task["contract_revision"], at_ms)))
            if not rows or rows[-1]["revision"] != task["contract_revision"]:
                raise StateUnavailable("Missing supervision contract revision at cut")
            contracts.extend(dict(row) for row in rows)
    finally:
        con.close()
    # Native frontend exposes only the three task tools; grants are changed by
    # successful allow_session/deny receipts, not by interpreting user language.
    history = read(cut / "frontend_history.raw.json")["history"]
    pending, standing = {}, False
    for item in history:
        if item.get("type") == "function_call":
            pending[item["call_id"]] = item
        elif item.get("type") == "function_call_output":
            call = pending.pop(item.get("call_id"), None)
            if not call or call.get("name") != "task_resolve":
                continue
            args = json.loads(call["arguments"])
            result = json.loads(item["output"]) if isinstance(item["output"], str) else item["output"]
            if result.get("status") == "ok":
                if args.get("action") == "allow_session": standing = True
                if args.get("action") == "deny": standing = False
    if any(c.get("name") == "task_resolve" and
           json.loads(c["arguments"]).get("action") in {"allow_session", "deny"} for c in pending.values()):
        raise StateUnavailable("Unresolved grant mutation at the capture boundary")
    sessions = {t["source_voice_session_id"] for t in state["tasks"]}
    sessions.update(x["value"]["voice_session_id"] for x in extra if x["kind"] == "turn")
    if len(sessions) != 1:
        raise StateUnavailable("Cannot identify a unique voice session")
    environments = {x["value"]["environment_ref"] for x in extra if x["kind"] == "project"}
    if len(environments) != 1:
        raise StateUnavailable("Cannot identify a unique environment binding")
    return {"schema": "gander_control_cut_v1", "sample_id": sample.name,
            "sample_dir": str(sample.resolve()), "attempt_dir": str(attempt), "cut_dir": str(cut),
            "at_ms": at_ms, "state": state, "extra_entities": extra, "contracts": contracts,
            "standing_allow": standing, "session_id": next(iter(sessions)),
            "environment_ref": next(iter(environments)), "user_input_id": ident,
            "source_hashes": hashes, "runtime_hashes": runtime_hashes,
            "supplement_source": {"path": str(db), "query_cutoff_ms": at_ms,
                                  "final_mutable_task_state_used": False},
            "scope": "native_synchronous_control_only",
            "backend_process_restore": False, "original_restore_limitations": manifest["missing"]}

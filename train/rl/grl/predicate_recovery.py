"""Step-owned recovery data. Docker operations run through the branch's isolated NEX daemon."""

import asyncio
import dataclasses
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from .contracts import canonical_hash
from .io import read, rows, sha256_file
from .runtime import atomic


def step_path(config, batch):
    name = Path(batch).name
    if not re.fullmatch(r"batch-\d{5}", name):
        raise ValueError("Invalid recovery batch")
    return (
        Path(config["predicate_sibling"]["snapshot_root"]).resolve() / Path(config["run_root"]).name / name
    )


def _required_sibling_entry(directory):
    from .frontend_native import reconcile_decisions

    proof = directory / "injection.json"
    recorded = directory / "decisions.jsonl"
    events = directory / "native_delivery_events.jsonl"
    if not all(p.is_file() for p in (proof, recorded, events)):
        return None
    injection = read(proof)
    demo_path = directory / "teacher.json"
    if not demo_path.exists() and re.fullmatch(r"native-retry-[1-9]\d*", directory.name):
        demo_path = directory.parent / "teacher.json"
    if injection["teacher_hash"] != canonical_hash(read(demo_path)):
        raise ValueError("Native injection proof belongs to a different teacher correction")
    decisions = list(rows(recorded))
    seq = injection["seq"]
    at_cut = [d for d in decisions if d["input_event"]["delivery_seq"] == seq]
    if len(at_cut) != 1 or not at_cut[0]["candidates"][0].get("teacher_injected"):
        return None
    request = at_cut[0]["native_request_id"]
    at_cut = reconcile_decisions(at_cut, [e for e in rows(events) if e.get("request_id") == request])
    spans = [s for s in at_cut[0]["candidates"][0]["spans"] if s["kind"] == "coordination"]
    if not spans or not all(s.get("submitted") and s.get("delivery_result", {}).get("result", {}).get("status") == "ok"
                            for s in spans):
        return None
    suffix = sum(d["input_event"]["delivery_seq"] > seq and not d["candidates"][0].get("teacher_injected")
                 for d in decisions)
    native = directory / "NEX_ACCEPTANCE.json"
    if not suffix and not (native.exists() and read(native).get("native_status") == "valid"):
        return None
    return dict(directory=str(directory), node=injection["node_id"], suffix_decisions=suffix,
                returned_call_ids=[s["action_id"] for s in spans])


def verify_replayed_step(batch_dir, groups, required_entries=()):
    """Require a completed native sibling with a dispatched teacher call before the recovery update."""
    batch_dir = Path(batch_dir).resolve()
    verified = []
    candidates = 0
    required = set(required_entries)
    entries = {}
    failed_attempts = {}
    for group in groups:
        for parent in group["branches"]:
            pair = parent.get("sibling")
            if not pair:
                continue
            candidates += 1
            if pair.get("status") != "valid" and parent["branch_id"] not in required:
                continue
            source = Path(parent["_branch_directory"]).resolve()
            if source.parents[2] != batch_dir:
                raise ValueError("Sibling entry proof must belong to the current batch")
            child_dir = source.parent / "sibling" / source.name
            if pair.get("native_attempt"):
                if not re.fullmatch(r"native-retry-[1-9]\d*", str(pair["native_attempt"])):
                    raise ValueError("Unexpected sibling retry directory")
                child_dir = child_dir / pair["native_attempt"]
            if parent["branch_id"] in required:
                evidence = _required_sibling_entry(child_dir)
                if evidence:
                    entries[parent["branch_id"]] = evidence
                elif pair.get("status") == "invalid":
                    lease_file = child_dir / "NEX_INSTANCE.json"
                    if lease_file.is_file():
                        lease = read(lease_file)
                        if (lease["branch_id"] == parent["branch_id"] + "-sibling"
                                and lease["cleanup"] == "confirmed" and lease.get("sandbox_id") in lease.get("released_ids", [])
                                and (child_dir / "STARTED.json").is_file() and pair.get("reason")):
                            failed_attempts[parent["branch_id"]] = dict(reason=pair["reason"], directory=str(child_dir))
            if pair.get("status") != "valid":
                continue
            child = read(child_dir / "branch.json")
            injection = read(child_dir / "injection.json")
            native = read(child_dir / "NEX_ACCEPTANCE.json")
            if (native["branch_id"] != child["branch_id"] or child["branch_id"] != parent["branch_id"] + "-sibling"
                    or native["status"] != "complete" or native["native_status"] != "valid"
                    or injection != pair["restore_proof"] or injection["teacher_hash"] != canonical_hash(pair["teacher"])):
                raise ValueError("Sibling entry proof differs from the accepted native rollout")
            decision = next(d for d in child["decisions"] if d["input_event"]["delivery_seq"] == injection["seq"])
            action = decision["candidates"][0]
            calls = [s for s in action["spans"] if s["kind"] == "coordination"]
            if action.get("teacher_injected") and calls and all(
                s.get("submitted") and s.get("delivery_result", {}).get("status") == "returned" for s in calls
            ):
                verified.append(dict(parent=parent["branch_id"], directory=str(child_dir), node=injection["node_id"],
                                     submitted_calls=[s["action_type"] for s in calls], native_y=native["native_y"],
                                     action_ids=[s["action_id"] for s in calls],
                                     suffix_decisions=len(pair["decisions"])))
    missing = sorted(required - entries.keys())
    atomic(batch_dir / "SIBLING_ENTRY_VERIFIED.json", dict(candidates=candidates, verified=verified,
                     required_entries=entries, failed_native_attempts=failed_attempts, missing=missing))
    unaccounted = required - entries.keys() - failed_attempts.keys()
    if unaccounted:
        raise RuntimeError("Missing native retry evidence; cuts retained: " + ", ".join(sorted(unaccounted)))
    if not verified:
        raise RuntimeError("Replay batch has no verified native sibling with an executed teacher call; cuts retained")


def release_step(config, batch):
    batch = Path(batch).resolve()
    root = Path(config["run_root"]).resolve()
    if batch.parent != root or not (batch / "COMPLETE.json").is_file():
        raise ValueError("Recovery cleanup requires a completed owned batch")
    path = step_path(config, batch)
    retired = path.with_name(path.name + ".completed-recovery")
    receipt = batch / "RECOVERY_CLEANUP.json"
    owner = {"batch": str(batch), "run": str(root)}
    if path.exists():
        if retired.exists() or path.is_symlink() or read(path / "OWNER.json") != owner:
            raise ValueError("Unowned or ambiguous recovery directory")
        atomic(receipt, dict(owner=owner, path=str(retired), status="retiring"))
        path.rename(retired)
    if retired.exists():
        if (
            retired.is_symlink()
            or not receipt.is_file()
            or read(receipt) != dict(owner=owner, path=str(retired), status="retiring")
        ):
            raise ValueError("Unowned retired recovery directory")
        shutil.rmtree(retired)
    if receipt.exists():
        atomic(receipt, dict(owner=owner, path=str(retired), status="complete"))


def slot(config, branch):
    branch = Path(branch).resolve()
    batch = branch.parents[2]
    root = Path(config["run_root"]).resolve()
    if batch.parent != root:
        raise ValueError("Branch is outside the configured run")
    step = step_path(config, batch)
    step.mkdir(parents=True, exist_ok=True, mode=0o700)
    owner = {"batch": str(batch), "run": str(root)}
    # mkdir + flock also covers concurrent ownership registration on restart.
    import fcntl

    with (step / "registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = step / "OWNER.json"
        if not path.exists():
            atomic(path, owner)
        if read(path) != owner:
            raise ValueError("Recovery ownership changed")
        parent = step / canonical_hash(config["logical_branch_id"])[:32]
        max_slots = 32 if config.get("curriculum", {}).get("mode") == "unified_4bucket_150_v1" else 24
        if not parent.exists() and sum(p.is_dir() for p in step.iterdir()) >= max_slots:
            raise ValueError(f"Exceeded {max_slots} recovery slots")
        parent.mkdir(mode=0o700, exist_ok=True)
        current = parent / "attempt.json"
        if not config.get("sibling_cut") and (
            not current.exists() or read(current)["branch"] != str(branch)
        ):
            # A technical retry supersedes exactly one previous failed attempt.
            for p in parent.iterdir():
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
            atomic(current, {"branch": str(branch), "logical_id": config["logical_branch_id"]})
        return parent


def copy_audio(ref, directory):
    path = Path(ref["path"])
    digest = ref.get("sha256") or sha256_file(path)
    directory.mkdir(exist_ok=True)
    target = directory / (digest + path.suffix)
    if not target.exists():
        try:
            os.link(path, target)
        except OSError:
            shutil.copyfile(path, target)
    if sha256_file(target) != digest:
        raise ValueError("Recovery audio changed")
    return {**ref, "path": str(target), "sha256": digest}


def persisted_state(branch):
    result = {}
    for root in ("attempt", "multitask"):
        base = Path(branch) / root
        for name in (
            "state.json",
            "simulator_state/state.json",
            "input_boundaries",
            "public_dialogue.jsonl",
        ):
            p = base / name
            if p.is_dir():
                result[name] = [read(f) for f in sorted(p.glob("*.json"))]
            elif p.is_file():
                result[name] = list(rows(p)) if name.endswith("jsonl") else read(p)
    return result


def plain(value):
    if dataclasses.is_dataclass(value):
        return json.loads(json.dumps(dataclasses.asdict(value), allow_nan=False))
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, (str, int, float, bool, list, dict)) or value is None:
        return value
    raise TypeError("Cannot serialize harness state " + type(value).__name__)


def ledger_state(frontend):
    ledger = frontend.gateway.ledger
    return {
        name: [plain(r) for r in getattr(ledger, name)(frontend.owner_id)]
        for name in ("list_tasks", "list_runs")
    }


def ledger_checkpoint(frontend, path, *, restore=False, session_ids=None, expected_digest=None):
    """SQLite backup is transactional even when the harness ledger uses WAL or :memory:."""
    import sqlite3
    from contextlib import closing

    ledger = frontend.gateway.ledger

    def rows_digest(db, *, compare_replay=False):
        clock_names = {
            "timestamp",
            "created_at",
            "updated_at",
            "accepted_at",
            "recorded_at",
            "at",
            "created_at_ms",
            "updated_at_ms",
            "occurred_at_ms",
            "timestamp_ms",
        }

        def semantic(v):
            if isinstance(v, dict):
                return {k: semantic(x) for k, x in v.items() if k not in clock_names}
            if isinstance(v, list):
                return [semantic(x) for x in v]
            if isinstance(v, str) and v.startswith(("{", "[")):
                try:
                    return semantic(json.loads(v))
                except ValueError:
                    pass
            return v

        tables = {}
        for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            if not re.fullmatch(r"[a-zA-Z0-9_]+", name):
                raise ValueError("Invalid ledger table")
            cur = db.execute(f'SELECT * FROM "{name}" ORDER BY rowid')
            cols = [col[0] for col in cur.description]
            normalized = []
            for raw in cur:
                row = dict(zip(cols, raw, strict=True))
                if compare_replay and name == "entities" and row.get("kind") == "run":
                    run = json.loads(row["payload"])
                    # Logical lifecycle and event sequence must match. An exact
                    # replay occurs later in wall time. Retain its start/end
                    # presence and order here, then restore original timestamps.
                    start, end = run.get("started_at_ms"), run.get("ended_at_ms")
                    if any(type(t) is not int or t < 0 for t in (start, end) if t is not None) or (
                        end is not None and (start is None or end < start)
                    ):
                        raise ValueError("Invalid native run lifecycle timestamps")
                    row["payload"] = {**run, "started_at_ms": start is not None, "ended_at_ms": end is not None}
                elif compare_replay and name == "entities" and row.get("kind") in {
                    "delivery",
                    "interaction",
                    "provider_command",
                }:
                    entity = json.loads(row["payload"])
                    fields = {
                        "delivery": ("delivered_at_ms", "claim_expires_at_ms"),
                        "interaction": ("expires_at_ms", "resolved_at_ms"),
                        "provider_command": ("sent_at_ms",),
                    }[row["kind"]]
                    created = entity.get("created_at_ms")
                    normalized_entity = dict(entity)
                    for field in fields:
                        value = entity.get(field)
                        if value is not None:
                            if type(value) is not int or value < 0:
                                raise ValueError(f"Invalid native {row['kind']} lifecycle timestamp: {field}")
                            if field in ("delivered_at_ms", "resolved_at_ms", "sent_at_ms") and (
                                type(created) is int and value < created
                            ):
                                raise ValueError(f"Invalid native {row['kind']} lifecycle order: {field}")
                        normalized_entity[field] = value is not None
                    row["payload"] = normalized_entity
                normalized.append(semantic(row))
            tables[name] = normalized
        return canonical_hash(tables)

    with ledger._lock, closing(sqlite3.connect(path)) as saved:
        if not restore:
            ledger._connection.backup(saved)
            return rows_digest(saved)
        digest = rows_digest(saved)
        if expected_digest is not None and digest != expected_digest:
            raise ValueError("Saved ledger differs from captured cut")
        # Keep the archived SQLite state immutable. The running replay holds its
        # own physical Codex sessions, which must remain routable after injection.
        with closing(sqlite3.connect(":memory:")) as staged:
            from .predicate_sessions import rebind_ledger
            saved.backup(staged)
            rebind_ledger(staged, session_ids)
            if rows_digest(ledger._connection, compare_replay=True) != rows_digest(staged, compare_replay=True):
                raise ValueError("Ledger permissions, commands or deliveries diverged")
            staged.backup(ledger._connection)
        return digest


def call_docker(config, command):
    proc = subprocess.run(
        [config["docker_bin"], command],
        check=False,
        timeout=1800,
        stdin=subprocess.DEVNULL,
        capture_output=True, text=True,
    )
    if proc.returncode:
        raise RuntimeError(f"{command} exited {proc.returncode}: {proc.stderr[-1200:]}")


async def sandbox_checkpoint(transport, restore=False):
    """Store the verified rootfs images and writable bind mounts in one Parent slot."""
    from .local_docker_transport import shell, upload
    from .local_docker_transport import SHARED

    box = transport.box
    directory = (
        Path(transport.config["sibling_cut"]) if restore else slot(transport.config, transport.directory)
    )
    dest = directory / "docker"
    dest.mkdir(exist_ok=True, mode=0o700)
    stage = SHARED / "predicate-checkpoint"
    await shell(box, ["mkdir", "-p", stage])
    remote = stage / "bundle.tar"
    if restore:
        proof = read(dest / "archive.json")
        if sha256_file(dest / "bundle.tar") != proof["sha256"]:
            raise ValueError("Corrupt Docker recovery archive")
        # A same-lease retry may already have the complete, authenticated bundle.
        remote_hash = await shell(box, ["sh", "-c", 'if test -f "$1"; then sha256sum "$1"; fi', "sh", remote])
        if not remote_hash or remote_hash.split()[0] != proof["sha256"]:
            await upload(box, dest / "bundle.tar", remote, digest=proof["sha256"],
                         progress=lambda n, total: transport.progress("upload Docker checkpoint", n, total))
    helper = Path(__file__).with_name("predicate_docker.py")
    await box.files.write_file(str(stage / "checkpoint.py"), helper.read_bytes(), mode=600)
    operation = asyncio.create_task(
        shell(
            box, ["python3", stage / "checkpoint.py", stage, "restore" if restore else "save"], seconds=1700
        )
    )
    try:
        previous = None
        while not operation.done():
            done, _ = await asyncio.wait([operation], timeout=15)
            if not done:
                size = await shell(box, ["du", "-sb", stage])
                if size != previous:
                    transport.progress("checkpoint archive " + size.split()[0])
                    previous = size
        await operation
    finally:
        if not operation.done():
            operation.cancel()
            await asyncio.gather(operation, return_exceptions=True)
    if restore:
        witness = json.loads(await box.files.download_file(str(stage / "restore_witness.json")))
        atomic(Path(transport.directory) / "docker_restore.json", dict(
            archive_sha256=proof["sha256"], sandbox=box.id, containers=witness))
        return
    with (dest / "pending.tar").open("wb") as f:
        async for chunk in box.files.download_file_stream(str(remote)):
            f.write(chunk)
            transport.progress("download Docker checkpoint", f.tell())
        f.flush()
        os.fsync(f.fileno())
    digest = sha256_file(dest / "pending.tar")
    if digest != (await shell(box, ["sha256sum", remote])).split()[0]:
        raise IOError("Incomplete NEX snapshot")
    os.replace(dest / "pending.tar", dest / "bundle.tar")
    atomic(dest / "archive.json", {"sha256": digest, "source_sandbox": box.id})


def receipt_for(branch, decision):
    event = decision["input_event"]
    ident = event["input_id"]
    if event["source"] != "user":
        return {}
    if event.get("delivery_evidence"):
        return event["delivery_evidence"]
    if not re.fullmatch(r"[\w.-]+", ident):
        raise ValueError("Invalid native delivery ID")
    multi = Path(branch) / "multitask/input_boundaries" / (ident + ".json")
    if multi.exists():
        return read(multi)
    binding = Path(branch) / "predicate_bindings" / (ident + ".json")
    if binding.is_file():
        return read(binding)
    from .runtime import _delivery_rows

    for file in (Path(branch) / "attempt/state.json", Path(branch) / "attempt/simulator_state/state.json"):
        if file.is_file():
            state = read(file)
            for row in [*_delivery_rows(state), state.get("pending_delivery") or {}]:
                if ident in {row.get(k) for k in ("delivery_id", "user_message_id", "turn_id", "input_id")}:
                    return row
    return {}

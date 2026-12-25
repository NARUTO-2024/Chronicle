"""Import originally sampled parents into the matching batch of a checkpoint continuation."""

import math
import os
import re
import shutil
import tempfile
from pathlib import Path

from .contracts import canonical_hash, prefix_fingerprint
from .io import read, rows, sha256_file
from .runtime import atomic, manifest_entry


def _check(test, message):
    if not test:
        raise ValueError("Parent import: " + message)


def _batch_index(batch):
    match = re.fullmatch(r"batch-([0-9]{5})", batch.name)
    _check(match, "expected a batch directory")
    return int(match.group(1))


def _completed_slot(folder):
    """Return the sole complete native attempt. An ambiguous or active lease cannot be imported."""
    candidates = []
    for attempt in sorted(folder.glob("attempt-*")):
        _check(re.fullmatch(r"attempt-[0-9]+", attempt.name) and not attempt.is_symlink(), "invalid source attempt")
        branch = attempt / "branch.json"
        lease = attempt / "NEX_INSTANCE.json"
        acceptance = attempt / "NEX_ACCEPTANCE.json"
        if lease.is_file():
            _check(read(lease).get("cleanup") == "confirmed", f"source lease still active: {attempt}")
        if not branch.exists():
            _check(not acceptance.exists(), f"acceptance without branch: {attempt}")
            continue
        result = read(branch)
        if result.get("status") == "complete" and result.get("task_reward", {}).get("status") == "valid":
            _check(lease.is_file() and acceptance.is_file(), f"missing native completion receipts: {attempt}")
            candidates.append(attempt)
        elif acceptance.exists():
            _check(read(acceptance).get("native_status") != "valid", f"contradictory native receipts: {attempt}")
    _check(len(candidates) <= 1, f"multiple successful attempts: {folder}")
    return next(iter(candidates), None)


def _evidence_files(attempt):
    files = {"branch.json", "config.json", "STARTED.json", "NEX_INSTANCE.json", "NEX_ACCEPTANCE.json",
             "decisions.jsonl", "native_config.json", "native_delivery_events.jsonl"}
    for name in ("PROCESS_FINISHED.json", "native_decisions_reconciled.json", "initial_state.json",
                 "runtime_manifest.json", "training_record.json", "task_adapter_audit.json",
                 "effective_runtime_script.json", "generation_attempts.jsonl", "audio_events.jsonl",
                 "attempt/state.json", "attempt/simulator_state/state.json", "attempt/public_dialogue.jsonl",
                 "attempt/business_initialization_audit.json", "multitask/public_dialogue.jsonl"):
        if (attempt / name).is_file():
            files.add(name)
    for directory in ("predicates", "predicate_bindings", "multitask/input_boundaries"):
        files.update(str(path.relative_to(attempt)) for path in (attempt / directory).glob("*.json"))
    for name in files:
        path = attempt / name
        _check(path.is_file() and path.resolve().is_relative_to(attempt), f"missing or out-of-tree evidence {path}")
    return {name: sha256_file(attempt / name) for name in sorted(files)}


def build_import_spec(source_batch):
    """Freeze the source slots once all source leases have been released; no filesystem writes."""
    batch = Path(source_batch).resolve(strict=True)
    index = _batch_index(batch)
    root = batch.parent
    schedule = read(root / "TASK_SCHEDULE.json")["steps"][index]
    _check(schedule["update_index"] == index and schedule["mode"] == "mixed", "not a mixed source batch")
    slots = {}
    for task in schedule["tasks"]:
        if task["training_mode"] != "turn":
            continue
        group = batch / task["sample_id"]
        _check(read(group / "task.json") == task, "source task differs from schedule")
        slots[task["sample_id"]] = {}
        for i in range(4):
            selected = _completed_slot(group / f"branch-{i}")
            slots[task["sample_id"]][str(i)] = (
                {"attempt": selected.name, "files": _evidence_files(selected)} if selected else None
            )
    return dict(source_batch=str(batch), batch_index=index, slots=slots,
                source_run_manifest_sha256=sha256_file(root / "RUN_MANIFEST.json"),
                source_policy_sha256=sha256_file(batch / "policy.json"),
                schedule_sha256=sha256_file(root / "TASK_SCHEDULE.json"))


def _validate_source(config, spec, group, task, policy_version):
    dest_batch = group.parent
    src = Path(spec["source_batch"]).resolve(strict=True)
    source_root = src.parent
    index = _batch_index(src)
    _check(index == spec["batch_index"] and src.name == dest_batch.name and src != dest_batch and
           dest_batch.parent == Path(config["run_root"]).resolve() and group.name == task["sample_id"],
           "source and destination task/batch mismatch")
    restart = config["restart_from"]
    _check(Path(restart["source_batch"]).resolve() == source_root / f"batch-{index - 1:05d}" and
           Path(restart["source_config"]).resolve() == source_root / "run.json", "incorrect checkpoint ancestry")
    manifest = source_root / "RUN_MANIFEST.json"
    schedule = source_root / "TASK_SCHEDULE.json"
    _check(sha256_file(manifest) == restart["source_run_manifest_sha256"] == spec["source_run_manifest_sha256"]
           and sha256_file(schedule) == spec["schedule_sha256"] == restart["schedule_sha256"]
           and sha256_file(src / "policy.json") == spec["source_policy_sha256"], "source proof hash changed")
    source_config = read(restart["source_config"])
    identity = read(manifest)
    _check(identity.get("train") is True and identity.get("smoke") is False and
           identity["config_hash"] == canonical_hash(source_config), "source controller identity changed")
    scheduled = read(schedule)["steps"][index]
    _check(scheduled["mode"] == "mixed" and task in scheduled["tasks"] and
           read(src / group.name / "task.json") == task, "task differs from the scheduled source")
    policy = read(src / "policy.json")
    # The running controller computes the destination fingerprint from actual model bytes before collection.
    _check(policy == read(dest_batch / "policy.json") and policy["sha256"] == canonical_hash(policy["files"])
           and Path(policy["path"]).resolve() == Path(config["initialization"]["checkpoint"]).resolve() and
           policy_version == f"policy-{index:05d}-" + policy["sha256"][:12], "behavior policy differs")
    for key in ("seed", "sampling", "reward_protocol", "maas_role_profile", "sampling_boundary_contract"):
        _check(source_config.get(key) == config.get(key), "behavior configuration differs: " + key)
    return src / group.name


def _validate_decisions(branch, attempt, version, sampling):
    records = list(rows(attempt / "decisions.jsonl"))
    decisions = branch["decisions"]
    _check(bool(decisions) and len(records) == len(decisions), "missing sampled decisions")
    seen = set()
    for record, decision in zip(records, decisions):
        ident = decision["decision_id"]
        _check(ident == record["decision_id"] and ident not in seen, "decision identity changed")
        seen.add(ident)
        digest = prefix_fingerprint(decision["prefix"], verify_media=True)
        _check(record["prefix"] == decision["prefix"] and record["prefix_hash"] == digest == decision["prefix_hash"],
               "prompt tokens, audio or context changed")
        _check(len(decision["candidates"]) == len(record["candidates"]) == 1, "ambiguous executed candidate")
        actual, logged = decision["candidates"][0], record["candidates"][0]
        for key in ("decision_id", "candidate_id", "index", "seed", "prefix_hash", "policy_version", "sampling",
                    "token_ids", "old_logprobs", "raw_text", "benchmark_output", "generation_complete", "status"):
            _check(actual[key] == logged[key], "sampled action changed: " + key)
        tokens, probs = actual["token_ids"], actual["old_logprobs"]
        _check(actual["decision_id"] == ident and actual["prefix_hash"] == digest and actual["policy_version"] == version
               and actual["sampling"] == sampling and actual["status"] == "ok" and actual["generation_complete"] is True
               and not actual.get("teacher_injected") and bool(tokens) and len(tokens) == len(probs)
               and all(type(v) is int and v >= 0 for v in tokens)
               and all(type(v) in (int, float) and math.isfinite(v) and v <= 1e-5 for v in probs),
               "invalid native behavior candidate")


def _validated_branch(config, task, attempt, index, policy_version):
    branch = read(attempt / "branch.json")
    old = read(attempt / "config.json")
    native = read(attempt / "NEX_ACCEPTANCE.json")
    lease = read(attempt / "NEX_INSTANCE.json")
    ident = branch["identity"]
    logical = f"{attempt.parents[2].name}-{task['sample_id']}-b{index}"
    bid = logical + "-a" + attempt.name.removeprefix("attempt-")
    seed = int(canonical_hash([config["seed"], bid])[:15], 16)
    script_digest = (task["script_ref"]["sha256"] if task["pipeline"] == "multitask" else
                     manifest_entry(task)["input_sha256"])
    _check(ident == read(attempt / "STARTED.json")["identity"] and ident["script_sha256"] == script_digest
           and branch["sample_id"] == ident["sample_id"] == task["sample_id"]
           and branch["branch_id"] == ident["branch_id"] == lease["branch_id"] == native["branch_id"] == bid
           and branch["policy_version"] == ident["policy_version"] == old["policy_version"] == policy_version
           and old["logical_branch_id"] == logical and old["sampling"] == config["sampling"]
           and branch["seed"] == ident["seed"] == seed, "parent task, seed or policy identity changed")
    reward = branch["task_reward"]
    _check(native["sandbox_id"] == lease["sandbox_id"] and lease["cleanup"] == "confirmed"
           and lease["sandbox_id"] in lease["released_ids"] and lease["episode_returned"] is True
           and branch["status"] == native["status"] == "complete" and reward["status"] == native["native_status"] == "valid"
           and type(reward["y"]) is int and reward["y"] == native["native_y"] and reward["y"] in (0, 1)
           and reward.get("e") is None and reward.get("evidence") and branch.get("initial_state", {}).get("initial_state_hash"),
           "missing or contradictory native acceptance")
    dialogue = Path(branch["public_dialogue"]).resolve(strict=True)
    _check(dialogue.is_relative_to(attempt) and dialogue.is_file(), "unowned public dialogue")
    _validate_decisions(branch, attempt, policy_version, config["sampling"])
    from .predicate_curriculum import data
    from .predicate_episode import bind
    script, seen = data(config)[3][task["sample_id"]], set()
    for decision in branch["decisions"]:
        if decision["input_event"]["source"] != "user":
            continue
        node = bind(script, decision, attempt, seen)
        if node:
            path = attempt / "predicates" / (decision["decision_id"] + ".json")
            _check(path.is_file(), "delivered predicate is missing its original grade")
            event = read(path)
            _check(event["binding"] == node["binding"] and event["node_id"] == node["node_id"]
                   and event["prefix_hash"] == decision["prefix_hash"], "historical predicate binding changed")
    return branch, old


def _copy_pinned(source, dest, digest):
    """Publish once, including for group-level seed files concurrently imported by several branches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            shutil.copyfile(source, tmp)
            _check(sha256_file(tmp) == digest, "source changed during import: " + str(source))
            try:
                os.link(tmp, dest)
            except FileExistsError:
                pass
        finally:
            tmp.unlink(missing_ok=True)
    _check(dest.is_file() and not dest.is_symlink() and sha256_file(dest) == digest, "copied evidence changed: " + str(dest))


def _copy_seed(source_attempt, dest_group, version):
    root = source_attempt.parents[1] / "native-seed"
    if not root.exists():
        return
    receipt = root / "READY.json"
    proof = read(receipt)
    name = proof["file"]
    _check(Path(name).name == name and proof["context"]["group"] == version + "-" + dest_group.name,
           "native seed has wrong ownership")
    audit = source_attempt / "attempt/business_initialization_audit.json"
    _check(audit.is_file() and read(audit)["awm_group_seed"] == proof, "native seed differs from parent execution")
    _copy_pinned(root / name, dest_group / "native-seed" / name, proof["sha256"])
    _copy_pinned(receipt, dest_group / "native-seed/READY.json", sha256_file(receipt))


def import_parent(config, task, group_dir, index, *, policy_version, batch_id, endpoint):
    """Return an imported, unscored native branch or None for an explicitly unfinished source slot."""
    spec = config.get("parent_import")
    if not spec or batch_id != f"batch-{spec['batch_index']:05d}":
        return None
    group = Path(group_dir).resolve()
    src_group = _validate_source(config, spec, group, task, policy_version)
    expected = spec["slots"][task["sample_id"]][str(index)]
    src = _completed_slot(src_group / f"branch-{index}")
    if expected is None:
        _check(src is None, "an unlisted completed parent exists")
        # The live slot may enter NEX immediately. Publish the native group seed
        # from an executed peer before a fresh sandbox has a chance to initialize it.
        if (src_group / "native-seed").exists():
            for peer_index, peer in spec["slots"][task["sample_id"]].items():
                if peer:
                    source = src_group / f"branch-{peer_index}" / peer["attempt"]
                    audit = "attempt/business_initialization_audit.json"
                    _check(sha256_file(source / audit) == peer["files"][audit], "native seed audit changed")
                    _copy_seed(source, group, policy_version)
                    break
        return None
    _check(src is not None and src.name == expected["attempt"] and _evidence_files(src) == expected["files"],
           "frozen native evidence changed or disappeared")
    branch, old = _validated_branch(config, task, src, index, policy_version)
    dest = group / f"branch-{index}" / src.name
    _check(not (dest / "STARTED.json").exists() or (dest / "PARENT_IMPORT_SOURCE.json").is_file(),
           "destination already contains an independently sampled attempt")
    dest.mkdir(parents=True, exist_ok=True)
    provenance = dict(source_attempt=str(src), policy_version=policy_version, source_branch_id=branch["branch_id"],
                      source_manifest_sha256=spec["source_run_manifest_sha256"], source_files=expected["files"])
    marker = dest / "PARENT_IMPORT_SOURCE.json"
    if marker.exists():
        _check(read(marker) == provenance, "source provenance differs on retry")
    else:
        atomic(marker, provenance)
    for name, digest in expected["files"].items():
        target = "source_config.json" if name == "config.json" else name
        _copy_pinned(src / name, dest / target, digest)
    _copy_seed(src, group, policy_version)
    new = dict(config, logical_branch_id=old["logical_branch_id"], policy_version=policy_version,
               policy_endpoint=endpoint, reject_terminal_backend_errors=True)
    path = dest / "config.json"
    if path.exists():
        _check(read(path) == new, "destination branch config differs on retry")
    else:
        atomic(path, new)
    from .predicate_recovery_import import prepare_recovery
    proof = prepare_recovery(src, dest, old, new)
    atomic(dest / "PARENT_IMPORT_COMPLETE.json", dict(source=provenance, recovery=proof))
    return {**branch, "_branch_directory": str(dest)}

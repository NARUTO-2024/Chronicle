"""Carry completed on-policy independent turns across a same-batch controller restart."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from .contracts import canonical_hash
from .io import read, sha256_file


def _install(path, content):
    """Atomically publish an independent copy; a retry must agree byte for byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as stage:
        stage.write(content)
        stage.flush()
        os.fsync(stage.fileno())
        try:
            os.link(stage.name, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Conflicting independent rollout file: {path}") from None


def prepare_independent_groups(old_batch, new_batch):
    from .curriculum import schedule_for_run
    from .run import policy_fingerprint

    old, new = Path(old_batch).resolve(strict=True), Path(new_batch).resolve()
    if old == new or old.name != new.name or not re.fullmatch(r"batch-[0-9]{5}", old.name):
        raise ValueError("Expected two distinct run directories with the same batch index")
    index = int(old.name[6:])
    config = read(new.parent / "run.json")
    previous = Path(config["restart_from"]["source_batch"]).resolve(strict=True)
    if previous != old.parent / f"batch-{index - 1:05d}" or Path(config["run_root"]).resolve() != new.parent:
        raise ValueError("New run must resume directly from the source batch's preceding update")
    origin = read(old.parent / "run.json")
    for key in ("sampling", "seed", "judge", "maas_role_profile"):
        if config[key] != origin[key]:
            raise ValueError(f"Independent sampling configuration changed: {key}")
    for key in ("manifest_sha256", "grading_teacher", "data_root"):
        if config["predicate_sibling"][key] != origin["predicate_sibling"][key]:
            raise ValueError(f"Independent grading or inputs changed: {key}")

    old_schedule = old.parent / "TASK_SCHEDULE.json"
    if sha256_file(old_schedule) != config["restart_from"]["schedule_sha256"]:
        raise ValueError("Source task schedule does not match the pinned continuation")
    planned = new.parent / "TASK_SCHEDULE.json"
    new_schedule = read(planned) if planned.is_file() else schedule_for_run(config)[1]
    step = new_schedule["steps"][index]
    if step != read(old_schedule)["steps"][index] or step["mode"] != "mixed":
        raise ValueError("Source and destination mixed-step tasks differ")
    tasks = [t for t in step["tasks"] if t["training_mode"] == "independent"]
    if len(tasks) != 2 or len({t["sample_id"] for t in tasks}) != 2:
        raise ValueError("Expected two distinct independent groups")

    checkpoint = Path(read(previous / "COMPLETE.json")["checkpoint"]).resolve(strict=True)
    if sha256_file(checkpoint / "RL_CHECKPOINT_COMPLETE.json") != config["restart_from"]["checkpoint_complete_sha256"]:
        raise ValueError("Restart checkpoint does not match its pinned completion receipt")
    policy = policy_fingerprint(checkpoint)
    if read(old / "policy.json") != policy or ((new / "policy.json").exists() and read(new / "policy.json") != policy):
        raise ValueError("Source or destination sampled a different behavior policy")
    version = f"policy-{index:05d}-{policy['sha256'][:12]}"
    audio_hashes, files, groups = {}, {}, {}
    for task in tasks:
        sid = task["sample_id"]
        group_id = f"{old.name}-{sid}"
        if Path(sid).name != sid:
            raise ValueError("Invalid independent sample ID")
        group_file = Path(sid) / "group.scored.json"
        group_bytes = (old / group_file).read_bytes()
        group = json.loads(group_bytes)
        if ((group["sample_id"], group["group_id"], group["mode"], group["policy_version"]) !=
                (sid, group_id, "independent", version) or len(group["branches"]) != 8):
            raise ValueError(f"Invalid completed independent group: {sid}")
        task_hash = canonical_hash(task)
        for i, expected in enumerate(group["branches"]):
            file = Path(sid) / f"branch-{i}.json"
            content = (old / file).read_bytes()
            branch = json.loads(content)
            if (branch != expected or branch["branch_id"] != f"{group_id}-b{i}" or
                    branch["task_hash"] != task_hash or branch["policy_version"] != version or
                    branch["prediction"]["policy_version"] != version or branch["task_reward"]["status"] != "valid"):
                raise ValueError(f"Independent branch identity or grading mismatch: {file}")
            action, = branch["prediction"]["actions"]
            if (not action["token_ids"] or len(action["token_ids"]) != len(action["old_logprobs"]) or
                    not all(math.isfinite(v) and v <= 1e-5 for v in action["old_logprobs"])):
                raise ValueError(f"Incomplete behavior-policy action: {file}")
            for audio in action["prefix"]["audio_inputs"]:
                path = audio["path"]
                if path not in audio_hashes:
                    audio_hashes[path] = sha256_file(path)
                if audio_hashes[path] != audio["sha256"]:
                    raise ValueError(f"Independent prefix audio changed: {path}")
            files[file] = content
        files[group_file] = group_bytes
        groups[sid] = {"task_sha256": task_hash, "branches": 8}

    for file, content in files.items():
        dest = new / file
        if dest.exists() and dest.read_bytes() != content:
            raise ValueError(f"Destination already contains a different rollout: {dest}")
    receipt = {
        "source_batch": str(old), "destination_batch": str(new), "policy_version": version,
        "policy_sha256": policy["sha256"], "groups": groups, "audio_sha256": audio_hashes,
        "file_sha256": {str(f): hashlib.sha256(content).hexdigest() for f, content in files.items()},
    }
    for file, content in files.items():
        _install(new / file, content)
    _install(new / "INDEPENDENT_IMPORT.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
    return receipt

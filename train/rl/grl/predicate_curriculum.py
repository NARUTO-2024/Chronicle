"""Frozen 2 + 6 policy-worker assignment and the full-history direct curriculum."""

import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .io import read, rows, sha256_file

MODE = "predicate_sibling_2plus6_v1"
LOSS = "predicate_sibling_five_channel_v1"


@lru_cache(maxsize=2)
def release(root, digest):
    root = Path(root)
    manifest = root / "manifest.json"
    if sha256_file(manifest) != digest:
        raise ValueError("Predicate data manifest changed")
    names = (
        "public/single_turn.jsonl",
        "private/single_turn_grading.jsonl",
        "runtime/e2e_tasks.jsonl",
        "private/e2e_predicates.jsonl",
    )
    hashes = {f["path"]: f["sha256"] for f in read(manifest)["files"]}
    for name in names:
        if sha256_file(root / name) != hashes[name]:
            raise ValueError("Predicate data changed: " + name)
    public, grading, tasks, scripts = ({r["sample_id"]: r for r in rows(root / name)} for name in names)
    if public.keys() != grading.keys() or tasks.keys() != scripts.keys():
        raise ValueError("Mismatched public and private sample IDs")
    return public, grading, tasks, scripts


def data(config):
    if config.get("unified_4bucket"):
        from .unified_4bucket import release_for_config
        rel = release_for_config(config)
        scripts = rel["e2e_predicates"]
        if config.get("swe_script_revisions"):
            from .swe_script_revision import revised_predicates
            scripts = revised_predicates(scripts, config["swe_script_revisions"])
        return (
            rel["single_step_public"],
            rel["single_step_grading"],
            rel["e2e_tasks"],
            scripts,
        )
    p = config["predicate_sibling"]
    return release(p["data_root"], p["manifest_sha256"])


def replace_heldout_turns(config, steps, public, grading):
    spec = config["predicate_sibling"]
    guard = spec.get("holdout_exclusions")
    if not guard:
        return
    if sha256_file(guard["path"]) != guard["sha256"]:
        raise ValueError("Holdout exclusion ledger changed")
    ledger = read(guard["path"])
    if ledger["training_release_sha256"] != spec["manifest_sha256"]:
        raise ValueError("Holdout exclusion ledger is for a different data release")
    for path, digest in ledger["evaluation_manifest_hashes"].items():
        if sha256_file(path) != digest:
            raise ValueError("Evaluation release changed; re-audit holdout identities")
    excluded = set(ledger["excluded_sample_ids"])
    used = {t["sample_id"] for step in steps for t in step["tasks"]}
    def stratum(sid):
        pool = public[sid]["pool"]
        ref = grading[sid]
        return (pool, ref.get("behavior") if pool == "sft" else
                      ref.get("arm") if pool == "qa" else ref.get("domain"))
    reserves = defaultdict(list)
    for sid in sorted(public.keys() - used - excluded):
        reserves[stratum(sid)].append(sid)
    for step in steps:
        for t in step["tasks"]:
            sid = t["sample_id"]
            if sid in excluded:
                if sid not in public or not reserves[stratum(sid)]:
                    raise ValueError(f"No unused clean replacement in the same stratum for {sid}")
                t["sample_id"] = reserves[stratum(sid)].pop()


def make_schedule(config, duplex_steps):
    public, grading, tasks, _ = data(config)
    by_behavior = defaultdict(list)
    domains = defaultdict(list)
    qa = defaultdict(list)
    tools = []
    for sid, item in public.items():
        if item["pool"] == "sft":
            by_behavior[grading[sid]["behavior"]].append(sid)
        elif item["pool"] == "qa":
            qa[grading[sid]["arm"]].append(sid)
        elif item["pool"] == "tool":
            tools.append(sid)
    for sid, row in tasks.items():
        t = row["source_task"]
        domains[(t["pipeline"], t["domain"])].append(sid)
    rng = random.Random(config["seed"])
    for pool in [*by_behavior.values(), *domains.values(), *qa.values(), tools]:
        rng.shuffle(pool)
    if len(by_behavior) != 5 or any(len(v) != 80 for v in by_behavior.values()):
        raise ValueError("Expected five 80-example behavior pools")
    # Balanced random permutations preserve class coverage at every five mixed updates.
    behaviors = []
    for _ in range(40):
        order = sorted(by_behavior)
        rng.shuffle(order)
        behaviors.extend(order)
    multi = [sid for sid, r in tasks.items() if r["source_task"]["pipeline"] == "multitask"]
    rng.shuffle(multi)

    def record(sid, mode, worker):
        return dict(
            sample_id=sid,
            policy_worker=worker,
            training_mode=mode,
            pipeline=mode,
            source=mode,
            domain="general",
        )

    steps = []
    for cycle in range(25):
        for position in range(6):
            if position == 5:
                selected = duplex_steps[cycle]["tasks"]
                mode = "duplex"
            elif position == 2:
                ids = [pool.pop() for pool in qa.values() for _ in range(2)] + [
                    tools.pop() for _ in range(4)
                ]
                rng.shuffle(ids)
                mode = "direct"
                selected = [record(sid, mode, i) for i, sid in enumerate(ids)]
            else:
                mode = "mixed"
                selected = [record(by_behavior[behaviors.pop()].pop(), "independent", i) for i in range(2)]
                mt = multi.pop()
                domain = tasks[mt]["source_task"]["domain"]
                ids = [
                    domains["single", d].pop()
                    for d in ("general", "code")
                    for _ in range(3 - int(domain == d))
                ] + [mt]
                rng.shuffle(ids)
                selected.extend(
                    {**tasks[sid]["source_task"], "training_mode": "turn", "policy_worker": i}
                    for i, sid in enumerate(ids, 2)
                )
            steps.append(dict(update_index=len(steps), mode=mode, tasks=selected))
    replace_heldout_turns(config, steps, public, grading)
    return steps

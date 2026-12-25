"""Fresh online rollouts through the pinned Gander collection harness.

One branch per OS process. Importing this module never accesses Docker or PPU.
Started branches are never replayed after ambiguous effects. Logs, snapshots
and original archives are retained. Run-authorized cleanup releases owned task
containers and unused image caches before dispatch can reuse the worker slot.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import re
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT.parent / "gander_training_30k"
COLLECTORS = {"e2e": TRAINING / "trajectory_collection_e2e_resume_20261102",
              "single": TRAINING / "trajectory_collection_single_resume_20261102"}
_CLEANUP_FINALIZER = None


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{time.time_ns()}.tmp")
    with temp.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def save_native_branch(config, branchdir, result):
    # The controller pins the policy in each attempt's config. Workers in an
    # already running job keep the policy under which that job was launched.
    if config.get('reject_terminal_backend_errors'):
        from .backend_failures import classify_branch
        result = classify_branch(result)
    atomic(Path(branchdir) / 'branch.json', result)
    return result


def _exclusive(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())


def claim_branch(branchdir, identity):
    """Durable once-only gate before any potential environment side effect."""
    branchdir = Path(branchdir).resolve()
    if not branchdir.is_relative_to(ROOT):
        raise ValueError("RL output must stay inside gander_frontbrain_rl")
    branchdir.mkdir(parents=True, exist_ok=True)
    complete = branchdir / "branch.json"
    if complete.exists():
        result = read(complete)
        if result.get("identity") != identity:
            raise ValueError("Completed branch identity differs from requested policy/task/seed")
        return result
    marker = branchdir / "STARTED.json"
    if marker.exists():
        raise RuntimeError("Branch may already have live effects; inspect retained evidence, never replay its ID")
    _exclusive(marker, {"identity": identity, "started_at": time.time(), "pid": os.getpid(),
                        "hostname": socket.gethostname(), "automatic_replay_allowed": False})
    return None


def manifest_entry(task):
    entry = task.get("collection_manifest_entry") or task.get("latest_collection", {}).get("collection_manifest_entry")
    if entry is None and all(k in task for k in ("input_offset", "input_length", "input_sha256")):
        entry = task
    if not isinstance(entry, dict):
        raise ValueError("Task needs a frozen generated-script byte offset/hash")
    for key in ("sample_id", "pipeline", "source"):
        if entry.get(key) != task.get(key):
            raise ValueError("RL task and frozen manifest disagree: " + key)
    if task.get("in_current_sft") or task.get("held_missing_original_image"):
        raise ValueError("SFT-used or held original-image task is outside the approved RL cohort")
    return entry


def collection_options(config, default_docker, legacy_options=None):
    """Keep current benchmark credentials in process environment, not old scripts."""
    direct = config.get('benchmark_binding') == 'direct_current_benchmark_import'
    options = {} if direct else dict(legacy_options or {})
    options.update(config.get('collection_runtime', {}))
    if direct and config.get('nex') and not config.get('maas_http_retry_delays'):
        # The formal simulator validates the generated utterance before delivery.
        # Set the same short retry budget for that loop and its upstream transport.
        retry = options.get('technical_retry', {})
        options['technical_retry'] = {**retry, 'backoff_seconds': 1, 'backoff_max_seconds': 2,
                                      'attempt_timeout_seconds': min(24, retry.get('attempt_timeout_seconds', 24))}
    options.update(docker_bin=str(config.get('docker_bin', default_docker)),
                   reference_model='qwen3.8-max')
    if direct:
        options.pop('api_script', None)
    else:
        options['api_script'] = config.get('api_script',
            '/cpfs_intern/users/user.lyz/scripts/aliyun.py')
    return options


def main_node_ids(script):
    return {node.get("node_id", node.get("id")) for node in script.get("agenda", [])
            if node.get("kind") in {"interaction", "main_interaction"} or node.get("is_main_interaction") is True}


def _delivery_rows(state):
    rows = []
    for name in ("delivery_records", "delivered_inputs", "user_deliveries", "deliveries"):
        value = state.get(name, [])
        if isinstance(value, list):
            rows.extend(x for x in value if isinstance(x, dict))
    receipts = state.get("receipts", {})
    if isinstance(receipts, dict):
        rows.extend(x for x in receipts.values() if isinstance(x, dict))
    return rows


def join_delivery_metadata(decisions, attempt, script):
    """Classify actual input IDs; never infer a node from an output tool name."""
    attempt = Path(attempt)
    by_input = {}
    for path in (attempt / "state.json", attempt / "simulator_state/state.json"):
        if path.exists():
            for row in _delivery_rows(read(path)):
                ident = row.get("user_message_id") or row.get("input_id") or row.get("turn_id") or row.get("delivery_id")
                if ident:
                    by_input[str(ident)] = row
    trace = attempt / "private_trace/events.jsonl"
    if trace.exists():
        for line in trace.open():
            row = json.loads(line)
            if row.get("event_type") == "user_input_delivered" and row.get("user_message_id"):
                by_input[str(row["user_message_id"])] = row
    main = main_node_ids(script)
    first_user = next((d for d in decisions if d.get("input_event", {}).get("source") == "user"), None)
    delivered_main = []
    for decision in decisions:
        event = decision.setdefault("input_event", {})
        tags = set(event.get("tags", []))
        if decision is first_user:
            tags.add("initial_task")
        receipt = by_input.get(str(event.get("input_id", event.get("id", ""))))
        if receipt:
            event["script_node_id"] = receipt.get("node_id")
            event["delivery_evidence"] = receipt
            if receipt.get("node_id") in main and receipt.get("purpose", receipt.get("speech_kind")) not in {"support", "support_response"}:
                tags.add("main_interaction")
                delivered_main.append(event.get("input_id", event.get("id")))
        event["tags"] = sorted(tags)
    return {"authored_main_node_ids": sorted(main), "delivered_main_input_ids": delivered_main,
            "main_interaction_occurred": bool(delivered_main),
            "missing_reason": None if delivered_main else "no_matching_actual_main_input_delivery"}


def delivered_goal_context(record, attempt, *, execution_pipeline=None):
    """Read the host's accepted goal transition, never a planned future change.

    E2E commits current_goal and goal_history only after an accepted receipt.
    Single's frozen frontend uses g0 throughout; its accepted delivery_records
    establish whether the authored interaction actually happened.
    """
    attempt = Path(attempt)
    single = (execution_pipeline or record.get("pipeline")) == "single"
    path = attempt / ("simulator_state/state.json" if single else "state.json")
    script = record["script"]
    goals = script.get("goal_versions") or {}
    initial = "g0" if single else (goals.get("initial") or {}).get("id")
    change = goals.get("change") or {}
    audit = {"status": "unavailable", "sample_id": record["sample_id"],
             "state_path": str(path), "initial_goal_version": initial,
             "actual_goal_version": None, "authored_changed_goal_version": change.get("to"),
             "main_delivered": None, "main_delivery_ids": [], "goal_changed": None}
    if not path.is_file():
        return {**audit, "reason": "accepted_host_goal_state_missing"}
    state = read(path)
    audit["state_sha256"] = digest(path)
    current = "g0" if single else state.get("current_goal")
    main = main_node_ids(script)
    accepted = {}
    if single:
        for row in state.get("delivery_records", []):
            receipt = row.get("receipt") or {}
            ident = row.get("user_message_id")
            if (ident and receipt.get("turn_id") == ident and receipt.get("receipt_key")
                    and type(receipt.get("accepted_at")) in (int, float)):
                accepted[ident] = row
    else:
        for ident, row in state.get("receipts", {}).items():
            if row.get("delivery_id") == ident and type(row.get("accepted_at")) in (int, float):
                accepted[ident] = row
    main_receipts = {ident: row for ident, row in accepted.items()
                     if row.get("node_id") in main and row.get("purpose", row.get("speech_kind"))
                     not in {"support", "support_response"}}
    committed = [row for row in state.get("goal_history", [])
                 if row.get("delivery_id") in main_receipts and row.get("to") == current]
    audit.update(actual_goal_version=current, main_delivered=bool(main_receipts),
                 main_delivery_ids=sorted(main_receipts), goal_changed=current != initial,
                 committed_goal_delivery_ids=[row["delivery_id"] for row in committed],
                 pending_delivery_id=(state.get("pending_delivery") or {}).get("delivery_id"))
    if not initial or not current:
        return {**audit, "reason": "host_goal_version_missing"}
    if (current != initial and (current != change.get("to") or not committed)) or (
            main_receipts and change and current != change.get("to")):
        return {**audit, "status": "inconsistent", "reason": "goal_version_without_matching_accepted_transition"}
    return {**audit, "status": "available", "reason": "accepted_host_receipts"}


def initial_state_receipt(bundle, environment_seed):
    cfg = bundle.config
    attempt = Path(cfg["run_dir"])
    if cfg["environment_kind"] == "structured":
        audit = read(attempt / "business_initialization_audit.json")
        state_hash = audit.get("rl_initial_state_sha256")
        if not state_hash:
            raise ValueError("Native engine did not fingerprint its full private initial state")
    else:
        init = read(attempt / "code_initialization.json")
        state_hash = fingerprint({k: v for k, v in init.items() if k not in {"at", "timestamp", "screened_receipt"}})
    contract = {"source_image_id": cfg["source_image_id"], "source_sha256": cfg["source_sha256"],
                "environment_sha256": cfg["environment_sha256"], "native_initial_state_sha256": state_hash,
                "environment_seed": environment_seed}
    if cfg.get('awm_engine_runtime'):
        contract['runtime_engine_image_id'] = cfg['awm_engine_runtime']['image_id']
    return {**contract, "initial_state_hash": fingerprint(contract), "container_owner": cfg["container_owner"],
            "containers": {key: cfg[key] for key in ("backend_container", "observer_container", "engine_container") if key in cfg}}


def validate_group_initial_states(branches, *, allow_partial=False):
    if not (1 <= len(branches) <= 4 if allow_partial else len(branches) == 4):
        raise ValueError("A task group requires four independent initial environments")
    states = [branch["initial_state"] for branch in branches]
    if len({state["initial_state_hash"] for state in states}) != 1:
        raise ValueError("The four branches did not have identical frozen initial native state")
    if len({state["container_owner"] for state in states}) != len(branches):
        raise ValueError("Branches reused a writable environment")
    names = [name for state in states for name in state["containers"].values()]
    if len(names) != len(set(names)):
        raise ValueError("Branches share a task container")
    contracts = [branch.get("environment_version") for branch in branches]
    if any(contracts) and (not all(contracts) or len(set(contracts)) != 1):
        raise ValueError("Harness/backend/simulator configuration changed within a task group")
    return states[0]["initial_state_hash"]


def _install_retention(adapter, collector, branchdir, *, delete_owned=False):
    """Replace legacy batch-specific cleanup with stop-and-retain ownership."""
    cleanup_module = importlib.import_module("train_collect.cleanup_policy")
    original_docker = adapter.Docker
    class RetainedDocker(original_docker):
        def __call__(self, *args, **kwargs):
            if args and any(x in args[:2] for x in ("rm", "rmi", "prune", "remove")):
                if not (delete_owned and getattr(self, '_owned_removal', False) and args[0] == 'rm'):
                    raise RuntimeError("Only verified current-attempt container removal is authorized")
            return super().__call__(*args, **kwargs)
    adapter.Docker = RetainedDocker

    def record_creation(_adapter, docker, config, role):
        directory = Path(config["run_dir"]).resolve()
        if not directory.is_relative_to(branchdir):
            raise ValueError("Container ownership outside this RL branch")
        name = config[role]
        value = json.loads(docker("inspect", name))[0]
        ident = value["Id"]
        if not re.fullmatch(r"[0-9a-f]{64}", ident) or (value["Config"].get("Labels") or {}).get(adapter.LABEL) != config["container_owner"]:
            raise ValueError("New container ownership not established")
        _exclusive(directory / "container_ownership" / (role + ".json"),
                   {"container_id": ident, "container_name": name, "role": role, "container_owner": config["container_owner"],
                    "source_image_id": value["Image"], "hostname": socket.gethostname(), "created_at": time.time()})

    def retain(config):
        directory = Path(config["run_dir"]).resolve()
        if not directory.is_relative_to(branchdir):
            raise ValueError("Cannot stop containers outside this RL branch")
        docker = adapter.Docker(config["docker_bin"], directory)
        outcomes = []
        for role in ("backend_container", "observer_container", "engine_container"):
            proof_path = directory / "container_ownership" / (role + ".json")
            if not proof_path.exists():
                continue
            proof = read(proof_path)
            removed = proof_path.with_suffix('.removed.json')
            if removed.exists():
                outcomes.append(read(removed))
                continue
            value = json.loads(docker("inspect", proof["container_id"]))[0]
            if value["Id"] != proof["container_id"] or (value["Config"].get("Labels") or {}).get(adapter.LABEL) != config["container_owner"]:
                raise ValueError("Refusing to stop another branch's container")
            if value["State"].get("Running"):
                docker("stop", "--time", "10", value["Id"])
            after = json.loads(docker("inspect", value["Id"]))[0]
            if after["State"].get("Running"):
                raise RuntimeError("Branch container did not stop")
            outcome = {"id": value["Id"], "role": role, "stopped": True, "retained": not delete_owned}
            if delete_owned:
                # Save inspect evidence, then remove only this exact owned ID.
                # Docker rm removes this owned container and its writable layer;
                # source images, named/shared volumes and host records remain.
                atomic(proof_path.with_suffix('.final_inspect.json'), after)
                docker._owned_removal = True
                try:
                    docker('rm', value['Id'])
                finally:
                    docker._owned_removal = False
                outcome.update(removed=True, source_image_id=proof['source_image_id'])
                atomic(removed, outcome)
            outcomes.append(outcome)
        atomic(directory / "container_retention.json", {"containers": outcomes, "deletions": delete_owned, "images_removed": []})
        return outcomes
    cleanup_module.record_creation = record_creation
    adapter.cleanup_environment = retain
    return retain


def preserve_request_permission(record, kwargs):
    """Carry the original request task's policy through the E2E entrypoint.

    Formal E2E has no request-task policy and passes None. Converted request
    tasks retain their authored backend permission contract, exactly as the
    previous single-task runner supplied it to build_bundle.
    """
    result = dict(kwargs)
    if record['pipeline'] == 'single':
        policy = record.get('permission_policy')
        if result.get('permission_policy') is not None and result['permission_policy'] != policy:
            raise ValueError('E2E request execution changed the original permission policy')
        result['permission_policy'] = copy.deepcopy(policy)
    return result


async def run_branch(config, task, branchdir, seed, *, branch_id=None):
    global _CLEANUP_FINALIZER
    if config.get("execute") is not True:
        raise PermissionError("Live rollout requires execute=true; importing/planning never connects to Docker")
    if config.get('nex'):
        from .local_docker_transport import verify_binding
        verify_binding(config, branchdir)
    elif 'nodes_manifest' in config.get('docker', {}):
        from .docker_nodes import require_nodes
        if not any(node['name'] == config.get('_docker_node') for node in require_nodes(config)):
            raise PermissionError('A live backbrain branch requires a verified sandbox node')
    branchdir = Path(branchdir).resolve()
    branch_id = branch_id or branchdir.name
    policy_version = config.get("policy_version") or config.get("policy", {}).get("version")
    endpoint = config.get("policy_endpoint") or config.get("policy", {}).get("endpoint")
    if not policy_version or not endpoint:
        raise ValueError("Frozen policy_version and policy_endpoint required")
    from .openai_actors import PROVIDER, api_key, task_models
    maas = config.get('actor_provider') == PROVIDER
    if not maas or config.get('judge', {}).get('transport') != 'maas_chat':
        raise ValueError('Online branches require the MaaS role and judge routes')
    api_key()
    if config.get('nex'):
        from .openai_actors import episode_models
        if config.get('actor_models') != episode_models(config, task):
            raise ValueError('Native actor binding differs from the controller rollout')
    else:
        config = {**config, 'actor_models': task_models(config['seed'], task['sample_id'])}
    if task['pipeline'] == 'multitask':
        from .multitask_runtime import run_branch as run_multitask
        return await run_multitask(config, task, branchdir, seed, branch_id)
    entry = manifest_entry(task)
    identity = {"sample_id": task["sample_id"], "branch_id": branch_id, "policy_version": policy_version,
                "seed": int(seed), "script_sha256": entry["input_sha256"], "config_sha256": fingerprint(config)}
    existing = claim_branch(branchdir, identity)
    if existing:
        return existing
    protocol = config.get('simulator_protocol', {})
    unified_e2e = protocol.get('mode') == 'benchmark_e2e_all_tasks'
    execution_pipeline = 'e2e' if unified_e2e else task['pipeline']
    source_root = Path(config.get("paths", {}).get("collectors", {}).get(
        execution_pipeline, COLLECTORS[execution_pipeline]))
    if "train_collect" in sys.modules:
        raise RuntimeError("A new OS process is required for every branch")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source_root))
    # Pin benchmark_root/src before train_collect.worker imports gander_benchmark
    if config.get("benchmark_binding") == "direct_current_benchmark_import" and config.get("benchmark_root"):
        _pinned_bm = Path(config["benchmark_root"]).resolve()
        sys.path[:0] = [str(_pinned_bm / "src"), str(_pinned_bm.parent / "scripts")]
    elif config.get("judge", {}).get("benchmark_source"):
        _pinned_src = str(Path(config["judge"]["benchmark_source"]).resolve())
        if _pinned_src not in sys.path:
            sys.path.insert(0, _pinned_src)
    worker_name = "train_collect.worker_framework_v4" if execution_pipeline == "single" else "train_collect.worker"
    worker = importlib.import_module(worker_name)
    legacy_options = (None if config.get("benchmark_binding") == "direct_current_benchmark_import"
                      else read(source_root / "configs/benchmark_runtime.json"))
    runtime_config = collection_options(config, worker.DOCKER, legacy_options)
    for field in ("native_evaluator", "checklist_evaluator"):
        runtime_config.pop(field, None)
    if config.get('benchmark_binding') == 'direct_current_benchmark_import':
        from .benchmark_bridge import bind
        runtime = bind({**config, 'collection_runtime': runtime_config}, source_root, branchdir)
    else:
        runtime = worker.bind(runtime_config)
        if config.get('collection_lifecycle'):
            from .benchmark_lifecycle import install_benchmark_lifecycle
            install_benchmark_lifecycle(runtime, pipeline=execution_pipeline,
                benchmark_root=config.get('judge', {}).get('benchmark_source'),
                expected_provenance=config['collection_lifecycle']['benchmark_provenance'])
        if config.get('reward_protocol') == 'benchmark_single_turn_snapshot':
            from .benchmark_experience import install_online_experience
            pinned_experience = config.get('experience', {}).get('benchmark_provenance')
            if not pinned_experience:
                raise ValueError('Online benchmark experience must have a pinned source/prompt contract')
            install_online_experience(runtime, pipeline=execution_pipeline,
                benchmark_root=config.get('judge', {}).get('benchmark_source'),
                expected_provenance=pinned_experience)
        if unified_e2e:
            from .benchmark_episode import install_complete_episode
            install_complete_episode(runtime, benchmark_root=config['judge']['benchmark_source'],
                                     expected_provenance=protocol['complete_episode_provenance'])
    from gander_chitchat import install as install_chitchat
    install_chitchat(runtime)
    from gander_snapshot import backend_adapter, common
    common.PROJECT_ROOT = ROOT
    retain = _install_retention(backend_adapter, source_root, branchdir,
        delete_owned=config.get('docker', {}).get('cleanup_owned_containers_authorized', False))
    # Keep a finalizer for initialization failures as well as normal episodes.
    _CLEANUP_FINALIZER = retain
    runtime.cleanup_environment = retain
    if config.get('nex'):
        from .local_docker_transport import bind_relocated_inputs
        bind_relocated_inputs(worker, config)
    record, stage = worker.prepare(entry, branchdir)
    original_record = copy.deepcopy(record)
    if unified_e2e:
        from .e2e_task_adapter import adapt_record, install_request_extension
        import gander_chitchat
        if config.get('training_chitchat'):
            from .training_chitchat import install_poll
            install_poll(gander_chitchat)
        record = {**record, 'script': gander_chitchat.attach(record['script'], 'training', task['sample_id'])}
        revision = config.get('swe_script_revisions', {}).get(task['sample_id'])
        if revision:
            from .swe_script_revision import apply_revision
            record = apply_revision(record, revision)
        adapted = adapt_record(record, training_chitchat=bool(config.get('training_chitchat')))
        if revision:
            adapted['audit']['swe_script_revision'] = revision
        record = {**adapted['record'],'script':adapted['script']}
        script_path = stage / 'samples' / task['sample_id'] / 'script.json'
        atomic(script_path.with_name('script.original.json'), original_record['script'])
        atomic(script_path, adapted['script'])
        atomic(branchdir / 'effective_runtime_script.json', adapted['script'])
        atomic(branchdir / 'task_adapter_audit.json', adapted['audit'])
        install_request_extension(runtime, original_record['script'],
                                  benchmark_root=config['judge']['benchmark_source'])
    runtime_config["output_dir"] = str(stage)
    attempt = branchdir / "attempt"
    env_seed = int(config.get("environment_seed", 20261106))
    random.seed(env_seed)
    import train_collect.environment as environment
    original_send = environment.TrainingBusinessRuntime._send
    def send_with_seed(self, packet):
        if packet.get("op") == "initialize":
            packet = {**packet, "environment_seed": env_seed}
            if self.config.get('awm_engine_runtime'):
                packet['awm_initial_state'] = self.config['awm_engine_runtime']['seed']
        return original_send(self, packet)
    environment.TrainingBusinessRuntime._send = send_with_seed
    prepare_environment = runtime.prepare_environment
    def prepare_unlocked(selection, destination, **kwargs):
        kwargs["image_state_dir"] = ROOT / "runs/image_state"
        from .images import ensure_image
        ensure_image(backend_adapter, kwargs.get('docker_bin',runtime_config['docker_bin']),
                     destination, record['sandbox_evidence']['image_id'], config)
        from .awm_environment import engine_environment
        with engine_environment(backend_adapter, {**config,'docker_bin':kwargs.get('docker_bin',runtime_config['docker_bin'])}, record, destination) as engine_options:
            env = prepare_environment(selection, destination, **kwargs)
        if engine_options:
            env['awm_engine_runtime'] = engine_options
            atomic(Path(destination)/'awm_engine_runtime.json',engine_options)
        if env.get("engine_container"):
            docker = backend_adapter.Docker(env["docker_bin"], destination)
            extension = Path(__file__).with_name("native_engine.py")
            docker("cp", str(extension), env["engine_container"] + ":/opt/gander-training/grl_native_engine.py")
            if engine_options:
                docker('cp',str(Path(__file__).with_name('awm_initial_state.py')),
                       env['engine_container']+':/opt/gander-training/awm_initial_state.py')
            env["engine_command"] = ["python", "-u", "/opt/gander-training/grl_native_engine.py"]
            from .native_dependencies import configure_awm
            configure_awm(docker, env, record['source'], config, destination)
            atomic(Path(destination) / "environment_config.json", env)
        return env
    def prepare(selection, destination, **kwargs):
        from .images import preparation_lock
        with preparation_lock(config):
            return prepare_unlocked(selection, destination, **kwargs)
    runtime.prepare_environment = prepare
    from gander_benchmark.runtime.components import build_bundle, DEFAULT_PLUGINS
    from gander_benchmark.runtime.hooks import BeforeCleanupEvaluation
    from .native import evaluate
    def native_callback(ctx):
        goal_context = delivered_goal_context(record, ctx["run_dir"],
                                              execution_pipeline=execution_pipeline)
        atomic(Path(ctx["run_dir"]) / "evaluation/native_goal_context.json", goal_context)
        ctx = {**ctx, "goal_context": goal_context}
        if bundle_holder:
            ctx = {**ctx, "python_bin": bundle_holder[0].config.get("helper_python", {}).get("backend_container", "python3")}
        return evaluate(ctx, task, original_record, config)
    hook = BeforeCleanupEvaluation(stage / "samples" / task["sample_id"], native_callback)
    snapshot = hook.wrap(runtime.snapshot_environment)
    bundle_holder = []
    if getattr(runtime, '_grl_benchmark_experience', None):
        runtime._grl_experience_frontends = lambda: [bundle.frontend for bundle in bundle_holder
                                                   if bundle.frontend is not None]
    simulators = []
    if execution_pipeline == "e2e":
        base_simulator = runtime.E2ESimulator
        class RegisteredSimulator(base_simulator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                simulators.append(self)
        runtime.E2ESimulator = RegisteredSimulator
    async def quiesced_snapshot(bundle, destination):
        from gander_benchmark.runtime.quiescence import quiesce_episode
        await quiesce_episode(simulators, bundle)
        return await asyncio.to_thread(snapshot, bundle, destination)
    loop = asyncio.get_running_loop()
    def host_snapshot(bundle, destination):
        future = asyncio.run_coroutine_threadsafe(quiesced_snapshot(bundle, destination), loop)
        return future.result(timeout=int(config.get("native", {}).get("timeout_seconds", 2400)))
    runtime.snapshot_environment = host_snapshot
    initial = {}
    def create_backend(env, trace, **kwargs):
        if unified_e2e:
            kwargs = preserve_request_permission(original_record, kwargs)
            if original_record['pipeline'] == 'single':
                atomic(attempt / 'frozen/permission_policy.json', kwargs['permission_policy'])
        options = dict(runtime_config.get("component_options", {}))
        options["rl"] = {"config_path": config.get("_config_path"), "branch_dir": str(branchdir),
                         "policy_endpoint": endpoint, "policy_version": policy_version, "branch_id": branch_id, "seed": seed,
                         "sample_id": task["sample_id"],
                         "voice_key": str(config.get("speech", {}).get("voice_key") or task["sample_id"]),
                         "state_path": str(attempt / "state.json"), "simulator_state_path": str(attempt / "simulator_state/state.json"),
                         "pending_delivery_path": str(attempt / "private_trace/pending_user_delivery.json"),
                         "main_node_ids": sorted(main_node_ids(record["script"])), "config": config}
        frontend_plugin = ("grl.frontend_native:factory" if config.get('main_trajectory_executor') == 'current_benchmark'
                           else "grl.frontend:factory")
        bundle = build_bundle(env, trace, plugins={**DEFAULT_PLUGINS, "frontend": frontend_plugin},
                              component_options=options, **kwargs)
        initial.update(initial_state_receipt(bundle, env_seed))
        atomic(branchdir / "initial_state.json", initial)
        original_close = bundle.close
        async def close_with_evaluation():
            if not bundle.closed and not hook.called:
                try:
                    await quiesced_snapshot(bundle, attempt / "final_environment")
                except Exception as error:
                    atomic(attempt / "evaluation/snapshot_error.json", {"error_type": type(error).__name__, "message": str(error)[:1000]})
                    if hook.result is None:
                        hook.result = {"status": "infrastructure_error", "y": None, "task_success": None,
                                       "evidence": {"reason": "writers_or_snapshot_unavailable", "error_type": type(error).__name__}}
            await original_close()
        bundle.close = close_with_evaluation
        bundle_holder.append(bundle)
        return bundle
    runtime.create_backend = create_backend
    if unified_e2e:
        from .benchmark_literal_notes import install_benchmark_literal_notes
        install_benchmark_literal_notes(runtime, benchmark_root=config['judge']['benchmark_source'],
            expected_provenance=protocol['literal_notes_provenance'])
    pinned_runtime_manifest = runtime.runtime_manifest()
    # output_dir is branch-local; all remaining environment settings must be
    # identical for four independent executions of the same script.
    environment_version = fingerprint({"collector_root": str(source_root), "worker_module": worker_name,
        "collector_manifest": pinned_runtime_manifest,
        "collection_config": {k: v for k, v in runtime_config.items() if k != "output_dir"}, "environment_seed": env_seed})
    atomic(branchdir / "runtime_manifest.json", {"collector_root": str(source_root), "worker_module": worker_name,
           "collector_manifest": pinned_runtime_manifest, "frontend": ("grl.frontend_native:factory"
                if config.get('main_trajectory_executor') == 'current_benchmark' else "grl.frontend:factory"),
           "rl_code": {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "grl").glob("*.py"))},
           "policy_version": policy_version, "environment_seed": env_seed, "environment_version": environment_version,
           "source_pipeline": task['pipeline'], "execution_pipeline": execution_pipeline,
           "deletion_enabled": config.get('docker', {}).get('cleanup_owned_containers_authorized', False)})
    atomic(branchdir / "collection_config.json", runtime_config)
    def update(status, directory=None, **fields):
        atomic(branchdir / "status.json", {"status": status, "at": time.time(), **fields})
    try:
        if execution_pipeline == "single":
            from train_collect.single_framework_v4 import run_single
            collected = await run_single(record, attempt, runtime_config, runtime=runtime)
        else:
            collected = await runtime.episode(runtime_config, record["selection"], attempt, update)
    except Exception as error:
        atomic(branchdir / "FAILED.json", {"identity": identity, "error_type": type(error).__name__,
                                          "message": str(error)[:1500], "replay_allowed": False})
        for bundle in bundle_holder:
            if not bundle.closed:
                await bundle.close()
        raise
    decisions_path = branchdir / "decisions.jsonl"
    decisions = [json.loads(line) for line in decisions_path.open() if line.strip()] if decisions_path.exists() else []
    if config.get('main_trajectory_executor') == 'current_benchmark':
        from .frontend_native import reconcile_decisions
        events = branchdir / 'native_delivery_events.jsonl'
        decisions = reconcile_decisions(decisions,
            [json.loads(line) for line in events.open() if line.strip()] if events.exists() else [])
        atomic(branchdir / 'native_decisions_reconciled.json', decisions)
    coverage = join_delivery_metadata(decisions, attempt, record["script"])
    reward = hook.result or {"status": "unavailable", "y": None, "evidence": {"reason": "native_hook_not_reached"}}
    lifecycle_path = attempt / "evaluation/lifecycle.json"
    if lifecycle_path.exists() and read(lifecycle_path).get("snapshot_error"):
        reward = {"status": "infrastructure_error", "y": None,
                  "evidence": {"reason": "final_snapshot_incomplete", "native_result": reward,
                               "lifecycle": str(lifecycle_path)}}
    if collected.get("technical_failure") or collected.get("status") in {"technical_failed", "blocked_adapter", "worker_failed"}:
        reward = {"status": "infrastructure_error", "y": None,
                  "evidence": {"reason": "rollout_incomplete", "collected_status": collected.get("status"), "native_after_shutdown": reward}}
    normal = collected.get("status") in {"record_complete", "record_complete_target_not_triggered", "complete"}
    result = {"identity": identity, "sample_id": task["sample_id"], "branch_id": branch_id, "seed": seed,
              "policy_version": policy_version, "status": "complete" if normal else collected.get("status", "unknown"),
              "environment_version": environment_version,
              "termination": collected.get("termination_reason", collected.get("termination")),
              "initial_state": initial, "task_reward": {"status": reward["status"], "y": reward.get("y", reward.get("task_success")),
                  "e": None, "evidence": reward.get("evidence", reward)}, "decisions": decisions, "coverage": coverage,
              "public_dialogue": str(attempt / "public_dialogue.jsonl"), "attempt_dir": str(attempt), "collected": collected}
    return save_native_branch(config, branchdir, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--branch-id", required=True)
    parser.add_argument("--node")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    config = read(args.config)
    config["_config_path"] = str(Path(args.config).resolve())
    config["execute"] = args.execute
    if not args.execute:
        print(json.dumps({"status": "plan_only", "task": args.task, "output": args.output,
                          "branch_id": args.branch_id, "seed": args.seed, "connections": 0}))
        return
    if config.get('nex'):
        from .local_docker_transport import verify_binding
        verify_binding(config, args.output)
    elif args.node or 'nodes_manifest' in config.get('docker', {}):
        from .docker_nodes import require_nodes, verify_local_identity
        node = next((n for n in require_nodes(config) if n["name"] == args.node), None)
        if node is None:
            raise PermissionError('Select a configured backbrain sandbox with --node')
        verify_local_identity(node)
        config["docker_bin"] = node["docker_binary"]
        config["_docker_node"] = node["name"]
        os.environ["DOCKER_HOST"] = node["docker_host"]
    try:
        from .watchdog import start as start_watchdog
        watchdog = start_watchdog(args.output, config['rollout'].get('no_progress_seconds', 1200))
        if config.get('predicate_sibling'):
            from .predicate_clock import install
            install(config,args.seed)
            if config.get("recovery_probe_teacher_audit") and config.get("sibling_cut"):
                from scripts.check_predicate_sibling import bind_recovery_probe
                bind_recovery_probe(Path(args.output))
            if config.get("historical_first_cut") and not config.get("sibling_cut"):
                from scripts.check_predicate_sibling import bind_historical_first_turn
                bind_historical_first_turn(config, Path(args.output))
        result = asyncio.run(run_branch(config, read(args.task), args.output, args.seed, branch_id=args.branch_id))
    except Exception as error:
        directory = Path(args.output).resolve()
        if directory.is_relative_to(ROOT):
            atomic(directory / "FAILED.json", {"error_type": type(error).__name__, "replay_allowed": False,
                                               "branch_id": args.branch_id, "at": time.time()})
        raise
    finally:
        if 'watchdog' in locals(): watchdog.set()
        directory = Path(args.output).resolve()
        if directory.is_relative_to(ROOT):
            cleanup = _CLEANUP_FINALIZER
            try:
                multi_owned = 0
                if (directory / 'multitask').exists():
                    from .multitask_runtime import cleanup_receipt
                    multi_owned = cleanup_receipt(directory)
                if cleanup:
                    for path in directory.rglob('environment_config.json'):
                        cleanup(read(path))
                # No task container may survive before dispatch releases its slot.
                ownership = list(directory.rglob('container_ownership/*.json'))
                proofs = [p for p in ownership if not p.name.endswith(('.removed.json', '.final_inspect.json'))]
                if config.get('docker', {}).get('cleanup_owned_containers_authorized'):
                    if any(not p.with_suffix('.removed.json').exists() for p in proofs):
                        raise RuntimeError('Not all owned task containers were removed')
                from .images import release_loaded_cache
                release_loaded_cache(config, directory)
                atomic(directory / 'PROCESS_FINISHED.json', {'cleanup_complete': True, 'at': time.time(),
                       'pid': os.getpid(), 'owned_containers': len(proofs) + multi_owned})
            except Exception as cleanup_error:
                atomic(directory / 'PROCESS_FINISHED.json', {'cleanup_complete': False, 'at': time.time(),
                       'error_type': type(cleanup_error).__name__})
                raise
    print(json.dumps({"branch_id": result["branch_id"], "status": result["status"], "output": args.output}))


if __name__ == "__main__":
    main()

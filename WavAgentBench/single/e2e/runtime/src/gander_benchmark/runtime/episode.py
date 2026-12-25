"""Run a packaged E2E sample with the original host lifecycle and user roles."""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import os
from pathlib import Path
import time

from .bootstrap import bind_runtime, digest
from .components import build_bundle, portable_frontend_boundary
from .components import DEFAULT_PLUGINS
from .contracts import load_factory
from .hooks import BeforeCleanupEvaluation, atomic_json, simulator_failure_reason
from .interaction_causal import extract_interaction
from .quiescence import draining_service_type, quiesce_episode


def _read(path):
    return json.loads(Path(path).read_text())


def resolve_behavior(metadata, script):
    """Resolve the published interaction before selecting an acceptance route.

    Packaged samples put ``behavior`` outside ``selection``; preserved selection
    records use ``behavior_id``. Disagreement must fail before any environment is
    created, rather than silently falling back to the original task evaluator.
    """
    selection = metadata.get("selection", metadata)
    candidates = {
        "sample.behavior": metadata.get("behavior"),
        "selection.behavior": selection.get("behavior"),
        "selection.behavior_id": selection.get("behavior_id"),
        "script.primary_interaction.type": (script.get("primary_interaction") or {}).get("type"),
    }
    present = {key: value for key, value in candidates.items() if value is not None}
    if (not present or any(not isinstance(value, str) or not value.strip()
                           for value in present.values())
            or len(set(present.values())) != 1):
        raise ValueError("Missing or inconsistent packaged interaction behavior: " + repr(present))
    return next(iter(present.values()))


def _relocate(value, root, original_root, exact_paths=None):
    if isinstance(value, dict):
        return {key: _relocate(child, root, original_root, exact_paths) for key, child in value.items()}
    if isinstance(value, list):
        return [_relocate(child, root, original_root, exact_paths) for child in value]
    if isinstance(value, str) and value in (exact_paths or {}):
        return str(exact_paths[value])
    if isinstance(value, str) and original_root and value.startswith(str(original_root) + "/"):
        return str(root / Path(value).relative_to(original_root))
    return value


def prepare_inputs(sample_dir, run_dir, package_root):
    """Private host staging; full source/checklist never mounted into either actor."""
    sample_dir, run_dir, root = map(lambda p: Path(p).resolve(), (sample_dir, run_dir, package_root))
    if not run_dir.is_relative_to(root):
        raise ValueError("Run output must be inside the benchmark release")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError("Run already has evidence; use a new explicit attempt, never replay automatically")
    metadata = _read(sample_dir / "sample.json")
    script = _read(sample_dir / "script.json")
    behavior = resolve_behavior(metadata, script)
    run_dir.mkdir(parents=True, exist_ok=True)
    row = copy.deepcopy(metadata.get("selection", metadata))
    row.setdefault("sample_id", sample_dir.name)
    row["behavior"] = behavior
    resources = _read(root / "runtime_resources.json")
    source = _relocate(_read(sample_dir / "original_source.json"), root, resources.get("built_package_root"))
    source_root = Path(resources.get("source_root", "environments/source_tree"))
    if not source_root.is_absolute():
        source_root = root / source_root
    exact_paths = {old: root / new for old, new in resources.get("external_asset_paths", {}).items()}
    source = _relocate(source, source_root, resources.get("source_path_prefix"), exact_paths)
    stage = run_dir / "input"
    task = stage / "samples" / row["sample_id"]
    task.mkdir(parents=True)
    source_path = stage / "original_source.json"
    atomic_json(source_path, source)
    old_hash = row.get("source_sha256")
    row.update(source_path=str(source_path), source_sha256=digest(source_path), environment=source["environment"])
    from gander_snapshot.common import object_hash
    row["environment_sha256"] = object_hash(row["environment"])
    row["source_image_mapping"] = {**row["source_image_mapping"], "source_sha256": row["source_sha256"]}
    for name in ("script.json", "rules.json", "native_acceptance.json"):
        path = sample_dir / name
        if not path.is_file():
            raise FileNotFoundError("Packaged sample lacks " + name)
        value = _read(path)
        if name == "script.json":
            from gander_chitchat import attach
            value = attach(value, "benchmark_e2e", row["sample_id"], package_root=root)
        atomic_json(task / name, value)
    atomic_json(stage / "provenance.json", {"packaged_source_sha256": digest(sample_dir / "original_source.json"),
        "source_selection_sha256": old_hash, "runtime_source_sha256": row["source_sha256"],
        "source_path_relocation_only": True,
        "behavior": behavior, "behavior_resolution": "validated_published_metadata_and_script_v1"})
    return row, stage


async def run_sample(sample_dir, run_dir, *, package_root, runtime_config=None):
    """Collect, evaluate native acceptance before cleanup, then score interaction.

    Call in a fresh Python process. No model request is issued until all static
    resources, source hashes and fresh environment checks have passed.
    """
    config = dict(runtime_config or {})
    from .technical_retry import (VERSION as RETRY_VERSION, settings as retry_settings,
                                  validate_fallback, backend_failure_reason)
    retry_options = retry_settings(config)
    retry_dependencies = validate_fallback(retry_options) if retry_options["enabled"] else {}
    from ..service_config import api_key, responses_url, qwen_http_url, reject_inline_credentials
    reject_inline_credentials(config)
    # Fail before staging or creating containers when operator configuration is absent.
    api_key(config.get("api_key_env", "QWEN_API_KEY"))
    responses_url(config.get("responses_url"))
    judge_url = qwen_http_url(config.get("qwen_base_http_api_url"))
    runtime = bind_runtime(package_root, runtime_config=config)
    sample_dir, run_dir = Path(sample_dir).resolve(), Path(run_dir).resolve()
    row, stage = prepare_inputs(sample_dir, run_dir, package_root)
    attempt = run_dir / "attempt"
    plugins = config.get("plugins", {})
    notes_enabled = config.get("literal_notes", True)
    if not isinstance(notes_enabled, bool):
        raise ValueError("literal_notes must be a boolean")
    fast_sim_enabled = config.get("fast_simulator", True)
    if not isinstance(fast_sim_enabled, bool):
        raise ValueError("fast_simulator must be a boolean")
    note_managers = {}
    if notes_enabled:
        from . import literal_notes
        literal_notes.install_backend_reader(note_managers)
    if fast_sim_enabled:
        from . import fast_simulator
    atomic_json(run_dir / "system_under_test.json", {
        "plugins": {**DEFAULT_PLUGINS, **plugins},
        "component_options": config.get("component_options", {}),
        "speech": config.get("speech"),
        "reference_simulator": ("stateless_decoupled_merged_qwen3.8-max"
                                if fast_sim_enabled else "frozen_codex_app_server_qwen3.8-max"),
        "fast_simulator": {
            "enabled": fast_sim_enabled,
            "version": fast_simulator.VERSION if fast_sim_enabled else None,
            "implementation_sha256": (digest(Path(__file__).with_name("fast_simulator.py"))
                                      if fast_sim_enabled else None),
            "verify_always_llm": True if fast_sim_enabled else None,
            "timers_preserved": True if fast_sim_enabled else None,
        },
        "technical_retry": {"version": RETRY_VERSION, **retry_options,
                            "dependency_hashes": retry_dependencies,
                            "implementation_hashes": {
                                name: digest(Path(__file__).with_name(name))
                                for name in ("technical_retry.py", "simulator_retry.py")}},
        "literal_notes": {"enabled": notes_enabled,
            "version": literal_notes.VERSION if notes_enabled else None},
        "model_service": {"api_key_env": config.get("api_key_env", "QWEN_API_KEY"),
                          "credential_value_saved": False},
        "cancellation_acceptance": {
            "enabled": row.get("behavior") == "CANCEL_TASK",
            "protocol": "cancel-teacher-live-quiet-v1",
            "implementation_sha256": digest(Path(__file__).with_name("cancellation_teacher.py")),
            "quiet_seconds": 30,
            "original_task_tests_superseded_only_for_cancellation": True},
        "runtime_manifest": runtime.runtime_manifest(),
    })
    def create_backend(env, trace, **kwargs):
        if notes_enabled:
            note_managers[str(Path(env["run_dir"]).resolve())] = literal_notes.LiteralNotes(env)
        return build_bundle(env, trace, plugins=plugins,
            component_options=config.get("component_options"), speech=config.get("speech"), **kwargs)
    runtime.create_backend = create_backend
    runtime.frontend_boundary = portable_frontend_boundary
    simulators = []
    if fast_sim_enabled:
        fast_simulator.install(
            runtime,
            model_name=config.get("reference_model", "qwen3.8-max"),
            runtime_config=config,
        )
    runtime.E2EServiceTurnClient = draining_service_type(runtime.E2EServiceTurnClient)
    base_simulator = runtime.E2ESimulator
    if notes_enabled:
        runtime.E2EServiceTurnClient = literal_notes.service_type(runtime.E2EServiceTurnClient, note_managers)
        base_simulator = literal_notes.simulator_type(base_simulator, note_managers)
    if retry_options["enabled"]:
        from .simulator_retry import install as install_local_recovery
        base_simulator = install_local_recovery(runtime, base_simulator, retry_options)
    class RegisteredSimulator(base_simulator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            simulators.append(self)
    runtime.E2ESimulator = RegisteredSimulator
    if plugins.get("harness", DEFAULT_PLUGINS["harness"]) != DEFAULT_PLUGINS["harness"]:
        from .cancellation import SemanticCancellationEvidence
        runtime.CancellationEvidence = SemanticCancellationEvidence

    # Native tests receive the real still-live environment, never an inference
    # from a completion utterance or a partial exported filesystem snapshot.
    if row.get("behavior") == "CANCEL_TASK":
        from .cancellation_teacher import install as install_cancellation, evaluate as evaluate_cancellation
        install_cancellation(runtime)
        evaluator = evaluate_cancellation
    else:
        evaluator = load_factory(config.get("native_evaluator", "gander_benchmark.evaluation:evaluate"))
    from gander_benchmark.judging import make_judge
    judge_key = api_key(config.get("api_key_env", "QWEN_API_KEY"))
    evaluation_context = {"judge": make_judge(api_key_env=config.get("api_key_env", "QWEN_API_KEY"),
                                             base_url=judge_url)}
    if judge_key:
        evaluation_context["judge_config"] = {"transport": "dashscope", "model": "qwen3.8-max",
            "api_key": judge_key, "base_url": judge_url}
    evaluation_context.update(config.get("evaluation_context", {}))
    hook = BeforeCleanupEvaluation(sample_dir, evaluator, extra_context=evaluation_context)
    loop = asyncio.get_running_loop()
    original_snapshot = runtime.snapshot_environment
    def quiescent_snapshot(bundle, destination):
        future = asyncio.run_coroutine_threadsafe(quiesce_episode(simulators, bundle), loop)
        try:
            future.result(timeout=180)
        except Exception as error:
            future.cancel()
            failure = RuntimeError("Episode writers did not stop before native evaluation")
            failure.unsafe_to_evaluate = True
            raise failure from error
        return original_snapshot(bundle, destination)
    runtime.snapshot_environment = hook.wrap(quiescent_snapshot)

    base_adapter = runtime.LiveAdapter
    class FailureAwareAdapter(base_adapter):
        async def deliver(self, request):
            if notes_enabled:
                self.literal_notes = note_managers[str(Path(self.config["run_dir"]).resolve())]
                return await literal_notes.deliver_with_notes(self, request, super().deliver)
            return await super().deliver(request)

        def finish_collection(self, request=None, *, origin="harness"):
            reason = simulator_failure_reason(self.state.data)
            if not reason and retry_options["enabled"]:
                reason = backend_failure_reason(self.bundle)
            if reason and self.state.active() and not self.completion_sent:
                self.completion_sent = True
                self.trace("technical_stop", actor="harness", reason_code=reason,
                           whole_episode_restarted=False)
                return self.emit("infrastructure_error", code=reason)
            return super().finish_collection(request, origin=origin)
    runtime.LiveAdapter = FailureAwareAdapter

    collection_config = {**config, "output_dir": str(stage), "reference_model": "qwen3.8-max"}
    def update(status, directory, **fields):
        atomic_json(run_dir / "status.json", {"status": status, "sample_id": row["sample_id"],
            "attempt_dir": str(directory), "at": time.time(), **fields})
    result = await runtime.episode(collection_config, row, attempt, update)
    result["task_evaluation"] = hook.result or {"status": "not_run_environment_unavailable", "task_success": None}
    result["task_success_evaluated"] = hook.result is not None and hook.result.get("status") == "ok"
    result["checklist_evaluation"] = {"status": "not_run"}
    if (attempt / "state.json").is_file():
        try:
            window = extract_interaction(attempt, _read(sample_dir / "script.json"),
                                         sample_dir=sample_dir, package_root=package_root)
        except Exception as error:
            window = {"status": "interaction_evidence_error", "error_type": type(error).__name__,
                      "error": str(error)}
            result["checklist_evaluation"] = {"status": "evaluator_error", "accuracy": None,
                                              "error": "interaction evidence is missing or inconsistent"}
        atomic_json(attempt / "evaluation/interaction_window.json", window)
        if window["status"] == "interaction_evidence_error":
            result["checklist_evaluation"] = {
                "status": "evaluator_error", "accuracy": None,
                "error": window.get("reason") or window.get("error") or "incomplete main interaction evidence",
            }
            atomic_json(attempt / "evaluation/checklist_result.json", result["checklist_evaluation"])
        checker_ref = config.get("checklist_evaluator", "gander_benchmark.judging:score_checklist")
        if checker_ref and window["status"] != "interaction_evidence_error":
            checker = load_factory(checker_ref)
            try:
                checked = checker({"sample_dir": str(sample_dir), "run_dir": str(attempt),
                    "checklist": _read(sample_dir / "checklist.json"), "interaction": window,
                    "judge_model": "qwen3.8-max", **config.get("checklist_context", {})})
                if inspect.isawaitable(checked):
                    checked = await checked
                result["checklist_evaluation"] = checked
            except Exception as error:
                result["checklist_evaluation"] = {"status": "evaluator_error", "accuracy": None,
                    "error_type": type(error).__name__, "error": str(error)}
            atomic_json(attempt / "evaluation/checklist_result.json", result["checklist_evaluation"])
    result["scores_generated"] = (result["task_success_evaluated"]
        or result["checklist_evaluation"].get("status") == "ok"
        or bool((result.get("interaction_experience") or {}).get("scored_reply_count")))
    atomic_json(attempt / "summary.json", result)
    update(result["status"], attempt)
    return result

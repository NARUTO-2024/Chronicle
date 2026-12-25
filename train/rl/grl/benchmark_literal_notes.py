"""Formal benchmark literal attachments with the existing RL speech boundary.

The benchmark owns catalog selection, prompts, tools, publication, receipts and
evaluator validation.  This adapter only connects its publication boundary to
RL's already-authorized user-audio / frontend-text transport.  Importing it does
not create services, containers or accelerator contexts.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "benchmark/CVPR-2027/CVPR-becnhmark"
VERSION = "grl-benchmark-literal-notes-v1"
DELIVERY_HOOK_CONTRACT = "after_user_audio_before_native_send-v1"


def _root(value=None):
    root = Path(value or DEFAULT_ROOT).resolve()
    if root.name == "src":
        root = root.parent
    if not (root / "src/gander_benchmark/runtime/literal_notes.py").is_file():
        raise ValueError("Formal benchmark literal-note implementation is unavailable")
    return root


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(path, name):
    path = Path(path)
    key = "_grl_official_" + name + "_" + _digest(path)
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(key, None)
            raise
    return sys.modules[key]


def load_contract(benchmark_root=None):
    root = _root(benchmark_root)
    return _load(root / "src/gander_benchmark/runtime/literal_notes.py", "literal_notes")


def provenance(benchmark_root=None):
    root = _root(benchmark_root)
    official = load_contract(root)
    files = ("src/gander_benchmark/runtime/literal_notes.py",
             "src/gander_benchmark/runtime/episode.py",
             "src/gander_benchmark/evaluation/literal_note_context.py")
    return {"adapter_version": VERSION, "benchmark_root": str(root),
            "version": official.VERSION,
            "source_sha256": {name: _digest(root / name) for name in files},
            "prompt_sha256": {name: hashlib.sha256(getattr(official, name).encode()).hexdigest()
                              for name in ("SYSTEM_POLICY", "GENERATE_POLICY", "VERIFY_POLICY")},
            "delivery_hook_contract": DELIVERY_HOOK_CONTRACT,
            "audio_adaptation": "existing_rl_user_tts_then_trusted_text_binding_without_asr",
            "frontend_output_transport": "unchanged",
            "publication": "after_successful_user_audio_preparation_before_native_frontend_input",
            "evaluator_visibility": "accepted_input_receipts_only_never_model_input"}


def _bind_simulator_service(simulator, service):
    """Bind AST-reused official methods to the final process-local service.

    The lifecycle adapter compiles official class definitions into a private
    namespace. Updating runtime.E2EServiceTurnClient alone cannot update those
    methods' globals, unlike the benchmark's original module-level assignment.
    """
    namespaces = {}
    for cls in simulator.__mro__:
        for method in vars(cls).values():
            if isinstance(method, (staticmethod, classmethod)):
                method = method.__func__
            if not inspect.isfunction(method) or "E2EServiceTurnClient" not in method.__code__.co_names:
                continue
            namespace = method.__globals__
            prior = namespace.get("E2EServiceTurnClient")
            if not isinstance(prior, type) or not issubclass(service, prior):
                raise ValueError("Unexpected official simulator service binding")
            namespaces[id(namespace)] = namespace
    if not namespaces:
        raise ValueError("Official simulator has no auditable service-construction binding")
    for namespace in namespaces.values():
        namespace["E2EServiceTurnClient"] = service
    return len(namespaces)


async def deliver_with_notes(adapter, request, original):
    """Keep official acceptance/error flow; publish at RL's explicit audio hook.

    The regular benchmark wraps SpeechFrontend.send_audio after TTS/ASR.  RL
    intentionally binds the simulator text while the Thinker hears its TTS
    audio.  Its explicit hook is the corresponding boundary, with no extra ASR,
    synthesis or modifications to the generated utterance.
    """
    notes = adapter.literal_notes
    notes.prepare_delivery(request, adapter.state)
    frontend = adapter.frontend
    if getattr(frontend, "_grl_user_delivery_hook_contract", None) != DELIVERY_HOOK_CONTRACT:
        raise ValueError("RL frontend lacks the after-audio literal-note delivery contract")
    if getattr(frontend, "_grl_literal_note_delivery_active", False):
        raise ValueError("Concurrent literal-note user deliveries are not permitted")
    previous_hook = getattr(frontend, "_before_native_user_delivery", None)
    native_send = frontend.send_user
    activated = False

    async def activate_after_audio(text, *, turn_id, environment_ref=""):
        nonlocal activated
        if turn_id != request["delivery_id"] or text != request["text"]:
            raise ValueError("Literal-note delivery text or identifier changed")
        cached = frontend.audio_by_turn.get(turn_id)
        if not isinstance(cached, (tuple, list)) or len(cached) != 2 or cached[1] != text or not cached[0]:
            raise ValueError("Literal-note publication requires the matching prepared user audio")
        if previous_hook is not None:
            outcome = previous_hook(text, turn_id=turn_id, environment_ref=environment_ref)
            if inspect.isawaitable(outcome):
                await outcome
        # Revalidate after any existing hook; it cannot broaden the pending
        # plan or silently replace its utterance while preparing delivery.
        notes.prepare_delivery(request, adapter.state)
        notes.audit("rl_user_audio_prepared", delivery_id=turn_id,
                    user_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    input_transport="tts_audio_with_original_trusted_simulator_text",
                    asr_performed=False)
        await asyncio.to_thread(notes.activate, request, adapter.state)
        activated = True

    async def send_and_record(text, *, turn_id, environment_ref=""):
        if turn_id != request["delivery_id"] or text != request["text"]:
            raise ValueError("Literal-note send differs from its accepted delivery")
        receipt = await native_send(text, turn_id=turn_id, environment_ref=environment_ref)
        if not activated:
            raise ValueError("Frontend did not invoke its promised before-delivery audio hook")
        notes.input_accepted(request, adapter.state, receipt)
        return receipt

    frontend._grl_literal_note_delivery_active = True
    frontend._before_native_user_delivery = activate_after_audio
    frontend.send_user = send_and_record
    try:
        return await original(request)
    finally:
        frontend.send_user = native_send
        frontend._before_native_user_delivery = previous_hook
        frontend._grl_literal_note_delivery_active = False


def install_benchmark_literal_notes(runtime, *, benchmark_root=None, expected_provenance=None):
    """Install after the final bundle factory and lifecycle/experience adapters.

    One branch per process is the existing runtime contract.  The official
    backend reader deliberately rejects a second installation in one process.
    No source benchmark files or frozen collector files are modified.
    """
    root = _root(benchmark_root)
    metadata = provenance(root)
    if expected_provenance is not None and expected_provenance != metadata:
        raise ValueError("Pinned benchmark literal-note source/prompt contract changed")
    installed = getattr(runtime, "_grl_benchmark_literal_notes", None)
    if installed is not None:
        if installed["provenance"] != metadata:
            raise ValueError("Literal-note contract changed after installation")
        return installed
    lifecycle = getattr(runtime, "_grl_benchmark_lifecycle", {})
    if lifecycle.get("status") != "installed" or lifecycle.get("pipeline") != "e2e":
        raise ValueError("Literal notes require the installed benchmark E2E simulator")
    if not getattr(runtime, "_grl_benchmark_experience", None):
        raise ValueError("Install benchmark experience before literal notes")
    official = load_contract(root)
    managers = {}
    official.install_backend_reader(managers)
    base_factory = runtime.create_backend

    def create_backend(env, trace, **kwargs):
        if provenance(root) != metadata:
            raise ValueError("Benchmark literal-note source changed before episode creation")
        key = str(Path(env["run_dir"]).resolve())
        if key in managers:
            raise ValueError("Literal-note environment already has an episode manager")
        managers[key] = official.LiteralNotes(env)
        return base_factory(env, trace, **kwargs)

    runtime.create_backend = create_backend
    runtime.E2EServiceTurnClient = official.service_type(runtime.E2EServiceTurnClient, managers)
    service_bindings = _bind_simulator_service(runtime.E2ESimulator, runtime.E2EServiceTurnClient)
    runtime.E2ESimulator = official.simulator_type(runtime.E2ESimulator, managers)
    base_adapter = runtime.LiveAdapter

    class NotesAdapter(base_adapter):
        async def deliver(self, request):
            self.literal_notes = managers[str(Path(self.config["run_dir"]).resolve())]
            return await deliver_with_notes(self, request, super().deliver)

    runtime.LiveAdapter = NotesAdapter
    record = {"status": "installed", "pipeline": "e2e", "provenance": metadata,
              "official_components": ["LiteralNotes", "service_type", "simulator_type",
                                      "install_backend_reader", "publish_exact_notes", "e2e_context"],
              "official_service_namespaces_bound": service_bindings,
              "rl_adaptation": "explicit after-user-audio before-native-send hook only"}
    previous_manifest = runtime.runtime_manifest
    runtime.runtime_manifest = lambda: {**previous_manifest(), "rl_literal_notes": record}
    runtime._grl_benchmark_literal_notes = record
    runtime._grl_literal_note_managers = managers
    return record


def evaluator_context(attempt, sample_id, delivery_id, allowed_delivery_ids, *, benchmark_root=None,
                      expected_user_text=None):
    """Official evaluator-only mapping at an explicit accepted input boundary.

    Caller must select the current or latest already consumed USER delivery and
    provide only delivery IDs present in that model prefix.  Never use final
    published.json or planned/staged notes.  Return (context, evidence_hashes),
    exactly as the formal benchmark does, for the judge payload only.
    """
    root = _root(benchmark_root)
    official = _load(root / "src/gander_benchmark/evaluation/literal_note_context.py", "literal_note_context")
    context, hashes = official.e2e_context(attempt, sample_id, delivery_id, allowed_delivery_ids)
    receipt = Path(attempt) / "literal_notes/deliveries" / (delivery_id + ".json")
    if expected_user_text is not None and receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["user_text_sha256"] != hashlib.sha256(expected_user_text.encode()).hexdigest():
            raise ValueError("Literal-note accepted text differs from the model's actual user input")
    return context, hashes


def attach_evaluator_context(decision, attempt, sample_id, root=None):
    """Return a decision with private judge evidence; never modify its prefix.

    ``literal_note_boundary`` is recorded at generation by the frontend's actual
    trusted-turn binding, not inferred from TTS jobs, queued inputs, filenames,
    wall-clock times or the episode's final state.
    """
    boundary = decision.get("literal_note_boundary")
    if not isinstance(boundary, dict):
        raise ValueError("Decision lacks its consumed-user literal-note boundary")
    identifiers = boundary.get("consumed_user_delivery_ids")
    latest = boundary.get("latest_user_delivery_id")
    if (not isinstance(identifiers, list) or not identifiers
            or any(not isinstance(item, str) or not item for item in identifiers)
            or len(set(identifiers)) != len(identifiers) or latest != identifiers[-1]):
        raise ValueError("Literal-note boundary must contain ordered unique consumed user deliveries")
    event = decision["input_event"]
    expected_text = None
    if event["source"] == "user":
        if event["input_id"] != latest:
            raise ValueError("Current USER input differs from the latest consumed note delivery")
        history = decision["prefix"]["context"]["public_and_delivered_history"]
        if not history or history[-1].get("role") != "user":
            raise ValueError("Current USER literal-note boundary lacks its actual model input")
        content = history[-1].get("content")
        if isinstance(content, str):
            expected_text = content
        elif isinstance(content, list):
            expected_text = "\n".join(part.get("text", "") for part in content
                if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"))
        else:
            raise ValueError("Unsupported current USER input content")
    elif event["source"] not in ("backend", "backbrain"):
        raise ValueError("Literal-note local judging requires a USER or BACKEND boundary")
    context, hashes = evaluator_context(attempt, sample_id, latest, identifiers,
        benchmark_root=root, expected_user_text=expected_text)
    evidence = {"boundary": copy.deepcopy(boundary), "source_sha256": hashes,
                "benchmark_source_sha256": provenance(root)["source_sha256"],
                "visibility": "evaluator_only; never added to frontend model input"}
    result = dict(decision)
    expected_fields = {"literal_attachment_evidence": evidence}
    if context is not None:
        expected_fields["literal_attachments_evaluator_only"] = context
    for name in ("literal_attachment_evidence", "literal_attachments_evaluator_only"):
        if name in result and result[name] != expected_fields.get(name):
            raise ValueError("Previously attached literal-note evidence changed")
    result.update(expected_fields)
    return result

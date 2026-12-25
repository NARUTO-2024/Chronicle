"""Bind the frozen runtime to this release without touching its source project.

One episode must run in one OS process. All module rebinding below applies only
to this release's vendored imports in that process; there is no in-place edit of
the original collection runtime or of the benchmark's source container image.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

_BOUND_ROOT = None


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_resource(root, value):
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path.resolve() if path.is_absolute() else (Path(root) / path).resolve()


def load_resources(package_root):
    root = Path(package_root).resolve()
    path = root / "runtime_resources.json"
    if not path.is_file():
        raise FileNotFoundError("Missing runtime_resources.json")
    resources = json.loads(path.read_text())
    resources["vendor_root"] = str(resolve_resource(root, resources.get("vendor_root", "vendor/gander_e2e")))
    return resources


def verify_packaged_code(root, resources):
    """No validation step reaches back into the original project checkout."""
    manifest = resources.get("vendor_manifest", "provenance/vendor_manifest.json")
    path = resolve_resource(root, manifest)
    if not path.is_file():
        raise FileNotFoundError("Packaged runtime SHA256 manifest is missing: " + str(path))
    value = json.loads(path.read_text())
    files = value.get("files", value)
    if isinstance(files, list):
        files = {item["path"]: item["sha256"] for item in files}
    if not isinstance(files, dict) or not files:
        raise ValueError("Empty packaged runtime manifest")
    for name, expected in files.items():
        if isinstance(expected, dict):
            expected = expected["sha256"]
        target = resolve_resource(root, name)
        if not target.is_relative_to(root) or digest(target) != expected:
            raise ValueError("Packaged runtime changed: " + name)
    return {"source_files_verified": len(files), "scope": "release vendored files", "files": files}


def image_resolver(resources, *, archive_fallback=None, archive_available=None):
    """A tag may move; only the frozen config digest is accepted as equivalent."""
    images = resources["images"]

    def ensure_image(docker, ident, state_root):
        if ident not in images:
            raise ValueError("Image has no frozen release declaration: " + ident)
        image = images[ident]
        expected = image["config_digest"]
        if not expected.startswith("sha256:"):
            raise ValueError("Image needs a full frozen config digest")
        actual = docker.inspect_image(expected)
        reused = actual is not None
        reference = image.get("reference")
        if actual is None and archive_fallback and archive_available and archive_available(ident):
            # The packaged archive is verified against the same frozen digest.
            # A registry round trip adds no evidence when those bytes are local.
            return archive_fallback(docker, ident, state_root)
        if actual is None and reference and not image.get("local_only", False):
            # No renamed generic image or latest fallback. Registry credentials
            # are provided through the normal external Docker configuration.
            try:
                docker("pull", reference, timeout=7200)
                actual = docker.inspect_image(reference)
            except Exception:
                if archive_fallback:
                    return archive_fallback(docker, ident, state_root)
                raise
        if actual is None and archive_fallback:
            return archive_fallback(docker, ident, state_root)
        if actual is None:
            raise RuntimeError("Frozen image unavailable: " + ident + "; load the declared OCI archive or original image")
        if actual.get("Id") != expected:
            raise ValueError("Original image reference no longer matches frozen config digest: " + str(reference))
        return {"image_id": expected, "archive_id": ident, "reused_local_image": reused,
                "source_reference": reference, "probe": image.get("probe", {}),
                "frozen_identity_verified": True}
    return ensure_image


def _patch_engine_docker(original, package_root):
    base = original.Docker
    evaluator = Path(__file__).resolve().parents[1] / "evaluation/structured.py"

    class EvaluationDocker(base):
        def __call__(self, *args, **kwargs):
            if (len(args) == 3 and args[0] == "cp"
                    and Path(str(args[1])).name == "_business_engine.py"
                    and str(args[2]).endswith(":/opt/session-business-engine.py")):
                source = Path(args[1]).read_text()
                marker = '                else:raise ValueError("Unknown trusted operation")'
                if source.count(marker) != 1:
                    raise ValueError("Frozen engine trusted operation entry changed")
                extension = '''                elif req["op"] == "native_evaluate":
                    import importlib.util
                    spec=importlib.util.spec_from_file_location("session_native_evaluator", "/opt/session-native-evaluator.py")
                    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
                    value=module.evaluate_live_engine(engine,req["source"],req.get("termination"),req.get("judge_config"))
'''
                patched = self.run_dir / "private_trace/business_engine.with_native_evaluation.py"
                patched.parent.mkdir(parents=True, exist_ok=True)
                patched.write_text(source.replace(marker, extension + marker))
                container = str(args[2]).split(":", 1)[0]
                super().__call__("cp", str(evaluator), container + ":/opt/session-native-evaluator.py")
                # Trusted verifier helpers only; these are not mounted into actors.
                for name in ("tau_semantic", "toolsandbox_revision"):
                    super().__call__("cp", str(evaluator.with_name(name + ".py")),
                                     container + ":/opt/session_" + name + ".py")
                args = ("cp", str(patched), args[2])
            return super().__call__(*args, **kwargs)
    original.Docker = EvaluationDocker


def bind_runtime(package_root, *, runtime_config=None):
    global _BOUND_ROOT
    root = Path(package_root).resolve()
    if _BOUND_ROOT is not None:
        raise RuntimeError("Use a new OS process for each episode; runtime is already bound")
    resources = load_resources(root)
    verified = verify_packaged_code(root, resources)
    vendor = Path(resources["vendor_root"])
    for name in ("gander_e2e", "gander_snapshot", "snapshot_runtime", "gander_sim"):
        old = sys.modules.get(name)
        if old is not None:
            file = getattr(old, "__file__", None)
            if not file or not Path(file).resolve().is_relative_to(vendor):
                raise RuntimeError("Refusing mixed old/new runtime imports: " + name)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(vendor), str(vendor / "vendor"), str(vendor / "vendor/gander_runtime"),
                   str(vendor / "vendor/minicpm_ft"), str(vendor / "vendor/service")]
    common = importlib.import_module("gander_snapshot.common")
    common.PROJECT_ROOT = root
    original = importlib.import_module("gander_snapshot.backend_adapter")
    original.PROJECT_ROOT = vendor
    original.VENDOR = vendor / "vendor"
    original.SOURCE_ROOT = resolve_resource(root, resources.get("source_root", "environments/source_tree"))
    original.verify_vendor = lambda: {k: v for k, v in verified.items() if k != "files"}

    old_read_json = original.read_json
    codex_value = os.environ.get("GANDER_CODEX_BINARY") or resources.get("codex_binary")
    def read_json(path):
        if str(path).endswith("gander_text_rollout_handoff/reports/codex_install.json"):
            if not codex_value:
                raise RuntimeError("Set GANDER_CODEX_BINARY to the frozen Codex 0.163.0 binary")
            binary = resolve_resource(root, codex_value)
            return {"binary": str(binary), "version": "0.163.0", "sha256": resources["codex_sha256"]}
        if Path(path).name == "portable_python_receipt.json" and resources.get("portable_python_receipt"):
            record = old_read_json(resolve_resource(root, resources["portable_python_receipt"]))
            for field in ("archive", "python_root", "loader"):
                record[field] = str(resolve_resource(root, record[field]))
            return record
        if Path(path).name == "skopeo_receipt.json" and resources.get("skopeo_receipt"):
            record = old_read_json(resolve_resource(root, resources["skopeo_receipt"]))
            record["executable"] = str(resolve_resource(root, record["executable"]))
            record["artifacts"] = {str(resolve_resource(root, key)): value
                                   for key, value in record["artifacts"].items()}
            return record
        return old_read_json(path)
    original.read_json = read_json
    helpers = [resolve_resource(root, name) for name in resources.get("helper_roots", [])]
    def pinned_helper(path):
        target = Path(path).resolve()
        if not target.exists() or not any(target.is_relative_to(base) for base in helpers):
            raise original.AdapterBlocked("Immutable helper is missing or outside declared helper_roots")
        return target
    original.pinned_helper = pinned_helper

    archive_fallback = None
    archive_available = None
    if resources.get("image_archive"):
        original.ARCHIVE = resolve_resource(root, resources["image_archive"])
        archive_fallback = original._ensure_image
        archive_available = lambda ident: all((original.ARCHIVE / "oci" / ident / name).is_file()
                                              for name in ("index.json", "oci-layout"))
    original._ensure_image = image_resolver(resources, archive_fallback=archive_fallback,
                                           archive_available=archive_available)
    office_id = resources.get("office_image_id")
    if not office_id:
        matches = [key for key, value in resources["images"].items()
                   if value.get("reference") == original.OFFICE]
        if len(matches) != 1:
            raise ValueError("Declare the frozen office_image_id used by observer actors")
        office_id = matches[0]
    original._office_id = lambda docker, state_root: original._ensure_image(docker, office_id, state_root)["image_id"]

    def office_instructions(source):
        fields = source["original_task"]["original_requirements"]
        intros = resources.get("office_app_intros")
        if isinstance(intros, dict):
            intros = [intros[name] for name in ("calendar", "excel", "ocr", "pdf", "shell", "word", "email", "llm")]
        if not isinstance(intros, list) or len(intros) != 8:
            raise ValueError("Release needs the eight original Office application intros")
        return (f"Today is {fields['date']} ({fields['weekday']}). The current time is {fields['time']}. "
                f"You are an AI assistant for user {fields['username']}.\n"
                "Original task files are in /testbed/data; list that directory if filenames are unknown. "
                "The original installed application implementations are in /apps and can be invoked through native commands.\n"
                "Installed original applications:\n" + "\n".join("- " + text for text in intros))
    original.office_native_instructions = office_instructions
    _patch_engine_docker(original, root)

    config = dict(runtime_config or {})
    from ..service_config import api_key, responses_url, reject_inline_credentials
    reject_inline_credentials(config)
    def api_kwargs(_script=None):
        if _script is not None:
            raise ValueError("Credential scripts are unsupported; configure api_key_env")
        key_name = config.get("api_key_env", "QWEN_API_KEY")
        return {"api_key": api_key(key_name), "min_interval": config.get("api_min_interval", 1.0),
                "upstream_url": responses_url(config.get("responses_url"))}
    original.load_api_kwargs = api_kwargs
    runtime = importlib.import_module("gander_e2e.runtime")
    runtime.ROOT = vendor
    # These module-level prompt constants were imported after writable-root
    # rebinding; prompt content remains the frozen release's content.
    service_turn = importlib.import_module("gander_snapshot.service_turn")
    service_turn.PROMPTS = vendor / "prompts/e2e_v6"
    adapter_files = {str(path.relative_to(root)): digest(path)
                     for path in (root / "src/gander_benchmark/runtime").glob("*.py")}
    runtime_files = {**verified["files"], **adapter_files}
    runtime.runtime_manifest = lambda: {"files": runtime_files,
        "fingerprint": common.object_hash(runtime_files),
        "lifecycle_policy": runtime.POLICY_VERSION,
        "interaction_experience_protocol": runtime.experience.VERSION,
        "whole_episode_retries": False, "outer_episode_budget": None,
        "release_hook": "native-evaluation-before-cleanup-v1"}
    from gander_chitchat import install as install_chitchat
    install_chitchat(runtime)
    _BOUND_ROOT = root
    return runtime


def inspect_runtime(package_root):
    """Offline package check; does not import model clients or contact Docker."""
    root = Path(package_root).resolve()
    resources = load_resources(root)
    checked = verify_packaged_code(root, resources)
    required = ["gander_e2e/runtime.py", "gander_e2e/user_completion.py",
                "gander_snapshot/backend_adapter.py", "gander_snapshot/service_turn.py",
                "vendor/gander_sim/e2e_v6/runner.py", "vendor/snapshot_runtime/_business_engine.py"]
    missing = [name for name in required if not (Path(resources["vendor_root"]) / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing runtime modules: " + ", ".join(missing))
    return {"status": "ok", "verified_runtime_files": checked["source_files_verified"],
            "image_count": len(resources["images"]), "model_called": False, "docker_started": False}

"""Offline source preparation from declared sandbox configuration buckets.

This module never starts environments, verifies task execution or calls models.
Missing host files are acceptable: available environment/configuration metadata
remains usable evidence, explicitly labelled as such. Upstream task instructions,
dialogues, generated scripts and evaluator contracts are never model evidence.
"""
from __future__ import annotations

from collections import OrderedDict
import ast
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import threading
import tomllib
from typing import Any, Iterable
import xml.etree.ElementTree as ET
import zipfile

from .assets import extract_file


_PRIVATE_PARTS = {".ssh", ".aws", ".azure", ".config", ".credentials", ".git",
                  ".codex", "credentials", "secrets", "node_modules", "site-packages"}
_PRIVATE_NAME = re.compile(r"credential|secret|api[_-]?key|private[_-]?key|token(?:[._-]|$)|^id_(?:rsa|ed25519)|\.(?:pem|key|p12|pfx)$", re.I)
_FORBIDDEN_MATERIAL = re.compile(r"(?:^|[/_.-])(?:gold|oracle|ground[_-]?truth|reference_patch|test_patch|evaluation|evaluator|persona|rules|instruction[s]?|problem_statement|original_session|oracle_session|trajectory|trajectories|transcript|user_simulation|canonical_goals|intents|generated_scripts?)(?:$|[/_.-])", re.I)
_SIMULATOR_PATH = re.compile(r"(?:^|[/_.-])(?:user[-_]server|user[-_]simulator|user[-_]simulation)(?:$|[/_.-])", re.I)
_UPSTREAM_ISSUE_FILE = re.compile(r"^(?:issue|problem|request)[_-]?\d+\.(?:md|txt|rst)$", re.I)
_RUNTIME_CONTROL_NAMES = {"repo_exec_server.py", "seal-dns.sh", "synthesize_buggy_state.py"}
_PROJECT_CODE_SUFFIXES = {".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".go", ".rs",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".java", ".rb", ".php", ".swift", ".scala", ".kt",
    ".kts", ".cs", ".m", ".mm", ".lua", ".r", ".ex", ".exs", ".erl", ".hs", ".clj", ".cljs",
    ".vue", ".svelte", ".sh", ".bash", ".sql"}
_INITIAL_PROJECT_PROVENANCE = {"initial_environment_snapshot", "image_export", "docker_copy_mapping"}
_CREDENTIAL = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b")
_SECRET_ASSIGNMENT = re.compile(r"(?im)((?:api[_-]?key|access[_-]?token|secret[_-]?key|password)\s*[:=]\s*)([^\s,;]+)")
_REPOSITORY_FIELDS = {"repo", "repository", "repository_url", "repo_url", "base_commit", "base_commit_hash",
                      "language", "programming_language", "repo_language"}
_ENVIRONMENT_FIELDS = _REPOSITORY_FIELDS | {
    "kind", "domain", "description", "capabilities", "workspace", "working_directory", "architecture",
    "image", "docker_image", "docker_image_from_dataset", "network_mode", "agent_user", "factory",
    "docker_required", "communication_mode", "solo_mode", "materialization_clock"}
_EXCLUDED_KEYS = {
    "sandbox", "task", "tasks", "original_task", "original_instruction", "original_task_instruction",
    "instruction", "instructions", "task_instruction", "task_instructions", "task_description", "task_title",
    "task_requirements", "completion_targets", "acceptance_criteria", "problem_statement",
    "user_scenario", "user_simulator", "user_simulation", "user_simulation_prompt", "original_user_simulation_prompt",
    "visible_initial_user_messages", "all_initial_messages", "initial_messages", "original_session", "oracle_session",
    "trajectory", "trajectories", "transcript", "transcripts", "conversation", "conversations", "dialogue", "dialogues",
    "message_history", "conversation_history", "dialogue_history", "user_server",
    "execution_trace", "tool_trace", "tool_traces", "workflow_steps", "source_turn_evidence", "source_prompts",
    "active_qa_questions", "taskflow_primary_record", "taskflow_variants", "evaluation", "evaluation_criteria",
    "original_evaluation", "evaluator", "canonical_goals", "oracle_intents", "intents", "milestones", "minefields",
    "goal", "goals", "reference_patch", "reference_implementation", "patch", "test_patch", "oracle", "gold",
    "ground_truth", "persona", "personas", "episode", "episodes", "script", "scripts", "rules", "source_definition",
}
_CACHE_LOCK = threading.Lock()
_READERS: dict[str, "_Reader"] = {}


def _clean(value: str, limit: int) -> str:
    value = _CREDENTIAL.sub("[REDACTED_CREDENTIAL]", value)
    value = _SECRET_ASSIGNMENT.sub(r"\1[REDACTED_VALUE]", value)
    return value[:limit]


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _infer_root(records: list[dict]) -> Path | None:
    for record in records:
        for ref in record.get("source_refs", []):
            parts = Path(ref.get("path", "")).parts
            for name in ("dualbrain_coord_bench", "multiturn_user_sim_bench"):
                if name in parts:
                    return Path(*parts[:parts.index(name)]).resolve()
    return None


class _Reader:
    """Thread-safe, bounded context cache and per-file JSONL byte-offset index."""
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.lock = threading.RLock()
        self.offsets: dict[tuple, list[int]] = {}
        self.contexts: OrderedDict[tuple, dict] = OrderedDict()

    def safe(self, value: str | Path, *, material: bool = False) -> Path | None:
        path = Path(value)
        if not path.is_absolute():
            path = self.root / path
        try:
            requested = path.absolute().relative_to(self.root)
            resolved = path.resolve()
            relative = resolved.relative_to(self.root)
        except (OSError, ValueError):
            return None
        # Current benchmark source files are provenance-preserving symlinks.
        # Accept them only after checking both names and the resolved target.
        for candidate in (requested, relative):
            if any(part.lower() in _PRIVATE_PARTS or part.lower().startswith(".env") for part in candidate.parts):
                return None
            if _PRIVATE_NAME.search(candidate.name) or (material and (
                    _FORBIDDEN_MATERIAL.search(str(candidate)) or _SIMULATOR_PATH.search(str(candidate)))):
                return None
        return resolved

    def json_reference(self, ref: dict) -> dict | None:
        path = self.safe(ref.get("path", ""))
        if path is None or not path.is_file():
            return None
        stat = path.stat()
        line = ref.get("line") if path.suffix.lower() == ".jsonl" else None
        if line is not None and (not isinstance(line, int) or line < 1):
            return None
        key = (str(path), stat.st_mtime_ns, stat.st_size, line)
        with self.lock:
            cached = self.contexts.get(key)
            if cached is not None:
                self.contexts.move_to_end(key)
                return copy.deepcopy(cached)
        try:
            with path.open("rb") as handle:
                if line is not None:
                    index_key = key[:3]
                    with self.lock:
                        offsets = self.offsets.get(index_key)
                        if offsets is None:
                            offsets = []
                            while True:
                                position = handle.tell()
                                chunk = handle.readline(32_000_001)
                                if not chunk:
                                    break
                                offsets.append(position)
                                while not chunk.endswith(b"\n") and len(chunk) == 32_000_001:
                                    chunk = handle.readline(32_000_001)
                            self.offsets[index_key] = offsets
                    if line > len(offsets):
                        return None
                    handle.seek(offsets[line - 1])
                    raw = handle.readline(32_000_001)
                else:
                    raw = handle.read(32_000_001)
            if len(raw) > 32_000_000:
                return None
            value = json.loads(raw)
            if not isinstance(value, dict):
                return None
            # Rewritten fields and upstream task prose are deliberately ignored.
            # Only selected environment facts may reach generation prompts.
            nested_source = value.get("source")
            source = nested_source if isinstance(nested_source, dict) else value
            context = _environment_metadata(source)
            context["_environment_evidence"] = _environment_evidence(source)
        except (OSError, UnicodeError, ValueError):
            return None
        with self.lock:
            self.contexts[key] = context
            while len(self.contexts) > 256:
                self.contexts.popitem(last=False)
        return copy.deepcopy(context)


def _reader(root: Path | None) -> _Reader | None:
    if root is None:
        return None
    key = str(root.resolve())
    with _CACHE_LOCK:
        if key not in _READERS:
            _READERS[key] = _Reader(root)
        return _READERS[key]


def _environment_metadata(source: dict) -> dict:
    """Extract capabilities; original task containers supply only repo identity."""
    result = {}
    candidates = [("source", source, _REPOSITORY_FIELDS)]
    for key in ("original_task", "upstream_record", "source_record", "metadata"):
        if isinstance(source.get(key), dict):
            candidates.append(("repository_metadata", source[key], _REPOSITORY_FIELDS))
    for key in ("environment", "execution"):
        if isinstance(source.get(key), dict):
            candidates.append((key, source[key], _ENVIRONMENT_FIELDS))
    config = source.get("task_config", {})
    if isinstance(config, dict) and isinstance(config.get("metadata"), dict):
        candidates.append(("repository_metadata", config["metadata"], _REPOSITORY_FIELDS))
    for label, candidate, fields in candidates:
        chosen = {}
        for key in sorted(fields):
            value = candidate.get(key)
            if isinstance(value, str) and value.strip():
                chosen[key] = _clean(value, 2000)
            elif isinstance(value, (bool, int, float)):
                chosen[key] = value
            elif key == "capabilities" and isinstance(value, list):
                chosen[key] = [_clean(item, 500) for item in value[:20] if isinstance(item, str)]
        if chosen:
            result.setdefault(label, {}).update(chosen)
    return result


def _excluded_key(key: Any) -> bool:
    name = str(key).casefold().replace("-", "_").replace(" ", "_")
    return name in _EXCLUDED_KEYS or any(name.endswith("_" + suffix) for suffix in (
        "trajectory", "trajectories", "transcript", "transcripts", "conversation", "dialogue", "evaluation", "evaluator"))


def _scrub_environment(value: Any, *, bounded: bool = False, depth: int = 0) -> Any:
    """Strip dataset wrapper material, keeping business-state messages intact.

    ToolSandbox's SANDBOX database is a model dialogue. Its MESSAGING database,
    contact records and similar business tables are legitimate initial state.
    """
    if bounded and depth > 7:
        return "[nested state omitted]"
    if isinstance(value, str):
        return _clean(value, 1800 if bounded else len(value))
    if isinstance(value, dict):
        items = list(value.items())[:50] if bounded else value.items()
        return {str(k): "[REDACTED_VALUE]" if _PRIVATE_NAME.search(str(k)) else
                _scrub_environment(v, bounded=bounded, depth=depth + 1)
                for k, v in items if not _excluded_key(k)}
    if isinstance(value, list):
        return [_scrub_environment(item, bounded=bounded, depth=depth + 1)
                for item in (value[:20] if bounded else value)
                if not (isinstance(item, str) and _SIMULATOR_PATH.search(item))]
    return value if value is None or isinstance(value, (int, float, bool)) else str(value)[:200]


def _environment_evidence(source: dict) -> dict:
    """Select declared initial state and tool descriptions, never transcripts."""
    environment = source.get("environment")
    if not isinstance(environment, dict):
        return {}
    def bounded(value):
        return _scrub_environment(value, bounded=True)

    result = {}
    initial_state = environment.get("initial_state")
    if initial_state is not None:
        result["scenario_initial_state"] = bounded(initial_state)
    context = environment.get("starting_context", {})
    databases = context.get("_dbs") if isinstance(context, dict) else None
    if isinstance(databases, dict):
        result["initial_databases"] = bounded(databases)
    schemas = environment.get("database_schemas")
    if isinstance(schemas, dict):
        result["database_schemas"] = bounded(schemas)
    for field in ("initial_database", "initial_user_database", "initialization_protocol", "external_service_requirements"):
        if environment.get(field) is not None:
            result[field] = bounded(environment[field])
    for field in ("tool_allow_list", "tool_deny_list", "tool_augmentation_list"):
        if environment.get(field) is not None:
            result[field] = bounded(environment[field])
    tools = environment.get("tools", environment.get("agent_tools"))
    if isinstance(tools, dict):
        tools = list(tools.values())
    if isinstance(tools, list):
        selected = []
        for tool in tools[:40]:
            if not isinstance(tool, dict):
                continue
            visibility = tool.get("visible_to")
            if isinstance(visibility, list) and "AGENT" not in visibility:
                continue
            entry = {k: _clean(tool[k], 1200 if k == "description" else 500)
                     for k in ("name", "agent_facing_name", "signature", "description")
                     if isinstance(tool.get(k), str)}
            for field in ("parameters", "input_schema", "output_schema"):
                if isinstance(tool.get(field), dict):
                    entry[field] = bounded(tool[field])
            if entry:
                selected.append(entry)
        if selected:
            result["declared_agent_tools"] = selected
    if result:
        result["evidence_note"] = "Declared initial state and tool metadata only; not an execution observation. Lists and descriptions may be bounded."
    return result


def group_inventory_records(records: Iterable[dict]) -> list[list[dict]]:
    """Deterministic buckets; no runtime availability flag gates inclusion."""
    groups: dict[str, list[dict]] = {}
    for record in records:
        key = record.get("sandbox_configuration_key") or record.get("environment_key")
        if not isinstance(key, str) or not key:
            raise ValueError(f"MISSING_SANDBOX_KEY:{record.get('base_id', '<unknown>')}")
        groups.setdefault(key, []).append(record)
    return [sorted(groups[key], key=lambda item: item.get("base_id", "")) for key in sorted(groups)]


def _bounded_manifest(manifest: dict, limit: int) -> dict:
    # Scrub before producing a truncated string, which cannot be filtered by key.
    safe = _scrub_environment(manifest)
    cleaned = json.dumps(safe, ensure_ascii=False, sort_keys=True)
    if len(cleaned) <= limit:
        return safe
    known = {k: v for k, v in safe.items() if k in {
        "kind", "image", "repository", "base_commit", "workspace", "architecture",
        "factory", "domain", "docker_required", "network_mode", "agent_user"}
        and isinstance(v, (str, bool, int, type(None)))}
    return {**known, "configuration_excerpt": cleaned[:limit], "configuration_truncated": True,
            "full_manifest_fingerprint": _digest(manifest)}


def _environment_file_text(path: Path, text: str) -> str:
    """Render selected configuration without old task/simulator wrappers."""
    suffix = path.suffix.casefold()
    if suffix in {".json", ".jsonl", ".toml", ".yaml", ".yml"}:
        try:
            if suffix == ".toml":
                value = tomllib.loads(text)
            elif suffix in {".yaml", ".yml"}:
                try:
                    import yaml
                except ImportError:
                    return ""  # The manifest remains sufficient fallback evidence.
                try:
                    value = yaml.safe_load(text)
                except yaml.YAMLError:
                    return ""
            elif suffix == ".jsonl":
                value = [json.loads(line) for line in text.splitlines() if line.strip()]
            else:
                value = json.loads(text)
            return json.dumps(_scrub_environment(value), ensure_ascii=False, indent=2)
        except (ValueError, TypeError):
            return ""  # Never fall back to an unsanitized wrapper/configuration.
    if path.name.casefold() == "dockerfile" or path.name.casefold().startswith("dockerfile."):
        return "\n".join(line for line in text.splitlines() if not (
            line.lstrip().startswith("#") and re.search(
                r"reference[_ -]?patch|canonical[_ -]?patch|oracle|ground[_ -]?truth", line, re.I)))
    return text


def _runtime_summary(path: str, text: str, *, sanitized_config: bool = False) -> dict:
    """Select runtime facts without making harness implementation a task asset.

    This is static extraction only. In particular a binary allowlist containing
    sed or find is not proof that the service is read-only or that writes work.
    """
    name = Path(path).name.casefold()
    summary = {"source_file": path, "role": "runtime_configuration", "editable_task_asset": False,
               "evidence_type": "static_configuration_summary", "runtime_verified": False,
               "declared_capabilities": {}, "declared_constraints": {},
               "unknowns": ["This static packaging summary was not tested in a running environment and is not the complete agent execution contract."]}
    capabilities, constraints = summary["declared_capabilities"], summary["declared_constraints"]
    if name == "repo_exec_server.py":
        summary["role"] = "runtime_control"
        summary["interface_scope"] = "auxiliary_packaged_service"
        summary["exclusive_agent_interface"] = False
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if not isinstance(node, ast.Assign):
                    continue
                names = [target.id for target in node.targets if isinstance(target, ast.Name)]
                for constant, output in (("ALLOWED_BINARIES", "command_binary_allowlist"),
                                         ("ALLOWED_GIT", "git_subcommand_allowlist")):
                    if constant in names:
                        try:
                            value = ast.literal_eval(node.value)
                        except (ValueError, TypeError, SyntaxError):
                            continue
                        if isinstance(value, (set, list, tuple)) and all(isinstance(v, str) for v in value):
                            constraints[output] = sorted(value)[:40]
                if "TOOLS" in names and isinstance(node.value, ast.Dict):
                    capabilities["declared_interface_names"] = [key.value for key in node.value.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)][:20]
        root = re.search(r'os\.environ\.get\(["\']REPO_EXEC_ROOT["\'],\s*["\']([^"\']+)', text)
        if root:
            capabilities["default_repository_root"] = root.group(1)
        constraints["service_write_semantics"] = "not_determined_from_allowlist"
        constraints["strict_read_only_enforcement"] = "not_established"
        summary["unknowns"].append(
            "These allowlists describe this packaged service only, not all agent interfaces. "
            "They do not override user-confirmed project editing, test execution, or network capabilities and do not imply a read-only sandbox.")
    elif name == "seal-dns.sh":
        summary["role"] = "runtime_control"
        capabilities["purpose"] = "Runtime hostname-resolution configuration. It is not project code to modify."
        entries = re.search(r"_entries=['\"]127\.0\.0\.1\s+([^'\"]+)", text)
        if entries:
            constraints["declared_localhost_redirects"] = entries.group(1).split()[:50]
        constraints["network_enforcement"] = "not_verified"
    elif name == "dockerfile" or name.startswith("dockerfile."):
        capabilities["base_images"] = re.findall(r"(?im)^\s*FROM\s+(?:--\S+\s+)?([^\s]+)", text)[:8]
        capabilities["workspace_declarations"] = re.findall(r"(?im)^\s*WORKDIR\s+([^\n#]+)", text)[-8:]
        users = re.findall(r"(?im)^\s*USER\s+([^\n#]+)", text)
        if users:
            capabilities["user_declarations"] = [value.strip() for value in users[-4:]]
        repos = re.findall(r"git\s+(?:clone(?:\s+--\S+(?:\s+\d+)?)?|remote\s+add\s+\S+)\s+(https?://[^\s\\]+)", text)
        if repos:
            capabilities["repository_urls"] = sorted(set(repos))[:8]
        commits = re.findall(r"(?im)^\s*ARG\s+BASE_COMMIT=([0-9a-f]{7,40})\b", text)
        if commits:
            capabilities["declared_base_commits"] = sorted(set(commits))
        if "seal-dns.sh" in text:
            constraints["runtime_hostname_filter_declared"] = True
        if "git remote remove" in text and "git reflog expire" in text:
            constraints["repository_history_restriction_declared"] = True
        if re.search(r"synthesize[_-]buggy[_-]state", text):
            capabilities["initialization_note"] = "A build-time initializer may alter the checkout; its implementation is not a task asset."
        packages = []
        for match in re.finditer(r"(?:python\S*\s+-m\s+)?pip\s+install\s+([^\n]+(?:\\\n[^\n]+)*)", text):
            for token in match.group(1).replace("\\\n", " ").split():
                if token in {"&&", ";", "||"}:
                    break
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*(?:\[[A-Za-z0-9_,.-]+\])?(?:(?:==|>=|<=|~=)[A-Za-z0-9_.+*-]+)?", token):
                    packages.append(token)
        if packages:
            capabilities["declared_python_packages"] = sorted(set(packages))[:50]
    elif name.endswith((".yaml", ".yml", ".toml")):
        rendered = text if sanitized_config else _environment_file_text(Path(path), text)
        try:
            value = json.loads(rendered)
        except (ValueError, TypeError):
            value = {}
        if isinstance(value, dict):
            services = value.get("services")
            if isinstance(services, dict):
                capabilities["services"] = {service: {key: _scrub_environment(config[key]) for key in (
                    "image", "working_dir", "user", "read_only", "network_mode", "ports") if key in config}
                    for service, config in services.items() if isinstance(config, dict) and not _SIMULATOR_PATH.search(service)}
                for service, selected in capabilities["services"].items():
                    env = services[service].get("environment", {})
                    if isinstance(env, list):
                        env = dict(item.split("=", 1) for item in env if isinstance(item, str) and "=" in item)
                    if isinstance(env, dict):
                        allowed = {key: _scrub_environment(env[key]) for key in (
                            "REPO_EXEC_ROOT", "REPO_EXEC_HOST", "REPO_EXEC_PORT", "REPO_EXEC_MAX_CHARS",
                            "PYTHONPATH", "VIRTUAL_ENV", "NODE_ENV") if key in env}
                        if allowed:
                            selected["execution_environment"] = allowed
            project = value.get("project")
            if isinstance(project, dict):
                capabilities["package_metadata"] = {key: _scrub_environment(project[key]) for key in (
                    "name", "version", "requires-python", "dependencies", "optional-dependencies") if key in project}
    else:
        summary["role"] = "runtime_control"
        capabilities["purpose"] = "Bundled environment setup or control material; not a declared editable project/business asset."
        summary["unknowns"].append("No project-file mapping or effective modification permission is established for this control file.")
    return _scrub_environment(summary)


def _user_confirmed_execution(kind: str, manifest: dict) -> dict:
    """User authorization is independent of static auxiliary service summaries."""
    docker_scope = kind == "code" or manifest.get("kind") in {
        "office_container", "repository_container", "docker_container", "docker_sandbox"}
    if not docker_scope:
        return {"applies": False, "basis": "simulation_tool_contract",
                "scope": "Only the exposed agent tools and legitimate actor authority apply; no generic filesystem, interpreter, network or business-state mutation capability is added.",
                "runtime_verified": False}
    return {"applies": True, "basis": "explicit_user_confirmation",
            "scope": "Project workspace and legitimate task/business files inside the Docker environment.",
            "supported_operations": {"read_project_files": True, "edit_project_files": True,
                                     "run_project_commands_and_tests": True, "network_access": True},
            "not_task_edit_targets": ["Runtime controllers", "Environment summary files", "Docker and orchestration wrappers", "Network enforcement and evaluator/simulator infrastructure"],
            "interface_interpretation": "Packaged service allowlists are service-local implementation facts, not the exclusive agent execution interface and not a read-only restriction on the project.",
            "remaining_limits": ["Network capability does not establish availability, credentials or authority for every external service.",
                                 "Existing dependencies, source contents, test commands and correct implementation must be grounded in project evidence; permission does not prove feasibility."],
            "runtime_verified": False}


def _file_asset_fields(item: dict, kind: str, *, user_confirmed: bool = False) -> dict:
    """Keep project permissions distinct from the harness's non-target role."""
    suffix = Path(str(item.get("path", ""))).suffix.casefold()
    return {"asset_scope": "project_file" if kind == "code" else (
                "business_state" if suffix in {".json", ".jsonl", ".toml"} else "business_file"),
            "task_asset_candidate": True, "modification_permission": "user_confirmed_within_project_scope" if user_confirmed else "subject_to_declared_simulation_tools",
            "path_scope": "host_source_reference_not_verified_runtime_path",
            "asset_note": "Initial project/business material, not a runtime controller. Use the user-confirmed Docker execution scope or the simulation's actual tool and actor contract as applicable."}


def _evidence_summary(files: list[dict], runtime: list[dict], environment_evidence: list[dict], execution: dict) -> dict:
    return {"project_source_file_excerpts": sum(item.get("asset_scope") == "project_file" for item in files),
            "business_file_or_state_excerpts": sum(item.get("asset_scope") in {"business_file", "business_state"} for item in files),
            "runtime_configuration_summaries": len(runtime),
            "declared_initial_state_or_tool_metadata_present": bool(environment_evidence),
            "source_coverage": "initial_material_excerpts" if files else "environment_declarations_only",
            "runtime_checks_performed": False, "write_permissions_verified": False,
            "execution_capability_basis": execution["basis"],
            "project_editing_supported_by_user_confirmation": execution["applies"],
            "execution_feasibility": "not_runtime_verified",
            "planning_constraint": "Docker project editing, command/test execution and network use are user-confirmed where user_confirmed_execution.applies is true. Ground concrete operations in actual project contents; static configuration and permission do not prove task feasibility. Simulation tasks remain limited to their exposed tools and actor authority."}


def _initial_project_context(source: dict) -> dict:
    """Expose only content documented as belonging to this initial sandbox.

    A matching upstream commit alone is not an initial-image mapping: build steps
    can change files. This checks the input/provenance contract, not code semantics
    or runtime feasibility, and never downloads or executes anything.
    """
    context = source.get("project_context", {})
    if not isinstance(context, dict):
        context = {}
    manifest = source.get("environment_manifest", {})
    root = context.get("sandbox_project_root") or manifest.get("workspace")
    root_path = PurePosixPath(root) if isinstance(root, str) and root.startswith("/") else None
    if root_path is not None and (str(root_path) == "/" or ".." in root_path.parts):
        root_path = None
    candidates = []
    if isinstance(context.get("files"), list):
        candidates.extend(context["files"])
    if isinstance(source.get("files"), list):
        candidates.extend(source["files"])
    files, reasons, seen = [], set(), set()
    for item in candidates:
        if not isinstance(item, dict):
            reasons.add("invalid_file_record")
            continue
        sandbox_path = item.get("sandbox_path")
        value = item.get("content", item.get("snippet"))
        if not isinstance(value, str) or not value.strip():
            reasons.add("missing_file_content")
            continue
        if not isinstance(sandbox_path, str) or not sandbox_path.startswith("/"):
            reasons.add("missing_absolute_sandbox_path")
            continue
        path = PurePosixPath(sandbox_path)
        if root_path is None or ".." in path.parts or not path.is_relative_to(root_path):
            reasons.add("missing_or_mismatched_project_root_mapping")
            continue
        if (any(part in {"site-packages", "dist-packages", "node_modules", ".venv", "venv", ".git"} for part in path.parts)
                or _FORBIDDEN_MATERIAL.search(sandbox_path) or _SIMULATOR_PATH.search(sandbox_path)
                or path.name.casefold() in _RUNTIME_CONTROL_NAMES or _UPSTREAM_ISSUE_FILE.match(path.name)
                or item.get("role") in {"environment_config", "runtime_control", "runtime_configuration"}
                or item.get("editable_task_asset") is False):
            reasons.add("not_target_project_material")
            continue
        provenance = item.get("provenance", context.get("provenance", {}))
        if not isinstance(provenance, dict) or provenance.get("kind") not in _INITIAL_PROJECT_PROVENANCE:
            reasons.add("missing_initial_environment_provenance")
            continue
        if provenance.get("initial_environment") is not True or provenance.get("environment_id") != source.get("id"):
            reasons.add("initial_environment_identity_not_established")
            continue
        artifact = provenance.get("artifact_id", provenance.get("artifact_path"))
        if not isinstance(artifact, str) or not artifact.strip():
            reasons.add("missing_snapshot_or_mapping_artifact")
            continue
        if provenance["kind"] == "image_export":
            if not manifest.get("image") or provenance.get("image") != manifest["image"]:
                reasons.add("image_export_identity_mismatch")
                continue
        digest = hashlib.sha256(value.encode()).hexdigest()
        declared_digest = item.get("content_sha256", item.get("snippet_sha256"))
        if declared_digest != digest:
            reasons.add("missing_or_mismatched_content_hash")
            continue
        if sandbox_path in seen:
            continue
        seen.add(sandbox_path)
        cleaned = _clean(value, len(value))
        files.append({"sandbox_path": sandbox_path, "path": sandbox_path, "snippet": cleaned,
            "snippet_sha256": hashlib.sha256(cleaned.encode()).hexdigest(), "role": "initial_file",
            "asset_scope": "project_file", "task_asset_candidate": True,
            "modification_permission": "user_confirmed_within_project_scope", "path_scope": "mapped_initial_sandbox_path",
            "truncated": bool(item.get("truncated", False)),
            "provenance": {"kind": provenance["kind"], "initial_environment": True,
                           "environment_id": source.get("id")},
            "is_project_code": path.suffix.casefold() in _PROJECT_CODE_SUFFIXES})
    code_count = sum(item["is_project_code"] for item in files)
    if not code_count:
        reasons.add("no_initial_project_code_content")
    return {"status": "initial_project_content_present" if code_count else "pending_initial_project_content",
            "sandbox_project_root": str(root_path) if root_path else None,
            "project_code_file_count": code_count, "files": files if code_count else [],
            "missing_input_reasons": sorted(reasons) if not code_count else [],
            "runtime_verified": False,
            "provenance_check": "Input identity, sandbox-path mapping and content-hash consistency only; not runtime validation."}


def check_project_inputs(sources: Iterable[dict]) -> dict:
    """Report missing initial project inputs before any model generation."""
    sources = list(sources)
    pending, ready = [], []
    for source in sources:
        if source.get("kind") != "code":
            continue
        context = _initial_project_context(source)
        if context["project_code_file_count"]:
            ready.append(source.get("id"))
            continue
        manifest = source.get("environment_manifest", {})
        pending.append({"source_id": source.get("id"), "image": manifest.get("image"),
                        "repository": manifest.get("repository"), "base_commit": manifest.get("base_commit"),
                        "workspace": manifest.get("workspace") or context["sandbox_project_root"],
                        "missing_input_reasons": context["missing_input_reasons"]})
    return {"schema_version": "initial-project-input-requirements-v1",
            "status": "ready" if not pending else "pending_initial_project_inputs",
            "source_groups": len(sources), "code_groups": len(pending) + len(ready),
            "ready_code_groups": len(ready), "pending_code_groups": len(pending),
            "ready_source_ids": ready, "pending_sources": pending,
            "requirement": "Provide actual initial target-project code content, absolute sandbox paths, matching content hashes, and initial-environment snapshot/image-export/COPY-mapping provenance tied to each source ID. Downloaded upstream repository content, metadata and README-only context do not satisfy this requirement.",
            "api_calls": 0, "runtime_checks_performed": False, "samples_generated": 0}


def model_environment(source: dict) -> dict:
    """Public view for API inputs, including defensively reading older caches.

    Source IDs, paths and complete provenance remain in the locally stored source.
    Existing upstream task summaries are not admissible model context.
    """
    context = source.get("source_context", {})
    public_context = {key: _scrub_environment(context[key]) for key in (
        "evidence_level", "environment_metadata", "initial_file_snippets", "configuration_file_snippets",
        "runtime_configuration_summaries", "environment_contexts_truncated") if key in context}
    public_context["grounding_note"] = (
        "Use supplied project/business file excerpts, environment capabilities, configuration summaries and initial state only. "
        "Runtime configuration/control material is context, not an editable task asset. "
        "Missing files are unknown. No environment execution or runtime feasibility was verified. "
        "No original task requirements, conversations or execution trajectories are supplied.")
    manifest = _scrub_environment(source.get("environment_manifest", {}))
    execution = _user_confirmed_execution(source.get("kind", "general"), manifest)
    version = source.get("lineage", {}).get("source_builder_version", 0)
    files = []
    runtime = copy.deepcopy(source.get("runtime_configuration", [])) if version >= 4 else []
    for item in source.get("files", []):
        if not isinstance(item, dict):
            continue
        path = str(item.get("path", ""))
        if _FORBIDDEN_MATERIAL.search(path) or _SIMULATOR_PATH.search(path) or _UPSTREAM_ISSUE_FILE.match(Path(path).name):
            continue
        text = item.get("snippet")
        if not isinstance(text, str):
            continue
        if item.get("role") == "environment_config" or Path(path).name.casefold() in _RUNTIME_CONTROL_NAMES:
            runtime.append(_runtime_summary(path, text, sanitized_config=version >= 3))
            continue
        if item.get("role") != "initial_file":
            # Unknown legacy roles cannot be promoted to project edit targets.
            continue
        # Previously bounded structured excerpts may be invalid JSON. Omit
        # these rather than forwarding an opaque old wrapper to the API.
        cleaned = text if version >= 3 else _environment_file_text(Path(path), text)
        if cleaned.strip():
            entry = {key: copy.deepcopy(item[key]) for key in (
                "path", "role", "extraction", "truncated") if key in item}
            entry.update(snippet=cleaned, snippet_sha256=hashlib.sha256(cleaned.encode()).hexdigest())
            entry.update(_file_asset_fields(item, source.get("kind", "general"), user_confirmed=execution["applies"]))
            files.append(entry)
    public_context["initial_file_snippets"] = len(files)
    public_context["configuration_file_snippets"] = 0
    public_context["runtime_configuration_summaries"] = len(runtime)
    result = {key: copy.deepcopy(source[key]) for key in ("id", "kind") if key in source}
    result.update(environment_manifest=manifest, files=files,
                  runtime_configuration=_scrub_environment(runtime),
                  user_confirmed_execution=execution,
                  environment_evidence=_scrub_environment(source.get("environment_evidence", [])),
                  source_context=public_context)
    result["evidence_summary"] = _evidence_summary(files, runtime, result["environment_evidence"], execution)
    # Filled by the separate project-source extractor. Its input is project
    # content, never benchmark task records, wrapper source, or trajectories.
    if source.get("kind") == "code":
        project = _initial_project_context(source)
        result["project_context"] = project
        result["files"] = project["files"]
        result["source_context"]["initial_file_snippets"] = len(project["files"])
        result["evidence_summary"] = _evidence_summary(project["files"], runtime, result["environment_evidence"], execution)
    # An old bounded config string cannot be safely classified by field. Current
    # builder output uses already-scrubbed excerpts, identified by its version.
    if version < 3:
        def drop_opaque(value):
            if isinstance(value, dict):
                return {k: drop_opaque(v) for k, v in value.items() if k != "configuration_excerpt"}
            if isinstance(value, list):
                return [drop_opaque(v) for v in value]
            return value
        result = drop_opaque(result)
    return result


def build_source(records: list[dict], *, project_root: str | Path | None = None,
                 max_files: int = 16, max_chars_per_file: int = 6000,
                 max_total_chars: int = 24000, max_task_contexts: int = 6,
                 read_local: bool = True) -> dict:
    """Build one sandbox source, accepting files or metadata as evidence.

    Every returned file is a bounded excerpt from an actual local input/config
    file. Metadata is carried separately and never disguised as a file. Runtime
    verification fields are ignored. The input records are not mutated.
    """
    if not records:
        raise ValueError("EMPTY_SANDBOX_BUCKET")
    if min(max_files, max_chars_per_file, max_total_chars, max_task_contexts) < 1:
        raise ValueError("SOURCE_LIMITS_MUST_BE_POSITIVE")
    ordered = sorted(records, key=lambda r: (-r.get("availability", {}).get("readable_initial_file_count", 0), r.get("base_id", "")))
    key = ordered[0].get("sandbox_configuration_key") or ordered[0].get("environment_key")
    if not key or any((r.get("sandbox_configuration_key") or r.get("environment_key")) != key for r in ordered):
        raise ValueError(f"MIXED_SANDBOX_KEYS:{key}")
    domains = {r.get("domain", r.get("kind")) for r in ordered}
    if len(domains) != 1 or next(iter(domains)) not in {"code", "general"}:
        raise ValueError(f"SANDBOX_BUCKET_DOMAIN_CONFLICT:{key}")
    root = Path(project_root).resolve() if project_root else _infer_root(ordered)
    execution = _user_confirmed_execution(next(iter(domains)), ordered[0].get("environment_manifest", {}))
    reader = _reader(root) if read_local else None
    snippets, skipped, refs, metadata, environment_evidence, runtime = [], [], [], [], [], []
    total = 0
    initial_files = 0
    seen_paths, seen_refs = set(), set()
    for record in ordered:
        for ref in record.get("source_refs", []):
            identity = (ref.get("path"), ref.get("line"), ref.get("source_pointer"))
            if identity not in seen_refs:
                refs.append(copy.deepcopy(ref))
                seen_refs.add(identity)
        materials = sorted(record.get("materials", []), key=lambda item: (item.get("role") != "initial_file", item.get("path", "")))
        for item in materials:
            if item.get("role") not in {"initial_file", "environment_config"}:
                continue
            path_string = item.get("path", "")
            if path_string in seen_paths:
                continue
            seen_paths.add(path_string)
            if reader is None:
                continue
            if _UPSTREAM_ISSUE_FILE.match(Path(path_string).name):
                skipped.append({"path": path_string, "reason": "upstream_requirement_document"})
                continue
            if item["role"] == "environment_config" and Path(path_string).suffix.lower() in {".json", ".jsonl"}:
                # Shared-source bundles and old environment catalogs can embed
                # evaluator code or restriction scripts. Their selected runtime
                # fields already exist in environment_manifest; never dump them.
                skipped.append({"path": path_string, "reason": "json_config_uses_selected_environment_manifest"})
                continue
            path = reader.safe(path_string, material=True)
            if path is None or not path.is_file():
                skipped.append({"path": path_string, "reason": "private_outside_root_or_missing"})
                continue
            if len(snippets) + len(runtime) >= max_files or total >= max_total_chars:
                skipped.append({"path": path_string, "reason": "context_limit"})
                continue
            try:
                if path.stat().st_size > 10_000_000:
                    skipped.append({"path": path_string, "reason": "file_size_limit"})
                    continue
                text, method = extract_file(path)
                relative = str(path.resolve().relative_to(reader.root))
                if item["role"] == "environment_config" or path.name.casefold() in _RUNTIME_CONTROL_NAMES:
                    summary = _runtime_summary(relative, text)
                    runtime.append(summary)
                    total += len(json.dumps(summary, ensure_ascii=False))
                    continue
                text = _environment_file_text(path, text)
                cap = min(max_chars_per_file, max_total_chars - total)
                value = _clean(text, cap)
                if not value.strip():
                    continue
                snippets.append({"path": relative, "snippet": value, "role": item["role"],
                                 "extraction": method, "truncated": len(text) > cap,
                                 "snippet_sha256": hashlib.sha256(value.encode()).hexdigest(),
                                 **_file_asset_fields(item, next(iter(domains)), user_confirmed=execution["applies"])})
                total += len(value)
                initial_files += item["role"] == "initial_file"
            except (OSError, UnicodeError, ValueError, RuntimeError, zipfile.BadZipFile, ET.ParseError) as exc:
                skipped.append({"path": path_string, "reason": type(exc).__name__})
    context_budget = min(max_total_chars, 12000)
    for record in ordered[:max_task_contexts]:
        environment_metadata = {}
        if reader is not None:
            for ref in record.get("source_refs", []):
                context = reader.json_reference(ref)
                if context is None:
                    continue
                declared = context.pop("_environment_evidence", {})
                if declared and not environment_evidence:
                    environment_evidence.append(_bounded_manifest(declared, max_total_chars))
                if context:
                    environment_metadata = context
                    break
        if not environment_metadata:
            continue
        encoded = json.dumps(environment_metadata, ensure_ascii=False, sort_keys=True)
        cap = min(context_budget, 6000)
        if cap < 128:
            break
        if len(encoded) > cap:
            environment_metadata = _bounded_manifest(environment_metadata, cap)
        context_budget -= min(len(encoded), cap)
        if environment_metadata not in metadata:
            metadata.append(environment_metadata)
    manifest = ordered[0].get("environment_manifest", {})
    if not manifest:
        manifest = {"kind": "declared_environment", "source": ordered[0].get("source"),
                    "initial_state": ordered[0].get("initial_state", {})}
    return {"id": key, "kind": next(iter(domains)),
            "environment_manifest": _bounded_manifest(manifest, max_total_chars), "files": snippets,
            "runtime_configuration": runtime,
            "user_confirmed_execution": execution,
            "evidence_summary": _evidence_summary(snippets, runtime, environment_evidence, execution),
            "environment_evidence": environment_evidence,
            "source_context": {"evidence_level": "files" if initial_files else "metadata",
                "environment_metadata": metadata, "initial_file_snippets": initial_files,
                "configuration_file_snippets": 0, "runtime_configuration_summaries": len(runtime),
                "environment_contexts_truncated": len(ordered) > max_task_contexts,
                "grounding_note": "Use supplied project/business initial-file excerpts and declared environment metadata, initial state and tool capabilities. Runtime configuration/control summaries are context only and must not become modification targets. User-confirmed Docker project editing, command/test execution and network access are independent of auxiliary service allowlists. No original task requirements or trajectories are included. Missing project contents and task feasibility remain unverified. No environment execution was checked."},
            "lineage": {"sandbox_configuration_key": key,
                "source_task_members": sorted(r.get("base_id", "") for r in ordered),
                "source_refs": refs, "project_root": str(root) if root else None,
                "grouping_status": "declared_initial_state_bucket_not_runtime_verification",
                "source_builder_version": 6},
            "extraction_report": {"selected": len(snippets), "runtime_configuration_summaries": len(runtime),
                "snippet_characters": sum(len(item["snippet"]) for item in snippets), "context_characters": total,
                "read_local": read_local, "skipped": skipped[:100],
                "skipped_entries_truncated": len(skipped) > 100,
                "runtime_checks_performed": False}}


def build_sources(records: Iterable[dict], *, project_root: str | Path | None = None,
                  max_chars: int = 24000, read_local: bool = True, **kwargs) -> list[dict]:
    """Build one source per sandbox bucket; metadata-only buckets are retained."""
    kwargs.setdefault("max_total_chars", max_chars)
    return [build_source(group, project_root=project_root, read_local=read_local, **kwargs)
            for group in group_inventory_records(records)]


def iter_sources(records: Iterable[dict], **kwargs):
    """Streaming alternative for batch workers; all state caches are locked."""
    for group in group_inventory_records(records):
        yield build_source(group, **kwargs)

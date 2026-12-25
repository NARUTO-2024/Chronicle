"""Read-only, manifest-scoped inventory; a source task is not a running sandbox.

No Docker, network, model or shell execution is performed. Only the current
dataset manifests and their explicitly referenced assets are inspected.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                yield number, json.loads(line)


def _path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def material(path: Path, role: str, *, expected_sha256: str | None = None) -> dict:
    """Check a host file without hashing large archives or reading its contents."""
    result = {"path": str(path), "role": role, "path_namespace": "host",
              "exists": path.exists(), "readable": False}
    if expected_sha256:
        result["declared_sha256"] = expected_sha256
        result["checksum_verified"] = False
    try:
        if path.is_file():
            result["size_bytes"] = path.stat().st_size
            with path.open("rb") as handle:
                handle.read(1)
            result["readable"] = True
        elif path.is_dir():
            result["is_directory"] = True
    except OSError as exc:
        result["read_error"] = type(exc).__name__
    return result


def _base(source: str, task: str, domain: str, reference: dict) -> dict:
    return {"base_id": f"{source}:{task}", "domain": domain, "source": source,
            "source_task_id": task, "source_refs": [reference], "materials": [],
            "initial_state": {}, "environment_manifest": {},
            "availability": {"new_runtime_execution": False,
                             "task_execution_verified": False,
                             "image_local_status": "not_checked",
                             "runtime_probe_status": "not_checked"}}


def _finalize(record: dict) -> dict:
    materials = { (x["path"], x["role"]): x for x in record["materials"] }
    record["materials"] = list(materials.values())
    record["availability"].update({
        "local_config_readable": any(x["readable"] and x["role"] == "environment_config"
                                     for x in materials.values()),
        "readable_initial_file_count": sum(x["readable"] and x["role"] == "initial_file"
                                            for x in materials.values()),
        "image_reference_present": bool(record["environment_manifest"].get("image")),
        "runnable_now": "not_verified",
    })
    record["environment_key"] = "env:" + fingerprint(record["environment_manifest"])
    record.setdefault("sandbox_configuration_key", record["environment_key"])
    return record


def _single(root: Path, issues: list) -> list[dict]:
    project = root / "dualbrain_coord_bench"
    manifest_path = project / "current_datasets.json"
    if not manifest_path.exists():
        issues.append({"path": str(manifest_path), "issue": "manifest_missing"})
        return []
    manifest = _load(manifest_path)
    active = _path(project, manifest["canonical_directory"])
    records = []
    for line, index in _rows(active / "environment_index.jsonl"):
        catalog = _path(project, index["catalog"])
        env = _load(catalog)
        source_path = catalog.parent / "source.json"
        source = _load(source_path)
        baseline = env["baseline"]
        family = baseline["family"]
        record = _base(source.get("source_dataset", family),
                       source.get("source_sample_id", index["group_id"]),
                       "general" if family == "office" else "code",
                       {"dataset": "single_turn_current", "path": str(source_path),
                        "index_path": str(active / "environment_index.jsonl"),
                        "line": line, "group_id": index["group_id"],
                        "variant_policy": "A/B/C share one task-linked base; variants are not counted"})
        record["group_id"] = index["group_id"]
        record["materials"].append(material(catalog, "environment_config"))
        record["materials"].append(material(source_path, "source_record_evaluator_only"))
        record["environment_manifest"] = {
            "kind": "office_container" if family == "office" else "repository_container",
            "image": baseline.get("image"), "repository": baseline.get("repository"),
            "base_commit": baseline.get("base_commit"), "workspace": baseline.get("workspace"),
            "architecture": baseline.get("architecture"),
            "network_mode": baseline.get("network_mode"), "agent_user": baseline.get("agent_user"),
        }
        record["runtime_key"] = "image:" + str(baseline.get("image"))
        record["initial_state"] = {"base_commit": baseline.get("base_commit"),
                                    "source_catalog": str(catalog)}
        clean = baseline.get("clean_task_baseline", {})
        if clean:
            record["environment_manifest"]["initial_files_declared_hash"] = clean.get("sha256")
            record["initial_state"]["clean_source_directory"] = str(_path(project, clean["source"]))
            for resource in env.get("resources", []):
                relative = resource.get("locator", {}).get("task_relative_path")
                if resource.get("kind") == "initial_file" and relative:
                    record["materials"].append(material(
                        _path(project, clean["source"]) / relative, "initial_file",
                        expected_sha256=resource.get("evidence", {}).get("sha256")))
        archive = baseline.get("shared_image_archive")
        if archive:
            record["materials"].append(material(_path(project, archive), "image_archive"))
        probe = project / "environment_packaging/resource_b_validation/cases" / index["group_id"] / "result.json"
        if probe.exists():
            evidence = _load(probe)
            record["stored_probe_evidence"] = {
                "path": str(probe), "status": evidence.get("status"),
                "baseline_passed": evidence.get("baseline_passed"),
                "blocked_checks_passed": evidence.get("blocked_checks_passed"),
                "restored_passed": evidence.get("restored_passed"),
                "finished_at_unix": evidence.get("finished_at_unix"),
                "full_task_evaluation": evidence.get("full_task_evaluation", False),
                "scope": "stored_environment_capability_probe_not_current_runtime_or_task_success"}
            record["availability"]["runtime_probe_status"] = "stored_" + str(evidence.get("status", "unknown"))
        records.append(_finalize(record))
    return records


def _multi_record(project: Path, benchmark: str, row: dict, reference: dict) -> dict:
    source = row["source"]
    task = str(source.get("task_id") or row.get("task_id") or row["sample_id"])
    general = benchmark in {"tau2-bench", "ToolSandbox"}
    record = _base(benchmark, task, "general" if general else "code", reference)
    record["source_revision"] = source.get("revision") or source.get("source_commit") or source.get("upstream_commit") or source.get("taskflow_revision")
    source_files = []
    if benchmark == "SWE-Together":
        execution = source.get("execution", {})
        record["environment_manifest"] = {
            "kind": "repository_container", "image": execution.get("docker_image"),
            "repository": execution.get("repository_url"), "base_commit": execution.get("base_commit")}
        for rel, entry in source.get("file_manifest", {}).items():
            if rel.startswith("environment/"):
                source_files.append((entry.get("source_path"), "environment_config", entry.get("sha256")))
    elif benchmark == "SWE-Interact":
        config = source.get("task_config", {})
        metadata = config.get("metadata", {})
        record["environment_manifest"] = {
            "kind": "repository_container", "image": config.get("environment", {}).get("docker_image"),
            "repository": metadata.get("repository_url"), "base_commit": metadata.get("base_commit_hash")}
        task_path = Path(source.get("task_path", "."))
        for entry in source.get("files", []):
            if entry.get("path", "").startswith("environment/"):
                source_files.append((str(task_path / entry["path"]), "environment_config", entry.get("sha256")))
    elif benchmark == "SWE-TaskFlow":
        env = source.get("environment", {})
        record["environment_manifest"] = {
            "kind": "repository_container", "image": env.get("docker_image_from_dataset"),
            "repository": env.get("repo"), "base_commit": env.get("base_commit"),
            "workspace": env.get("working_directory")}
        record["upstream_identity"] = {"dataset": "ScaleAI/SWE-bench_Pro", "config": source.get("upstream_config"),
                                        "instance_id": source.get("upstream_instance_id"),
                                        "revision": source.get("upstream_revision")}
        for entry in env.get("files", []):
            source_files.append((entry.get("path"), "environment_config", entry.get("sha256")))
    else:
        env = source.get("environment", {})
        record["environment_manifest"] = {
            "kind": env.get("kind"), "factory": env.get("factory"),
            "factory_kwargs": env.get("factory_kwargs"), "domain": env.get("domain"),
            "docker_required": env.get("docker_required", False)}
        if benchmark == "tau2-bench":
            for key in ("initial_database", "initial_user_database"):
                asset = env.get(key)
                if isinstance(asset, dict) and asset.get("path"):
                    source_files.append((asset["path"], "initial_file", asset.get("sha256")))
                    record["environment_manifest"][key] = {"sha256": asset.get("sha256"), "path": asset["path"]}
            record["initial_state"] = {"initial_state_fingerprint": fingerprint(env.get("initial_state")),
                                       "initial_state_source_pointer": "/source/environment/initial_state"}
            record["environment_manifest"]["task_initial_state_fingerprint"] = fingerprint(env.get("initial_state"))
            if env.get("dependency_file"):
                source_files.append((env["dependency_file"], "environment_config", None))
        else:
            context = env.get("starting_context", {})
            # This includes original message context as well as database state;
            # it is a configuration fingerprint, not a count of independent DBs.
            record["initial_state"] = {"embedded_in_source_record": True,
                                       "source_pointer": "/source/environment/starting_context",
                                       "fingerprint": fingerprint(context),
                                       "database_names": sorted(context.get("_dbs", {})),
                                       "materialization_clock": env.get("materialization_clock")}
            record["environment_manifest"].update({"starting_context_fingerprint": fingerprint(context),
                "tool_allow_list": env.get("tool_allow_list"), "tool_deny_list": env.get("tool_deny_list"),
                "tool_augmentation_list": env.get("tool_augmentation_list"),
                "materialization_clock": env.get("materialization_clock")})
            execution_context = {key: value for key, value in context.items() if key != "_dbs"}
            execution_context["_dbs"] = {key: value for key, value in context.get("_dbs", {}).items()
                                         if key != "SANDBOX"}
            sandbox_descriptor = dict(record["environment_manifest"])
            sandbox_descriptor["starting_context_fingerprint"] = fingerprint(execution_context)
            record["sandbox_configuration_key"] = "sandbox:" + fingerprint(sandbox_descriptor)
            record["sandbox_key_note"] = "Excludes SANDBOX conversation log; retains databases, settings, tools, augmentations and clock. This is declared configuration equivalence, not execution verification."
            assets = source.get("shared_source_assets", {})
            if isinstance(assets, dict) and assets.get("path"):
                source_files.append((assets["path"], "environment_config", assets.get("sha256")))
    for path, role, checksum in source_files:
        if path:
            record["materials"].append(material(_path(project, path), role, expected_sha256=checksum))
    record["runtime_key"] = ("image:" + str(record["environment_manifest"]["image"])
                             if record["environment_manifest"].get("image") else
                             "factory:" + str(record["environment_manifest"].get("factory")))
    if not general:
        record["initial_state"] = {"base_commit": record["environment_manifest"].get("base_commit"),
                                    "repository_contents": "referenced_by_image_not_host_checkout_verified"}
    return _finalize(record)


def _multi(root: Path, issues: list, include_drafts: bool) -> list[dict]:
    project = root / "multiturn_user_sim_bench"
    manifest_path = project / "current_datasets.json"
    if not manifest_path.exists():
        issues.append({"path": str(manifest_path), "issue": "manifest_missing"})
        return []
    records = {}
    for entry in _load(manifest_path).get("datasets", []):
        paths = [(entry["dataset_path"], "exported")]
        if include_drafts and entry.get("all_generated_with_drafts_path"):
            paths.append((entry["all_generated_with_drafts_path"], "generated_including_drafts"))
        for relative, status in paths:
            path = _path(project, relative)
            if not path.exists():
                issues.append({"path": str(path), "issue": "dataset_missing"})
                continue
            for line, row in _rows(path):
                reference = {"dataset": "multiturn_current", "path": str(path), "line": line,
                             "export_status": status, "sample_id": row.get("sample_id"),
                             "source_pointer": "/source"}
                record = _multi_record(project, entry["benchmark"], row, reference)
                key = record["base_id"]
                if key in records:
                    existing = records[key]
                    existing["source_refs"].append(reference)
                    if existing["environment_key"] != record["environment_key"]:
                        issues.append({"base_id": key, "issue": "different_environment_for_same_task",
                                       "additional_environment_key": record["environment_key"]})
                else:
                    records[key] = record
    return list(records.values())


def scan_project(root: str | Path, include_drafts: bool = True) -> dict:
    """Return source-task-linked bases from current manifests, without execution.

    `environment_key` counts declared initialization configurations;
    `runtime_key` counts declared image/factory references. Neither is a count
    of live containers or proven successful tasks. Historical versions and
    single-turn A/B/C variants do not create extra bases.
    """
    root = Path(root).resolve()
    issues: list = []
    records = _single(root, issues) + _multi(root, issues, include_drafts)
    records.sort(key=lambda item: item["base_id"])
    summary = {
        "task_linked_base_count": len(records),
        "by_domain": dict(Counter(r["domain"] for r in records)),
        "by_source": dict(Counter(r["source"] for r in records)),
        "unique_declared_environment_configurations": len({r["environment_key"] for r in records}),
        "unique_sandbox_configuration_buckets": len({r["sandbox_configuration_key"] for r in records}),
        "unique_declared_runtime_references": len({r["runtime_key"] for r in records}),
        "bases_with_readable_initial_files": sum(r["availability"]["readable_initial_file_count"] > 0 for r in records),
        "bases_with_local_config": sum(r["availability"]["local_config_readable"] for r in records),
        "bases_with_image_reference": sum(r["availability"]["image_reference_present"] for r in records),
        "bases_with_stored_passing_environment_probe": sum(r["availability"]["runtime_probe_status"] == "stored_passed" for r in records),
        "task_execution_verified": 0, "new_runtime_executions": 0,
    }
    return {"schema_version": "gander-environment-inventory-v1", "root": str(root),
            "generated_at": datetime.now(timezone.utc).isoformat(), "include_drafts": include_drafts,
            "scope": "current manifests only; no archive crawl; no image pull or execution",
            "counting_note": "Task-linked source bases are not independent live sandboxes. Configuration keys are fingerprints of declarations, not runtime verification. Cross-benchmark semantic task overlap is not inferred.",
            "summary": summary, "issues": issues, "records": records}


def write_report(report: dict, output_dir: str | Path) -> None:
    """Write local reports; call only with an explicitly authorized destination."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "inventory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "base_records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in report["records"]), encoding="utf-8")
    header = {k: v for k, v in report.items() if k != "records"}
    (output / "summary.json").write_text(json.dumps(header, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    buckets = {}
    for record in report["records"]:
        key = record["sandbox_configuration_key"]
        buckets.setdefault(key, []).append(record["base_id"])
    (output / "sandbox_buckets.json").write_text(json.dumps(buckets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dir", help="Omit for stdout only (read-only scan)")
    parser.add_argument("--exclude-drafts", action="store_true")
    args = parser.parse_args()
    report = scan_project(args.root, include_drafts=not args.exclude_drafts)
    if args.output_dir:
        write_report(report, args.output_dir)
    else:
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Prepare an auditable RL script manifest, never recycling teacher actions.

Preparation is local and read-only with respect to collection/SFT inputs. An
absent benchmark identity manifest is recorded as an explicit online-run gate.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from .contracts import ContractError, SCHEMA_VERSION, file_sha256


def read_jsonl(path: str | Path):
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"expected object at {path}:{line_number}")
            yield value


def original_identity(row: dict, *, require: bool = True) -> str | None:
    source_ref = row.get("source_ref") or {}
    identity = row.get("original_retained_id") or source_ref.get("source_id") or row.get("original_task_identity")
    if identity:
        return str(identity)
    source = row.get("source") or row.get("benchmark") or source_ref.get("source")
    source_id = row.get("source_task_id") or source_ref.get("source_task_id")
    if source is not None and source_id is not None:
        return f"{source}:{source_id}"
    if require:
        raise ContractError("original task identity missing; sample IDs alone cannot prove benchmark separation")
    return None


def _verify_ref(ref: dict | None, label: str, *, required: bool = False) -> None:
    if not ref:
        if required:
            raise ContractError(f"{label} reference missing")
        return
    path, checksum = ref.get("path"), ref.get("sha256")
    if not path or not checksum:
        raise ContractError(f"{label} needs a path and sha256")
    if not Path(path).is_file() or file_sha256(path) != checksum:
        raise ContractError(f"{label} missing or hash changed: {path}")


def prepare_task_manifest(source_path: str | Path, sft_path: str | Path,
                          output_path: str | Path, benchmark_paths=(), *,
                          selection_path: str | Path | None = None,
                          expected_count: int | None = None,
                          verify_files: bool = True, exclude_benchmark: bool = False,
                          exclude_behaviors=(), expected_source_sha256: str | None = None,
                          expected_sft_sha256: str | None = None,
                          expected_benchmark_hashes: dict[str, str] | None = None) -> dict:
    source_path, sft_path, output_path = map(Path, (source_path, sft_path, output_path))
    report_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    if output_path.exists() or report_path.exists():
        raise ContractError("output already exists; choose a new versioned manifest path")
    for path, expected, label in [(source_path, expected_source_sha256, "source inventory"),
                                  (sft_path, expected_sft_sha256, "SFT manifest")]:
        if expected is not None and file_sha256(path) != expected:
            raise ContractError(f"approved {label} hash changed: {path}")
    exclude_behaviors = sorted(set(exclude_behaviors))
    if any(not isinstance(behavior, str) or not behavior for behavior in exclude_behaviors):
        raise ContractError("excluded behavior names must be nonempty strings")
    source_rows = list(read_jsonl(source_path))
    if not source_rows:
        raise ContractError("empty source task inventory")
    if expected_count is not None and len(source_rows) != expected_count:
        raise ContractError(f"expected {expected_count} tasks, found {len(source_rows)}")
    if selection_path is None:
        paths = {r.get("selection_path") for r in source_rows if r.get("selection_path")}
        if len(paths) == 1:
            selection_path = next(iter(paths))
    selection = {}
    if selection_path:
        for row in read_jsonl(selection_path):
            sid = row.get("sample_id") or row.get("id")
            if sid in selection:
                raise ContractError(f"duplicate authoring identity {sid}")
            selection[sid] = original_identity(row)
    sft_ids, sft_original_ids = set(), set()
    for row in read_jsonl(sft_path):
        sid = row.get("sample_id") or row.get("id")
        if not sid or sid in sft_ids:
            raise ContractError("SFT manifest sample IDs missing or duplicate")
        sft_ids.add(sid)
        identity = original_identity(row, require=False) or selection.get(sid)
        if not identity:
            raise ContractError(f"cannot map SFT task {sid} to its original identity; provide selection_path")
        sft_original_ids.add(identity)
    benchmark_paths = [Path(path) for path in benchmark_paths]
    if expected_benchmark_hashes and set(expected_benchmark_hashes) != {str(path) for path in benchmark_paths}:
        raise ContractError("expected benchmark hashes must identify every supplied benchmark path exactly")
    benchmark_ids = set()
    for path in benchmark_paths:
        expected = (expected_benchmark_hashes or {}).get(str(path))
        if expected is not None and file_sha256(path) != expected:
            raise ContractError(f"approved benchmark identity hash changed: {path}")
        for row in read_jsonl(path):
            benchmark_ids.add(original_identity(row))
    seen_ids, seen_original, manifest_rows, excluded = set(), set(), [], []
    for row in source_rows:
        sid, identity = row.get("sample_id"), original_identity(row)
        if not sid or sid in seen_ids or identity in seen_original:
            raise ContractError(f"duplicate or missing RL task identity: {sid}")
        if sid in sft_ids or identity in sft_original_ids or row.get("in_current_sft"):
            raise ContractError(f"RL task overlaps current SFT: {sid} / {identity}")
        seen_ids.add(sid)
        seen_original.add(identity)
        reasons = []
        if row.get("behavior_id") in exclude_behaviors:
            reasons.append("user_excluded_behavior")
        if identity in benchmark_ids:
            if not exclude_benchmark:
                raise ContractError(f"RL task overlaps formal benchmark: {identity}")
            reasons.append("formal_benchmark_identity_overlap")
        if reasons:
            excluded.append({"sample_id": sid, "original_task_identity": identity,
                             "behavior_id": row.get("behavior_id"), "source": row.get("source"),
                             "reason": reasons[0], "reasons": reasons,
                             "all_attempts_normal_count": row.get("all_attempts_normal_count", 0)})
            continue
        if row.get("held_missing_original_image"):
            raise ContractError(f"original-image held task must remain excluded: {sid}")
        if selection and selection.get(sid) != identity:
            raise ContractError(f"inventory/authoring identity mismatch: {sid}")
        generation = row.get("generation") or {}
        script_ref = {"path": generation.get("script_path"), "sha256": generation.get("script_sha256")}
        source_ref = {"path": row.get("original_task_path"), "sha256": generation.get("source_sha256")}
        if row.get("authoring_status", "generated") != "generated":
            raise ContractError(f"script not successfully generated: {sid}")
        if verify_files:
            _verify_ref(script_ref, "script", required=True)
            _verify_ref(source_ref, "original source", required=True)
            _verify_ref(row.get("native_acceptance_ref"), "native acceptance", required=True)
        manifest_rows.append({**row, "schema_version": SCHEMA_VERSION,
                              "original_task_identity": identity,
                              "script_ref": script_ref, "source_ref": source_ref,
                              "rl_eligibility": {"not_in_current_sft": True,
                                                 "allow_historical_normal_not_in_sft": True,
                                                 "original_image_not_held": True,
                                                 "benchmark_identity_checked": bool(benchmark_paths),
                                                 "excluded_behaviors": exclude_behaviors,
                                                 "sampling": "current_frozen_policy_online_only",
                                                 "historical_actions_or_rewards_reusable": False}})
    if not manifest_rows:
        raise ContractError("no RL tasks remain after identity exclusion")
    summary = {"schema_version": SCHEMA_VERSION, "tasks": len(manifest_rows),
               "source_inventory": {"path": str(source_path), "sha256": file_sha256(source_path)},
               "sft_manifest": {"path": str(sft_path), "sha256": file_sha256(sft_path), "rows": len(sft_ids)},
               "selection": {"path": str(selection_path), "sha256": file_sha256(selection_path)} if selection_path else None,
               "benchmark_identity_manifests": [{"path": str(p), "sha256": file_sha256(p)} for p in benchmark_paths],
               "benchmark_identity_checked": bool(benchmark_paths), "benchmark_identities": len(benchmark_ids),
               "source_task_count": len(source_rows),
               "excluded_behaviors": exclude_behaviors,
               "excluded_tasks": excluded,
               "excluded_benchmark_tasks": [r for r in excluded if "formal_benchmark_identity_overlap" in r["reasons"]],
               "behavior_exclusion_count": sum("user_excluded_behavior" in r["reasons"] for r in excluded),
               "benchmark_exclusion_count": sum("formal_benchmark_identity_overlap" in r["reasons"] for r in excluded),
               "exclusion_intersection_count": sum(len(r["reasons"]) == 2 for r in excluded),
               "excluded_union_count": len(excluded),
               "excluded_by_behavior": dict(Counter(r["behavior_id"] for r in excluded)),
               "intersection_by_behavior": dict(Counter(r["behavior_id"] for r in excluded if len(r["reasons"]) == 2)),
               "online_data_gate_passed": bool(benchmark_paths) and verify_files,
               "pending": ([] if benchmark_paths else ["provide formal benchmark original-task identity manifests before online rollout"]) +
                          ([] if verify_files else ["verify all immutable source files before online rollout"]),
               "historical_normal_allowed": sum(bool(r.get("all_attempts_normal_count")) for r in manifest_rows),
               "historical_normal_source_count": sum(bool(r.get("all_attempts_normal_count")) for r in source_rows),
               "historical_normal_excluded": sum(bool(r.get("all_attempts_normal_count")) for r in excluded),
               "by_source": dict(Counter(r.get("source", "unknown") for r in manifest_rows)),
               "by_behavior": dict(Counter(r.get("behavior_id", "unknown") for r in manifest_rows)),
               "by_pipeline": dict(Counter(r.get("pipeline", "unknown") for r in manifest_rows)),
               "expected_input_hashes": {"source": expected_source_sha256, "sft": expected_sft_sha256,
                                         "benchmark": expected_benchmark_hashes or {}},
               "output": str(output_path), "source_files_verified": verify_files}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves all prior manifests; no cleanup/deletion.
    with output_path.open("x", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary["output_sha256"] = file_sha256(output_path)
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return summary


def freeze_benchmark_identities(manifest_paths, output_path: str | Path,
                                *, selection_path: str | Path) -> dict:
    """Resolve only explicitly listed benchmark samples and their provenance.

    No recursive directory scans. Formal backend-return snapshots may originate
    in the 30k collection, so resolve source_sample_id, not the new snapshot ID.
    All input files used for identity resolution are recorded with SHA256.
    """
    output_path = Path(output_path)
    report_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    if output_path.exists() or report_path.exists():
        raise ContractError("benchmark identity output already exists")
    authoring = {r["sample_id"]: original_identity(r) for r in read_jsonl(selection_path)}
    authoring_hash = file_sha256(selection_path)
    rows, sources = [], []
    for manifest_path in map(Path, manifest_paths):
        root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text())
        samples = manifest["samples"]
        sources.append({"path": str(manifest_path), "sha256": file_sha256(manifest_path), "samples": len(samples)})
        for sample in samples:
            selection = sample.get("selection") or {}
            identity = selection.get("source_id")
            refs = [{"path": str(manifest_path), "sha256": sources[-1]["sha256"]}]
            source_sample = sample.get("source_sample_id", sample["sample_id"])
            if not identity and source_sample in authoring:
                identity = authoring[source_sample]
                refs.append({"path": str(selection_path), "sha256": authoring_hash})
            if not identity:
                directory = root / sample["path"]
                provenance_path = directory / "provenance.json"
                provenance = json.loads(provenance_path.read_text())
                refs.append({"path": str(provenance_path), "sha256": file_sha256(provenance_path)})
                script_path = provenance.get("retained607_row", {}).get("script_path")
                if not script_path and provenance.get("source_directory"):
                    source_provenance_path = Path(provenance["source_directory"]) / "provenance.json"
                    source_provenance = json.loads(source_provenance_path.read_text())
                    refs.append({"path": str(source_provenance_path), "sha256": file_sha256(source_provenance_path)})
                    script_path = source_provenance.get("script_path")
                if not script_path and (directory / "source_evidence/script.evaluator_only.json").is_file():
                    script_path = directory / "source_evidence/script.evaluator_only.json"
                if not script_path:
                    raise ContractError(f"benchmark original task unresolved: {sample['sample_id']}")
                script = json.loads(Path(script_path).read_text())
                identity = script.get("task_ref", {}).get("task_id") or original_identity(script, require=False)
                refs.append({"path": str(script_path), "sha256": file_sha256(script_path)})
            if not identity:
                raise ContractError(f"benchmark task identity missing: {sample['sample_id']}")
            rows.append({"original_task_identity": identity, "sample_id": sample["sample_id"],
                         "source_sample_id": source_sample, "benchmark": sample.get("benchmark"),
                         "split": sample.get("split"), "benchmark_manifest": str(manifest_path),
                         "identity_evidence": refs})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {"rows": len(rows), "unique_original_tasks": len({r["original_task_identity"] for r in rows}),
               "sources": sources, "output": str(output_path), "output_sha256": file_sha256(output_path),
               "all_identities_resolved": True}
    with report_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection")
    parser.add_argument("--benchmark", action="append", default=[])
    parser.add_argument("--expected-count", type=int, default=2498)
    parser.add_argument("--exclude-benchmark", action="store_true", help="Explicitly exclude formal benchmark identity collisions and list every excluded task")
    parser.add_argument("--exclude-behavior", action="append", default=[], help="Explicitly exclude this entire behavior; repeat for multiple behaviors")
    parser.add_argument("--source-sha256", help="Frozen approved source inventory SHA256")
    parser.add_argument("--sft-sha256", help="Frozen approved SFT manifest SHA256")
    parser.add_argument("--benchmark-sha256", action="append", default=[], help="Frozen benchmark identity SHA256, in the same order as --benchmark")
    args = parser.parse_args(argv)
    if args.benchmark_sha256 and len(args.benchmark_sha256) != len(args.benchmark):
        parser.error("provide one --benchmark-sha256 per --benchmark, in matching order")
    print(json.dumps(prepare_task_manifest(args.source, args.sft, args.output, args.benchmark,
                                          selection_path=args.selection,
                                          expected_count=args.expected_count,
                                          exclude_benchmark=args.exclude_benchmark,
                                          exclude_behaviors=args.exclude_behavior,
                                          expected_source_sha256=args.source_sha256,
                                          expected_sft_sha256=args.sft_sha256,
                                          expected_benchmark_hashes=dict(zip(args.benchmark, args.benchmark_sha256))),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

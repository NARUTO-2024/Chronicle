"""Explicit commands: inspect/package validation never starts an experiment."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

from .data import CHANNELS, harness_name_free, read, sha, write
from .snapshot_view import history_evidence_file


def root_dir():
    from .service_config import package_root
    return package_root()


def sample_path(root, sample_id):
    rows = read(root / "manifest.json")["samples"]
    row = next((r for r in rows if r["sample_id"] == sample_id), None)
    if row is None:
        raise ValueError("Unknown sample: " + sample_id)
    return root / row["path"]


def _history_events(value):
    return value["events"] if isinstance(value, dict) else value


def _message_text(message):
    content = message["content"]
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    raise ValueError("Unsupported USER model content")


def _replace_message_text(message, text):
    if isinstance(message["content"], str):
        message["content"] = text
        return
    parts = [p for p in message["content"] if isinstance(p, dict) and "text" in p]
    if len(parts) != 1:
        raise ValueError("Ambiguous USER model content")
    parts[0]["text"] = text


def _published_notes_original(root, folder):
    """Validate the new USER-only layer, return its exact pre-notes context.

    Speech adaptation verdicts belong to this retained context. They are never
    relabelled as semantic approval of the later notes representation.
    """
    path = folder / "literal_notes.evaluator_only.json"
    if not path.exists():
        return folder
    record = read(path)
    if record.get("status") != "published":
        raise ValueError("Formal notes snapshot is not published")
    from .evaluation.literal_note_context import snapshot_context
    if snapshot_context(folder) is None:
        raise ValueError("Published notes lack actual Docker proof")
    root, folder = root.resolve(), folder.resolve()
    retained = root / "paper-benchamark/literal_notes_migration_20261104/before"
    provenance = record["provenance"]
    explicit = provenance.get("original_backup_directory")
    if explicit is None:
        before = retained / folder.relative_to(root)
    else:
        relative = Path(explicit)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Notes original directory must be benchmark-relative")
        before = (root / relative).resolve(strict=True)
        if not before.is_relative_to(retained.resolve()):
            raise ValueError("Notes original directory is outside retained release evidence")
    # Each published view must point at the exact layer it reverses. Prior
    # published snapshots can remain unchanged in a new release; silently
    # treating a previous notes layer as an original context is not supported.
    if (before / "literal_notes.evaluator_only.json").exists():
        raise ValueError("Notes source already has a derived layer; retain its chain or rebuild from its original context")
    proofs = provenance["source_files"]
    backend_return = read(folder / "sample.json")["split"] == "single_turn/backend_returns"
    current_name = "current_backend_input.json" if backend_return else "current_user_input.json"
    required = {"history.json", current_name, "frontend_input.gander.json", "checklist.json", "sample.json"}
    if not required <= set(proofs):
        raise ValueError("Notes source context proofs are incomplete")
    changed = {"history.json", "current_user_input.json", "frontend_input.gander.json", "public_history.json", "provenance.json"}
    for name, proof in proofs.items():
        if name != Path(name).name:
            raise ValueError("Invalid notes source filename")
        source = Path(proof["path"])
        source = source if source.is_absolute() else root / source
        if source.resolve(strict=True) != (before / name).resolve() or not source.resolve().is_relative_to(root):
            raise ValueError("Notes source proof is not its own package-local before file")
        if sha(source) != proof["sha256"]:
            raise ValueError("Changed retained pre-notes source: " + name)
        if name not in changed and sha(history_evidence_file(folder, name)) != proof["sha256"]:
            from .checklist_revisions import verifies_checklist_revision
            if name != "checklist.json" or not verifies_checklist_revision(root, folder, proof["sha256"]):
                raise ValueError("Non-USER source evidence changed: " + name)
    if (folder / "speech_adaptation.json").exists() != ("speech_adaptation.json" in proofs):
        raise ValueError("Original speech adaptation evidence missing or substituted")
    history, current, model = [read(history_evidence_file(folder, name)) for name in
                              ("history.json", current_name, "frontend_input.gander.json")]
    original_history, original_current, original_model = [read(before / name) for name in
                              ("history.json", current_name, "frontend_input.gander.json")]
    restored_history, restored_current, restored_model = map(deepcopy, (history, current, model))
    events, old_events = _history_events(restored_history), _history_events(original_history)
    seen = set()
    for change in record["rewrites"]:
        index = change["model_input_index"]
        if type(index) is not int or index < 0 or index >= len(restored_model["input"]) or index in seen:
            raise ValueError("Invalid or duplicate notes USER input binding")
        seen.add(index)
        if change["location"] == "current":
            if backend_return:
                raise ValueError("Notes cannot rewrite the current backend delivery as USER text")
            event, original_event = restored_current, original_current
        elif change["location"] == "history":
            position = change["history_position"]
            if type(position) is not int or position < 0 or position >= len(events):
                raise ValueError("Invalid notes history position")
            event, original_event = events[position], old_events[position]
            if event.get("channel") != "user_to_frontend":
                raise ValueError("Notes rewrite targets a non-USER event")
        else:
            raise ValueError("Unexpected notes rewrite location")
        if (event["id"].removeprefix("U:") != change["event_id"].removeprefix("U:") or
                original_event["text"] != change["original_text"] or event["text"] != change["rewritten_text"]):
            raise ValueError("Notes rewrite does not bind exact old/current USER text")
        message = restored_model["input"][index]
        original_message = original_model["input"][index]
        if (message.get("role") != "user" or original_message.get("role") != "user" or
                _message_text(message) != change["rewritten_text"] or _message_text(original_message) != change["original_text"]):
            raise ValueError("Notes USER model input binding differs")
        event["text"] = change["original_text"]
        _replace_message_text(message, change["original_text"])
    if (restored_history != original_history or restored_current != original_current or restored_model != original_model):
        raise ValueError("Notes changed content outside authorized USER text")
    if "public_history.json" in proofs:
        public, original_public = read(history_evidence_file(folder, "public_history.json")), read(before / "public_history.json")
        messages = public["messages"] if isinstance(public, dict) else public
        for change in record["rewrites"]:
            if change["location"] != "history":
                continue
            matches = [m for m in messages if m.get("role") == "user" and
                       m.get("history_position") == change["history_position"] and m.get("text") == change["rewritten_text"]]
            if len(matches) != 1:
                raise ValueError("Notes public USER history binding differs")
            matches[0]["text"] = change["original_text"]
        if public != original_public:
            raise ValueError("Notes changed other public history")
    return before


def _validate_speech_adaptation(folder, sample_id):
    """Unchanged historical checks, against the layer the verdict approved."""
    adaptation_path = folder / "speech_adaptation.json"
    if not adaptation_path.exists():
        return
    adaptation = read(adaptation_path)
    assert adaptation["model"] == "qwen3.8-max"
    assert (adaptation["requested_word_limit"], adaptation["accepted_word_limit"]) in {(200, 220), (300, 300)}
    for name, expected in adaptation["adapted_hashes"].items():
        assert sha(history_evidence_file(folder, name)) == expected, "Changed adapted snapshot: " + sample_id
    original_checklist = adaptation["original_hashes"]["checklist.json"]
    if sha(folder / "checklist.json") != original_checklist:
        from .checklist_revisions import verifies_checklist_revision
        package = next(p for p in folder.parents if (p / "evaluation_contract.json").is_file())
        assert verifies_checklist_revision(package, folder, original_checklist), "Changed rubric without audited revision"
    events = _history_events(read(folder / "history.json"))
    current = read(folder / "current_user_input.json")
    public = {e["id"]: e for e in events if e["channel"] in {"user_to_frontend", "frontend_to_user"}}
    public[current["id"]] = current
    for event_id, replacement in adaptation["utterances"].items():
        assert public[event_id]["text"] == replacement["text"]
        assert 0 < len(replacement["text"].split()) <= adaptation["accepted_word_limit"]
        verdict = replacement["verdict"]
        assert verdict["acceptable"] is True
        assert all(verdict.get(key) == [] for key in
                   ("missing_information", "added_information", "changed_meaning", "speech_problems"))
        assert replacement["review_version"] in {"source_units_v2", "execution_invariants_v3"}
        if replacement["review_version"] == "execution_invariants_v3":
            assert verdict.get("review_policy") == "execution_invariants_v3"
            assert all(verdict.get("protected_invariants", {}).get(key) is True for key in
                       ("conditions_and_dependencies", "authorization_scope",
                        "uncertainty_and_evidence", "task_execution_and_interaction"))


def validate(root):
    release = root / "provenance/release_manifest.json"
    if release.exists():
        for name, expected in read(release)["files"].items():
            if sha(root / name) != expected:
                raise ValueError("Release file changed since freeze: " + name)
    manifest = read(root / "manifest.json")
    rows = manifest["samples"]
    assert len(rows) == len({r["sample_id"] for r in rows}) == manifest["sample_count"]
    assert {str(p.parent.relative_to(root)) for p in (root / "data").rglob("sample.json")} == {r["path"] for r in rows}, "Unindexed sample directories"
    counts = Counter((r["split"], r["domain"]) for r in rows)
    expected_counts = {(split, domain): count for split, domains in manifest["counts"].items()
                       for domain, count in domains.items()}
    assert counts == expected_counts, "Manifest domain counts do not match actual samples"
    selection = read(root / "selection.json")
    assert {(r["sample_id"], r["split"], r["domain"]) for r in rows} == {
        (r["sample_id"], split, r["domain"])
        for split, group in selection["splits"].items() for r in group
    }, "Selection and dataset manifest disagree"
    expected_ids = {"user_content", "persona_consistency", "backend_tool_choice", "backend_tool_arguments"}
    history_events = 0
    for row in rows:
        folder = root / row["path"]
        checklist = read(folder / "checklist.json")["checklist"]
        backend_return = row["split"] == "single_turn/backend_returns"
        criteria = {"persona_consistency", "faithful_relay"} if backend_return else expected_ids
        assert len(checklist) == len(criteria) and {c["id"] for c in checklist} == criteria, row["sample_id"]
        assert harness_name_free(checklist), "Harness-specific criterion: " + row["sample_id"]
        if row["split"] == "end_to_end":
            meta = read(folder / "sample.json")
            assert sha(folder / "original_source.json") == meta["source_sha256"]
            source = read(folder / "original_source.json")
            assert read(folder / "evaluation/contract.json") == source["evaluation_contract"]
            assert read(folder / "script.json")["primary_interaction"]["node_id"] == row["interaction_node_id"]
            assert len(meta["selection"]["source_image_mapping"]["image_id"]) > 0
        else:
            from .snapshots import load_snapshot
            snap = load_snapshot(folder)
            events = snap["history"]
            history_events += len(events)
            assert all(e["channel"] in CHANNELS for e in events)
            assert len({e["id"] for e in events}) == len(events)
            if backend_return:
                from .backend_snapshots import validate_backend_snapshot
                validate_backend_snapshot(folder)
                # These are exact historical utterances at a real consumed
                # backend boundary. The old USER-snapshot adaptation limit is
                # not a license to truncate or reject genuine long history.
                assert all(isinstance(e.get("text"), str) and e["text"].strip()
                           for e in events if e["channel"] in {"user_to_frontend", "frontend_to_user"})
                original = _published_notes_original(root, folder)
                if original != folder:
                    validate_backend_snapshot(original)
                continue
            current = snap["current_user_input"]
            for utterance in [e for e in events if e["channel"] in
                              {"user_to_frontend", "frontend_to_user"}] + [current]:
                assert 0 < len(utterance["text"].split()) <= 300, (
                    "Public speech outside 1–300 words: " + row["sample_id"] + "/" + utterance["id"])
            current_ids = {current["id"], "U:" + current["id"]}
            assert all(e["id"] not in current_ids for e in events)
            payload = read(folder / "frontend_input.gander.json")
            assert set(payload) == {"instructions", "input", "tools"}
            assert not any(e.get("type") == "reasoning" for e in payload["input"])
            last = payload["input"][-1]
            assert last.get("role") == "user" and last["content"] == current["text"]
            adaptation_source = _published_notes_original(root, folder)
            _validate_speech_adaptation(adaptation_source, row["sample_id"])
    from .runtime.bootstrap import inspect_runtime
    runtime = inspect_runtime(root)
    return {"status": "passed", "samples": len(rows), "four_channel_history_events": history_events,
            "counts": {f"{k[0]}:{k[1]}": v for k,v in counts.items()}, "runtime": runtime,
            "scope": "offline package structure, source contracts and runtime integrity; no Docker or model calls"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root_dir())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    sub.add_parser("list")
    run = sub.add_parser("run-e2e")
    run.add_argument("sample_id")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--config", type=Path)
    render = sub.add_parser("render-snapshot")
    render.add_argument("sample_id")
    render.add_argument("--adapter", default="gander")
    render.add_argument("--output", type=Path, required=True)
    snapshot = sub.add_parser("run-snapshot")
    snapshot.add_argument("sample_id")
    snapshot.add_argument("--output", type=Path, required=True)
    snapshot.add_argument("--system", default="gander_benchmark.snapshots:qwen_gander")
    snapshot.add_argument("--score", action="store_true")
    score = sub.add_parser("score-snapshot")
    score.add_argument("sample_id")
    score.add_argument("candidate", type=Path)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if args.command == "validate":
        value = validate(root)
        write(root / "audit/validation.json", value)
    elif args.command == "list":
        value = [{k: r[k] for k in ("sample_id", "split", "domain", "benchmark")} for r in read(root / "manifest.json")["samples"]]
    elif args.command == "run-e2e":
        from .runtime.episode import run_sample
        cfg = read(args.config or root / "configs/runtime.example.json")
        value = asyncio.run(run_sample(sample_path(root, args.sample_id), args.output, package_root=root, runtime_config=cfg))
    elif args.command == "render-snapshot":
        from .snapshots import render
        write(args.output, render(sample_path(root, args.sample_id), args.adapter))
        value = {"output": str(args.output), "model_calls": 0}
    elif args.command == "run-snapshot":
        from .runtime.contracts import load_factory
        from .snapshots import score_candidate
        folder = sample_path(root, args.sample_id)
        if args.output.exists():
            raise FileExistsError("Preserve existing prediction; choose a fresh output path")
        value = load_factory(args.system)(folder)
        write(args.output, value)
        if args.score:
            result = score_candidate(folder, value)
            write(args.output.with_suffix(".score.json"), result)
        value = {"output": str(args.output), "scored": args.score}
    else:
        from .snapshots import score_candidate
        value = score_candidate(sample_path(root, args.sample_id), read(args.candidate))
        write(args.output, value)
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

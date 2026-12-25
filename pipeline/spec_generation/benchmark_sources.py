"""Read original benchmark tasks and native contracts for one-to-one rewriting.

Existing rewritten datasets are provenance containers only. Their generated
episodes, personas and rules are never promoted to original task evidence.
This module performs no model calls, networking, image operations or execution.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class _Reader:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.offsets: dict[str, list[int]] = {}

    def path(self, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.root / path
            if not path.exists():
                for family in ("dualbrain_coord_bench", "multiturn_user_sim_bench"):
                    candidate = self.root / family / value
                    if candidate.exists():
                        path = candidate
                        break
        path = path.resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"SOURCE_PATH_OUTSIDE_PROJECT:{value}")
        return path

    def read(self, ref: dict) -> tuple[Any, dict]:
        path = self.path(ref["path"])
        line = ref.get("line") if path.suffix == ".jsonl" else None
        with path.open("rb") as handle:
            if line is not None:
                if not isinstance(line, int) or line < 1:
                    raise ValueError(f"INVALID_SOURCE_LINE:{line}")
                key = str(path)
                if key not in self.offsets:
                    positions = []
                    while True:
                        offset = handle.tell()
                        raw = handle.readline()
                        if not raw:
                            break
                        positions.append(offset)
                    self.offsets[key] = positions
                if line > len(self.offsets[key]):
                    raise ValueError(f"SOURCE_LINE_OUT_OF_RANGE:{path}:{line}")
                handle.seek(self.offsets[key][line - 1])
                raw = handle.readline()
            else:
                raw = handle.read()
        parsed = json.loads(raw)
        return parsed, {"path": str(path), "line": line, "raw_record_sha256": hashlib.sha256(raw).hexdigest(),
                        "raw_record_bytes": len(raw)}

    def text(self, path: str | Path) -> tuple[str, dict]:
        resolved = self.path(path)
        raw = resolved.read_bytes()
        return raw.decode("utf-8"), {"path": str(resolved), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _resolve_source(reader: _Reader, row: dict) -> tuple[dict, dict]:
    errors = []
    for ref in row.get("source_refs", []):
        try:
            value, evidence = reader.read(ref)
            pointer = ref.get("source_pointer")
            if pointer:
                for part in pointer.strip("/").split("/"):
                    value = value[part.replace("~1", "/").replace("~0", "~")]
            elif isinstance(value, dict) and isinstance(value.get("source"), dict):
                value = value["source"]
            if not isinstance(value, dict):
                raise ValueError("SOURCE_OBJECT_REQUIRED")
            return value, evidence
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{type(exc).__name__}:{exc}")
    raise ValueError(f"ORIGINAL_SOURCE_UNAVAILABLE:{row.get('base_id')}:{errors}")


def _decoded(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _task(source: dict, benchmark: str) -> dict:
    native = source.get("original_task", {})
    requirements: dict[str, Any] = {}
    if benchmark == "SWE-Together":
        instruction = source.get("original_instruction", "")
        requirements = {key: source[key] for key in ("original_user_simulation_prompt", "oracle_intents") if key in source}
    elif benchmark == "SWE-Interact":
        instruction = source.get("instruction", "")
        requirements = {"workflow_steps": source.get("workflow_steps", []),
                        "original_step_configuration": source.get("task_config", {}).get("steps", [])}
    elif benchmark == "SWE-TaskFlow":
        upstream = source.get("upstream_record", {})
        instruction = upstream.get("problem_statement") or source.get("taskflow_primary_record", {}).get("problem_statement", "")
        requirements = {key: upstream[key] for key in ("requirements", "interface", "repo", "base_commit") if key in upstream}
        primary = source.get("taskflow_primary_record", {})
        requirements["reference_qa_and_facts"] = {key: _decoded(primary[key]) for key in (
            "questions", "facts", "documentation") if key in primary}
    elif benchmark == "tau2-bench":
        native = source.get("source_record", {})
        scenario = native.get("user_scenario", source.get("user_simulator", {}).get("task_scenario", {}))
        instructions = scenario.get("instructions", {}) if isinstance(scenario, dict) else scenario
        instruction = instructions if isinstance(instructions, str) else json.dumps(instructions, ensure_ascii=False, indent=2) if instructions else ""
        requirements = {"user_scenario": scenario, "description": native.get("description"), "initial_state": native.get("initial_state")}
    elif benchmark == "ToolSandbox":
        simulator = source.get("user_simulator", {})
        messages = simulator.get("visible_initial_user_messages", [])
        visible = [m.get("content", "") for m in messages if isinstance(m, dict) and str(m.get("sender", "USER")).upper() == "USER"]
        initial = "\n\n".join(value for value in visible if isinstance(value, str) and value.strip())
        contract = simulator.get("task_instruction", "")
        instruction = "\n\n".join(value for value in (initial, contract) if isinstance(value, str) and value.strip())
        requirements = {"visible_initial_user_messages": messages, "native_user_simulator_contract": contract,
                        "agent_policy": simulator.get("agent_policy", [])}
    else:
        instruction = native.get("problem_statement", native.get("task", ""))
        requirements = {key: native[key] for key in ("requirements", "interface", "hints_text", "username", "date", "weekday", "time")
                        if key in native and native[key] not in (None, "")}
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError(f"ORIGINAL_INSTRUCTION_UNAVAILABLE:{benchmark}:{source.get('task_id', source.get('source_sample_id'))}")
    title = source.get("task_config", {}).get("metadata", {}).get("display_title")
    title = title or source.get("task_id") or native.get("instance_id") or instruction.splitlines()[0][:160]
    return {"title": title, "instruction": instruction, "original_requirements": requirements}


def _evaluation(source: dict, benchmark: str) -> dict:
    if benchmark == "SWE-Together":
        value = source.get("original_evaluation")
    elif benchmark in {"SWE-Interact", "SWE-TaskFlow", "ToolSandbox", "tau2-bench"}:
        value = source.get("evaluation")
    else:
        native = source.get("original_task", {})
        fields = ("evaluation", "evaluation_criteria", "eval_script", "eval_type", "log_parser", "test_patch",
                  "FAIL_TO_PASS", "PASS_TO_PASS", "fail_to_pass", "pass_to_pass")
        value = {key: native[key] for key in fields if key in native}
        assets = source.get("assets", {})
        references = {key: assets[key] for key in ("evaluation_entrypoint", "evaluation_functions", "acceptance_config", "harness", "hidden_test_patch") if key in assets}
        if references:
            value["native_asset_references"] = references
    if not isinstance(value, dict) or not value:
        raise ValueError(f"NATIVE_EVALUATION_UNAVAILABLE:{benchmark}:{source.get('task_id', source.get('source_sample_id'))}")
    return value


def _evaluation_assets(source: dict, benchmark: str, reader: _Reader) -> list[dict]:
    assets = []
    if benchmark == "SWE-Together":
        for path, content in source.get("original_evaluation", {}).get("test_files", {}).items():
            assets.append({"path": path, "content": content, "sha256": hashlib.sha256(content.encode()).hexdigest()})
    elif benchmark in {"SWE-Interact", "SWE-TaskFlow"}:
        evaluation = source.get("evaluation", {})
        for entry in evaluation.get("files", evaluation.get("test_assets", [])):
            if not isinstance(entry, dict):
                continue
            asset = dict(entry)
            blob = source.get("blobs", {}).get(entry.get("sha256"), {})
            if isinstance(blob, dict) and isinstance(blob.get("content"), str):
                asset["content"] = blob["content"]
            elif "content" not in asset and entry.get("path"):
                path = Path(entry["path"])
                if not path.is_absolute() and source.get("task_path"):
                    path = Path(source["task_path"]) / path
                try:
                    asset["content"], evidence = reader.text(path)
                    asset["resolved_file"] = evidence
                except (OSError, ValueError, UnicodeError) as exc:
                    asset["read_error"] = type(exc).__name__
            assets.append(asset)
    else:
        for key in ("evaluation_entrypoint", "evaluation_functions"):
            entry = source.get("assets", {}).get(key)
            if isinstance(entry, dict):
                asset = dict(entry)
                try:
                    asset["content"], evidence = reader.text(entry["path"])
                    asset["resolved_file"] = evidence
                except (OSError, KeyError, ValueError, UnicodeError) as exc:
                    asset["read_error"] = type(exc).__name__
                assets.append(asset)
    return assets


def _trajectory(source: dict, benchmark: str, reader: _Reader) -> dict:
    if benchmark == "SWE-Together":
        manifest = source.get("file_manifest", {})
        base = source.get("source_task_path")
        candidates = []
        entry = manifest.get("original_session.json", {})
        if entry.get("source_path"):
            candidates.append(entry["source_path"])
        if base:
            candidates.append(str(Path(base) / "original_session.json"))
        errors = []
        for path in dict.fromkeys(candidates):
            try:
                session, ref = reader.read({"path": path})
                messages = session.get("messages") if isinstance(session, dict) else session
                if not isinstance(messages, list):
                    raise ValueError("ORIGINAL_SESSION_MESSAGES_MISSING")
                return {"status": "actual_original", "kind": "observed_original_session", "events": messages,
                        "native_session": session, "provenance": ref,
                        "note": "Observed original source session; historical outcomes are evidence, not guaranteed outcomes for the new run."}
            except (OSError, ValueError, KeyError) as exc:
                errors.append(type(exc).__name__)
        bundle_path = source.get("source_bundle_path")
        if bundle_path:
            try:
                bundle, ref = reader.read({"path": bundle_path})
                session = bundle.get("original_session")
                if isinstance(session, dict) and isinstance(session.get("messages"), list):
                    return {"status": "actual_original", "kind": "observed_original_session", "events": session["messages"],
                            "native_session": session, "provenance": ref, "note": "Original session preserved inside the source bundle."}
            except (OSError, ValueError, KeyError) as exc:
                errors.append(type(exc).__name__)
        return {"status": "unavailable", "kind": "original_session_missing", "events": [], "read_errors": errors,
                "note": "Oracle intents and simulator requirements remain available; no actual dialogue is invented."}
    if benchmark == "SWE-Interact":
        return {"status": "staged_source_no_observed_session", "kind": "original_staged_instructions",
                "events": source.get("workflow_steps", []), "source_turn_evidence": source.get("source_turn_evidence", {}),
                "note": "Native staged instructions and a dynamic user simulator, not an observed completed dialogue."}
    if benchmark == "SWE-TaskFlow":
        primary = source.get("taskflow_primary_record", {})
        return {"status": "staged_source_no_observed_session", "kind": "original_taskflow_prompts_and_qa",
                "events": source.get("source_prompts", []), "active_qa_questions": source.get("active_qa_questions", []),
                "native_phase_plan": _decoded(primary.get("hybrid")), "source_turn_evidence": source.get("source_turn_evidence", {}),
                "note": "Original fixed prompt/QA structure; golden proof executions are reference artifacts, not observed user-agent conversation."}
    if benchmark in {"tau2-bench", "ToolSandbox"}:
        return {"status": "dynamic_no_fixed_trajectory", "kind": "native_user_simulator_contract", "events": [],
                "source_turn_evidence": source.get("source_turn_evidence", {}),
                "note": "The source uses runtime-generated user responses. Initialization/few-shot messages are not a completed original task trajectory."}
    return {"status": "unavailable", "kind": "original_single_task_definition", "events": [],
            "native_status": source.get("reference_trajectory_status"),
            "note": "Original task and native acceptance are supplied; no observed conversation is claimed."}


class _ModelView:
    def __init__(self):
        self.truncations: list[dict] = []
        self.result_remaining = 16000
        self.assistant_remaining = 14000
        self.code_argument_remaining = 10000

    def clip(self, text: str, path: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        self.truncations.append({"path": path, "original_characters": len(text), "retained_characters": limit,
                                 "sha256": hashlib.sha256(text.encode()).hexdigest(), "full_content_preserved_locally": True})
        return text[:limit] + "\n[Historical output excerpt truncated; full source is preserved locally.]"

    def trajectory(self, value: Any, path="source_trajectory", *, result=False, arguments=False, assistant=False) -> Any:
        if isinstance(value, dict):
            if path == "source_trajectory" and value.get("status") == "actual_original" and isinstance(value.get("events"), list):
                return {**{key: item for key, item in value.items() if key not in {"events", "native_session"}},
                        "events": self.observed_events(value["events"]),
                        "event_representation": "Original order and user text retained; duplicate call copies and source telemetry removed. Historical implementation/output excerpts are bounded."}
            role = str(value.get("role", "")).casefold()
            kind = str(value.get("type", "")).casefold()
            if kind in {"image", "image_url", "audio", "input_audio", "video"}:
                self.truncations.append({"path": path, "reason": "binary_media_not_sent_to_text_model",
                                         "sha256": fingerprint(value), "full_content_preserved_locally": True})
                return {"type": kind, "binary_payload_omitted": True, "sha256": fingerprint(value),
                        "note": "Original media retained locally. Do not invent its visual/audio content."}
            result = result or role in {"tool", "function"} or kind in {"tool_result", "tool_response"}
            assistant = assistant or role == "assistant"
            out = {}
            for key, item in value.items():
                if key in {"signature", "thinking", "redacted_thinking"} and isinstance(item, str):
                    out[key] = {"omitted_source_artifact": True, "characters": len(item), "sha256": hashlib.sha256(item.encode()).hexdigest()}
                    continue
                is_arguments = arguments or key in {"arguments", "input", "parameters", "command", "tool_input",
                                                    "role", "type", "name", "id", "tool_use_id", "tool_call_id", "timestamp"}
                is_output = result or key in {"output", "stdout", "stderr", "tool_result", "tool_output"}
                out[key] = self.trajectory(item, f"{path}/{key}", result=is_output,
                                          arguments=is_arguments, assistant=assistant)
            return out
        if isinstance(value, list):
            return [self.trajectory(item, f"{path}/{i}", result=result, arguments=arguments, assistant=assistant)
                    for i, item in enumerate(value)]
        if isinstance(value, str):
            key = path.rsplit("/", 1)[-1]
            if arguments and ((key in {"content", "code", "patch", "diff", "new_string", "old_string", "file_text"} and len(value) > 80)
                              or key == "command" and len(value) > 1200):
                cap = min(500, self.code_argument_remaining)
                self.code_argument_remaining -= min(len(value), cap)
                if len(value) <= cap:
                    return value
                self.truncations.append({"path": path, "reason": "historical_code_payload", "original_characters": len(value),
                                         "retained_characters": cap, "sha256": hashlib.sha256(value.encode()).hexdigest(),
                                         "full_content_preserved_locally": True})
                return {"excerpt": value[:cap], "sha256": hashlib.sha256(value.encode()).hexdigest(), "characters": len(value)}
            if arguments:
                return value
            if result:
                cap = min(1200, self.result_remaining)
                self.result_remaining -= min(len(value), cap)
                return self.clip(value, path, cap)
            if assistant:
                cap = min(1400, self.assistant_remaining)
                self.assistant_remaining -= min(len(value), cap)
                return self.clip(value, path, cap)
        return value

    def observed_events(self, events: list) -> list:
        """Compact source telemetry, preserving every event and unique call.

        Claude-style records duplicate tool calls in both content blocks and
        tool_uses. Keep each invocation once, retain original event order, and
        leave all actual user text untouched. Full native events remain local.
        """
        normalized = []
        for index, event in enumerate(events):
            if not isinstance(event, dict):
                normalized.append({"i": index, "native_event": event})
                continue
            role = str(event.get("role", "unknown"))
            out = {"i": index, "role": role}
            text, calls, results, media, others = [], [], [], [], []
            seen_calls = set()
            seen_call_signatures = set()

            def add_call(call):
                name = call.get("name", call.get("tool"))
                arguments = call.get("input", call.get("arguments", {}))
                signature = fingerprint({"name": name, "arguments": arguments})
                identity = call.get("id")
                if identity and identity in seen_calls:
                    return
                if not identity and signature in seen_call_signatures:
                    return
                if identity:
                    seen_calls.add(identity)
                seen_call_signatures.add(signature)
                selected = {"name": name}
                if identity:
                    selected["id"] = identity
                selected["arguments"] = self.trajectory(arguments, f"source_trajectory/events/{index}/calls/{len(calls)}/arguments", arguments=True)
                calls.append(selected)

            def add_result(result):
                selected = {key: result[key] for key in ("tool_use_id", "tool_call_id", "is_error") if key in result}
                content = result.get("content", result.get("output", ""))
                if isinstance(content, str):
                    cap = min(500, self.result_remaining)
                    self.result_remaining -= min(len(content), cap)
                    if len(content) > cap:
                        self.truncations.append({"path": f"source_trajectory/events/{index}/results/{len(results)}", "reason": "historical_tool_output",
                                                 "original_characters": len(content), "retained_characters": cap, "full_content_preserved_locally": True})
                    if cap:
                        selected["excerpt"] = content[:cap]
                    if len(content) > cap:
                        selected["output_omitted"] = True
                else:
                    selected["content"] = self.trajectory(content, f"source_trajectory/events/{index}/results/{len(results)}", result=True)
                results.append(selected)

            content = event.get("content", "")
            if role in {"tool", "function"}:
                add_result(event)
            elif isinstance(content, str):
                text.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, str):
                        text.append(block)
                    elif isinstance(block, dict):
                        kind = str(block.get("type", ""))
                        if kind == "tool_use":
                            add_call(block)
                        elif kind in {"tool_result", "tool_response"}:
                            add_result(block)
                        elif kind in {"text", "input_text", "output_text"} and isinstance(block.get("text"), str):
                            text.append(block["text"])
                        elif kind in {"image", "image_url", "audio", "input_audio", "video"}:
                            media.append({"type": kind, "sha256": fingerprint(block), "binary_payload_omitted": True})
                            self.truncations.append({"path": f"source_trajectory/events/{index}/media", "reason": "binary_media_not_sent_to_text_model", "full_content_preserved_locally": True})
                        elif kind not in {"thinking", "redacted_thinking"}:
                            others.append(self.trajectory(block, f"source_trajectory/events/{index}/other", assistant=role == "assistant"))
            elif content:
                others.append(self.trajectory(content, f"source_trajectory/events/{index}/content", assistant=role == "assistant"))
            for call in (event.get("tool_uses") or []):
                if isinstance(call, dict):
                    add_call(call)
            if text:
                joined = "\n".join(text)
                if role == "assistant":
                    cap = min(1000, self.assistant_remaining)
                    self.assistant_remaining -= min(len(joined), cap)
                    if len(joined) > cap:
                        self.truncations.append({"path": f"source_trajectory/events/{index}/text", "reason": "historical_assistant_text", "original_characters": len(joined), "retained_characters": cap, "full_content_preserved_locally": True})
                    if cap:
                        out["text"] = joined[:cap]
                else:
                    out["text"] = joined
            for key, value in (("calls", calls), ("results", results), ("media", media), ("other_content", others)):
                if value:
                    out[key] = value
            normalized.append(out)
        return normalized

    def environment(self, value: Any, path="environment") -> Any:
        if isinstance(value, dict):
            return {key: self.environment(item, f"{path}/{key}") for key, item in value.items()
                    if key not in {"source_definition", "SANDBOX", "interactive_console", "original_verification_files",
                                   "upstream_run_results", "gold_fix_patch", "hidden_test_patch", "reference_implementation"}}
        if isinstance(value, list):
            # Large initial databases remain available to the native execution
            # environment; this view is for preserving the original task only.
            if len(value) > 30:
                self.truncations.append({"path": path, "original_items": len(value), "retained_items": 30,
                                         "full_content_preserved_locally": True})
            return [self.environment(item, f"{path}/{i}") for i, item in enumerate(value[:30])]
        return value


def _model_evaluation(contract: dict, assets: list[dict], sha: str) -> dict:
    """Keep native semantics; reference large shared implementation artifacts."""
    def project(value: Any, path="contract") -> Any:
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                large_program = isinstance(item, str) and len(item) > 24000 and (
                    key.endswith((".py", ".sh", ".js")) or key in {"content", "source_definition", "test_patch"})
                pass_regressions = key.casefold() == "pass_to_pass" and len(json.dumps(item, ensure_ascii=False)) > 12000
                if large_program or pass_regressions:
                    serialized = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                    out[key] = {"content_sha256": hashlib.sha256(serialized.encode()).hexdigest(), "characters": len(serialized),
                                "preserved_native_artifact": True, "model_note": "Full native implementation retained locally; not replaced by generated scoring rules."}
                    out[key]["content_sha256"] = hashlib.sha256(serialized.encode()).hexdigest()
                    out[key]["characters"] = len(serialized)
                    if pass_regressions:
                        decoded = _decoded(item)
                        out[key]["native_regression_obligation"] = "Every original pass-to-pass test remains required by the unchanged native evaluator; no test may be removed, weakened or replaced."
                        if isinstance(decoded, list):
                            out[key]["original_test_count"] = len(decoded)
                else:
                    out[key] = project(item, f"{path}/{key}")
            return out
        if isinstance(value, list):
            return [project(item, path) for item in value]
        return value
    views = []
    for asset in assets:
        view = {key: value for key, value in asset.items() if key != "content"}
        content = asset.get("content")
        if isinstance(content, str):
            if len(content) <= 24000:
                view["content"] = content
            else:
                view.update(content_characters=len(content), content_sha256=hashlib.sha256(content.encode()).hexdigest(),
                            content_preserved_locally=True, model_content_omitted="Large native implementation artifact; original evaluator remains authoritative.")
        views.append(view)
    return {"contract": project(contract), "evaluation_sha256": sha, "assets": views,
            "preservation_policy": "Use the unchanged native evaluator. Supplement only genuinely unspecified criteria; never replace, weaken or contradict original acceptance."}


def prepare_benchmark_sources(inventory: dict | Iterable[dict], project_root: str | Path,
                              benchmarks: Iterable[str] | None = None) -> tuple[list[dict], dict]:
    """Return one normalized record per original inventory task, not environment."""
    rows = inventory["records"] if isinstance(inventory, dict) else list(inventory)
    selected = set(benchmarks) if benchmarks is not None else None
    reader = _Reader(project_root)
    records, seen = [], set()
    for row in rows:
        benchmark = row["source"]
        if selected is not None and benchmark not in selected:
            continue
        ident = row["base_id"]
        if ident in seen:
            raise ValueError(f"DUPLICATE_ORIGINAL_SAMPLE_ID:{ident}")
        seen.add(ident)
        source, ref = _resolve_source(reader, row)
        original_task = _task(source, benchmark)
        task = {"id": ident, **original_task}
        evaluation = _evaluation(source, benchmark)
        evaluation_sha = fingerprint(evaluation)
        assets = _evaluation_assets(source, benchmark, reader)
        trajectory = _trajectory(source, benchmark, reader)
        environment = {"manifest": row.get("environment_manifest", {}),
                       "native": source.get("environment", source.get("execution", {})),
                       "initial_state": row.get("initial_state", {}), "materials": row.get("materials", []),
                       "native_assets": source.get("assets", {}),
                       "execution_policy": "Reuse this original environment and native evaluator. No runtime verification was performed during rewriting."}
        view = _ModelView()
        trajectory_view = {key: value for key, value in trajectory.items() if key != "native_session"}
        model_input = {"task": task, "native_evaluation": _model_evaluation(evaluation, assets, evaluation_sha),
                       "source_trajectory": view.trajectory(trajectory_view),
                       "environment": view.environment(environment)}
        model_input["source_trajectory"]["model_context_disclosures"] = {
            "excerpted_fields": len(view.truncations), "examples": view.truncations[:12],
            "policy": "Original user text and ordinary tool parameters are retained. Binary media, assistant reasoning/signatures, long historical implementation bodies and tool outputs may be replaced by hashes/excerpts. Full originals and native acceptance remain preserved locally."}
        records.append({"id": ident, "benchmark": benchmark, "task_id": row.get("source_task_id", source.get("task_id")),
                        "domain": row.get("domain", row.get("kind")), "original_task": original_task,
                        "evaluation_contract": evaluation, "evaluation_sha256": evaluation_sha,
                        "evaluation_assets": assets, "trajectory": trajectory, "environment": environment,
                        "preserved_source": source,
                        "model_context_disclosures": view.truncations,
                        "provenance": {"source_refs": row.get("source_refs", []), "selected_reference": ref,
                                       "preserved_source_sha256": fingerprint(source), "inventory_base_id": ident,
                                       "rewritten_outer_episode_and_rules_ignored": True},
                        "model_input": model_input, "preparation_status": "ready"})
    summary = {"schema_version": "original-benchmark-rewrite-sources-v1", "samples": len(records),
               "benchmarks": dict(Counter(record["benchmark"] for record in records)),
               "trajectory_status": dict(Counter(record["trajectory"]["status"] for record in records)),
               "native_evaluation_preserved": sum(bool(record["evaluation_contract"]) for record in records),
               "grouping": "one_per_original_inventory_sample_no_environment_deduplication",
               "api_calls": 0, "runtime_checks_performed": False}
    return records, summary

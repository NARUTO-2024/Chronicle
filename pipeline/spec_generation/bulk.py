"""Offline bulk authoring. No runtime, TTS, review model, or sandbox execution.

``run_bulk(config, model, records, directions, personas, behaviors)`` accepts an
object exposing call(stage, prompt), or a callable. A zero-argument model_factory
may instead create one client per worker. Shared model clients must be thread-safe.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import copy
import hashlib
import json
import random
import shutil
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

from .revision_contract import sample_checklist_variants, validate_checklist_rules


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()[:24]


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".%s.tmp" % threading.get_ident())
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _collection(value):
    return list(value.values()) if isinstance(value, dict) else list(value or [])


def _normalized_text(value):
    """Detect surface duplicates without adding a semantic quality gate."""
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(char if char.isalnum() else " " for char in value).split())


def _content_fingerprint(stage, item):
    if stage == "bulk_tasks":
        content = _normalized_text(item["instruction"])
    else:
        content = [{key: _normalize_plan(turn[key])
                    for key in ("objective", "disclose", "withhold", "progression")}
                   for turn in item["turns"]]
    return _hash(content)


def _normalize_plan(value):
    if isinstance(value, str):
        return _normalized_text(value)
    return [_normalize_plan(item) for item in value]


def _existing_summary(stage, item):
    if stage == "bulk_tasks":
        return {"id": item["id"], "title": item["title"],
                "chosen_direction_id": item["chosen_direction_id"],
                "completion_targets": item.get("completion_targets", [])}
    return {"id": item["id"], "task_id": item["task_id"],
            "persona_id": item["persona_id"], "behavior_id": item["behavior_id"],
            "planned_turn_count": item["planned_turn_count"],
            "final_user_goal": item["final_user_goal"]}


def _strings(value, message):
    _check(isinstance(value, list) and all(isinstance(item, str) for item in value), message)


def _no_scripted_utterances(value):
    if isinstance(value, dict):
        _check(not {"instruction", "example_utterance", "user_text", "dialogue"}.intersection(value),
               "scripts contain plans only, not concrete user instructions or dialogue")
        for child in value.values():
            _no_scripted_utterances(child)
    elif isinstance(value, list):
        for child in value:
            _no_scripted_utterances(child)


def _basic_tasks(result, context):
    _check(isinstance(result, dict), "response must be a JSON object")
    tasks = result.get("tasks")
    slots = {slot["id"]: slot for slot in context["task_slots"]}
    _check(isinstance(tasks, list) and len(tasks) == len(slots), "wrong number of tasks")
    seen = set()
    for task in tasks:
        _check(isinstance(task, dict) and task.get("id") in slots, "unknown task id")
        _check(task["id"] not in seen, "duplicate task id")
        seen.add(task["id"])
        for key in ("title", "instruction", "chosen_direction_id"):
            _check(_text(task.get(key)), "task needs " + key)
        _check(task["chosen_direction_id"] in {
            item["id"] for item in slots[task["id"]]["directions"]
        }, "chosen direction not in this task's sampled 50")


def _basic_scripts(result, context):
    _check(isinstance(result, dict), "response must be a JSON object")
    scripts = result.get("scripts")
    slots = {slot["id"]: slot for slot in context["script_slots"]}
    _check(isinstance(scripts, list) and len(scripts) == len(slots), "wrong number of scripts")
    seen = set()
    for script in scripts:
        _check(isinstance(script, dict) and script.get("id") in slots, "unknown script id")
        if context.get("script_schema_version") == 3:
            _check(script.get("schema_version") == 3, "requested script schema_version 3")
        slot = slots[script["id"]]
        _check(script["id"] not in seen, "duplicate script id")
        seen.add(script["id"])
        _check(script.get("task_id") == context["task"]["id"], "script task id changed")
        for name in ("persona", "behavior"):
            expected_id, received_id = str(slot[name]["id"]), str(script.get(name + "_id"))
            _check(received_id == expected_id,
                   "%s changed: copy %s_id exactly as %r; received %r" %
                   (name, name, expected_id, received_id))
        _check(str(script.get("behavior_id", "")).upper() != "A5", "A5 is retired")
        _no_scripted_utterances({key: value for key, value in script.items()
                                 if key not in {"persona", "behavior", "source_lineage", "generation_metadata"}})
        count = slot["turn_count"]
        _check(count in (2, 3, 4), "slot needs an assigned turn count of 2, 3, or 4")
        _check(script.get("planned_turn_count") == count, "planned turn count changed")
        for key in ("agenda_summary", "final_user_goal"):
            _check(_text(script.get(key)), "script needs " + key)
        _strings(script.get("fixed_environment_constraints"), "script needs fixed_environment_constraints")
        turns = script.get("turns")
        _check(isinstance(turns, list) and len(turns) == count,
               "script must contain exactly the assigned number of planned turns")
        turn_ids = set()
        interaction_ids = []
        for index, turn in enumerate(turns):
            _check(isinstance(turn, dict), "turn must be an object")
            for key in ("id", "objective", "progression"):
                _check(_text(turn.get(key)), "turn needs " + key)
            for key in ("disclose", "withhold"):
                _strings(turn.get(key), "turn needs " + key + " as a list of strings")
            if script.get("schema_version") == 3:
                _strings(turn.get("background"), "schema v3 turn needs background as a list of strings")
            role = turn.get("role")
            _check(role in {"initial_request", "interaction", "ordinary"}, "unknown turn role")
            _check((role == "initial_request") == (index == 0), "only the first turn is initial_request")
            if role == "interaction":
                interaction_ids.append(turn["id"])
            _check("trigger" not in turn, "only required_nodes have triggers")
            _check(turn["id"] not in turn_ids, "duplicate turn id")
            turn_ids.add(turn["id"])
        _check(len(interaction_ids) == 1, "exactly one interaction turn is required")
        nodes = script.get("required_nodes")
        _check(isinstance(nodes, list) and len(nodes) == 2, "exactly two required nodes are required")
        _check(all(isinstance(node, dict) for node in nodes), "required node must be an object")
        _check({node.get("type") for node in nodes} == {"interaction", "task_completion"},
               "required nodes must be interaction and task_completion")
        _check(len({node.get("id") for node in nodes}) == 2, "required node IDs must be unique")
        for node in nodes:
            for key in ("id", "purpose"):
                _check(_text(node.get(key)), "required node needs " + key)
            _check(node.get("turn_id") in turn_ids, "required node references unknown turn")
            _check(node.get("turn_id") != turns[0]["id"],
                   "required nodes must refer to a follow-up turn after the initial request")
            trigger = node.get("trigger")
            _check(isinstance(trigger, dict), "required node needs trigger object")
            for key in ("condition", "if_absent"):
                _check(_text(trigger.get(key)), "node trigger needs " + key)
            _strings(trigger.get("public_evidence"), "node trigger needs public_evidence list")
            if node["type"] == "interaction":
                _check(node["turn_id"] == interaction_ids[0], "interaction node must reference the interaction turn")
                _check(node.get("allow_precondition_false") is True,
                       "interaction must allow non-triggering when its precondition is false")
        _check("trigger" not in script, "only required_nodes have triggers")


def _criteria(value, label):
    _check(isinstance(value, dict), label + " must be an object")
    criteria = value.get("criteria")
    _check(isinstance(criteria, list) and bool(criteria), label + " needs criteria")
    ids = set()
    for item in criteria:
        _check(isinstance(item, dict), "criterion must be an object")
        for key in ("id", "criterion", "pass_condition"):
            _check(_text(item.get(key)), "criterion needs " + key)
        _strings(item.get("evidence"), "criterion needs evidence list")
        _check(item["id"] not in ids, "duplicate criterion ID within section")
        ids.add(item["id"])


def _basic_rules(result, context):
    _check(isinstance(result, dict) and isinstance(result.get("rules"), dict),
           "response needs a rules object")
    rules, script = result["rules"], context["script"]
    if rules.get("schema_version") == 3:
        if ("native_evaluation_reference" not in context
                and "native_evaluation" not in context
                and "native_evaluation_reference" not in rules):
            # Environment-authored tasks have no original native evaluator.
            # Adapt only the validator's source-reference bookkeeping, without
            # inventing an evaluator in saved rules or modifying model inputs.
            validation_rules = copy.deepcopy(rules)
            validation_rules["native_evaluation_reference"] = {}
            validation_rules.setdefault("acceptance_supplements", [])
            validate_checklist_rules(validation_rules, {
                **context, "native_evaluation_reference": {},
            })
        else:
            validate_checklist_rules(rules, context)
        return
    _check(rules.get("id") == context["rule_slot"]["id"], "rule ID changed")
    _check(rules.get("script_id") == script["id"], "rule script ID changed")
    _check(rules.get("task_id") == context["task"]["id"], "rule task ID changed")
    interaction = next(turn["id"] for turn in script["turns"] if turn["role"] == "interaction")
    _check(rules.get("interaction_turn_id") == interaction, "rule interaction turn changed")
    _criteria(rules.get("task_success"), "task_success")
    _check(set(rules["task_success"].get("applies_to", [])) == {"backend_only", "dual_brain"},
           "task success must apply to backend_only and dual_brain")
    for section, subsections in (("frontend_call", ("trigger_and_function", "arguments")),
                                 ("frontend_reply", ("factual_fidelity", "persona_and_spoken_style"))):
        block = rules.get(section)
        _check(isinstance(block, dict) and _text(block.get("applicability")), section + " needs applicability")
        for subsection in subsections:
            _criteria(block.get(subsection), section + "." + subsection)


def _normalize_rule_shape(result):
    """Repair one unambiguous JSON nesting mistake without changing rule text."""
    normalized = copy.deepcopy(result)
    changes = []
    if isinstance(normalized, dict) and isinstance(normalized.get("rules"), dict):
        rules = normalized["rules"]
        call = rules.get("frontend_call")
        if ("frontend_reply" not in rules and isinstance(call, dict)
                and isinstance(call.get("frontend_reply"), dict)):
            rules["frontend_reply"] = call.pop("frontend_reply")
            changes.append({"operation": "move",
                            "from": "/rules/frontend_call/frontend_reply",
                            "to": "/rules/frontend_reply"})
    return normalized, changes


def _normalize_script_shape(result):
    """Rename the observed withold typo without changing disclosure text."""
    normalized = copy.deepcopy(result)
    changes = []
    if not isinstance(normalized, dict) or not isinstance(normalized.get("scripts"), list):
        return normalized, changes
    for script_index, script in enumerate(normalized["scripts"]):
        if not isinstance(script, dict) or not isinstance(script.get("turns"), list):
            continue
        for turn_index, turn in enumerate(script["turns"]):
            if (not isinstance(turn, dict) or "withhold" in turn
                    or not isinstance(turn.get("withold"), list)
                    or not all(isinstance(value, str) for value in turn["withold"])):
                continue
            turn["withhold"] = turn.pop("withold")
            prefix = "/scripts/%s/turns/%s/" % (script_index, turn_index)
            changes.append({"operation": "rename", "from": prefix + "withold",
                            "to": prefix + "withhold"})
    return normalized, changes


class _Runner:
    def __init__(self, config, model, model_factory, run_dir, templates):
        self.config, self.model, self.factory = config, model, model_factory
        self.run_dir, self.templates = run_dir, templates
        self.local = threading.local()
        self.dedup_lock = threading.Lock()
        self.script_owners = {}
        self.script_history = {}
        if self.config.get("resume", True):
            # Load saved ownership before workers race. Completed results have
            # priority over partial batches, and an owner's own cached content
            # is accepted again without being treated as a duplicate.
            for filename in ("result.json", "partial.json"):
                for path in sorted(run_dir.glob("jobs/scripts-*/" + filename)):
                    try:
                        for item in _read(path).get("scripts", []):
                            self.claim_script(item)
                    except (ValueError, OSError, TypeError, KeyError):
                        continue

    def claim_script(self, item):
        """Atomic exact-content claims make concurrently completed scripts unique."""
        fingerprint = _content_fingerprint("bulk_scripts", item)
        with self.dedup_lock:
            owner = self.script_owners.get(fingerprint)
            if owner is not None and owner != item["id"]:
                return owner
            if owner is None:
                self.script_owners[fingerprint] = item["id"]
                history = self.script_history.setdefault(str(item["behavior_id"]), deque(maxlen=8))
                history.append(_existing_summary("bulk_scripts", item))
        return None

    def existing_items(self, stage, accepted, context):
        examples = [_existing_summary(stage, item) for item in accepted.values()]
        if stage == "bulk_scripts":
            # A bounded set gives the generator earlier examples to avoid without
            # making prompts grow with the dataset or adding another model call.
            known = {item["id"] for item in examples}
            with self.dedup_lock:
                for behavior_id in sorted({str(slot["behavior"]["id"])
                                           for slot in context["script_slots"]}):
                    for item in list(self.script_history.get(behavior_id, ()))[-2:]:
                        if item["id"] not in known:
                            examples.append(copy.deepcopy(item))
                            known.add(item["id"])
        return examples

    def call(self, stage, prompt):
        if self.factory is not None:
            if not hasattr(self.local, "model"):
                self.local.model = self.factory()
            model = self.local.model
        else:
            model = self.model
        return model.call(stage, prompt) if hasattr(model, "call") else model(stage, prompt)

    def reuse_task_job(self, job_id, context):
        """Reuse only unchanged task inputs and the exact task prompt template."""
        destination = self.run_dir / "jobs" / job_id
        if destination.exists() or not self.config.get("resume", True):
            return
        for prior in self.config.get("reuse_task_run_dirs", []):
            directory = Path(prior) / "jobs" / job_id
            try:
                if _read(directory / "job.json").get("context") != context:
                    continue
                matched = False
                for request_path in directory.glob("attempt-*/request.json"):
                    prompt_path = request_path.parent / "prompt.md"
                    expected = self.templates["bulk_tasks"].replace("{{CONTEXT}}", _json(_read(request_path)))
                    if prompt_path.exists() and prompt_path.read_text(encoding="utf-8") == expected:
                        matched = True
                        break
                if not matched:
                    continue
                slots = {slot["id"]: slot for slot in context["task_slots"]}
                reusable = False
                for filename in ("result.json", "partial.json"):
                    if not (directory / filename).exists():
                        continue
                    for item in _read(directory / filename).get("tasks", []):
                        if isinstance(item, dict) and item.get("id") in slots:
                            try:
                                _basic_tasks({"tasks": [item]}, {**context, "task_slots": [slots[item["id"]]]})
                                reusable = True
                            except (ValueError, KeyError, TypeError):
                                continue
                if not reusable:
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(directory, destination)
                _write(destination / "reuse.json", {
                    "source_run_dir": str(Path(prior)), "source_job_dir": str(directory),
                    "context_and_task_prompt_unchanged": True, "reused_at": time.time()})
                return
            except (ValueError, OSError, TypeError, KeyError):
                continue

    def rule_job(self, job_id, context):
        stage = "bulk_rules"
        directory = self.run_dir / "jobs" / job_id
        result_path = directory / "result.json"
        reason = None

        def finish(result, changes, source_path, *, cached, request_path=None,
                   attempt=None, recovered=False):
            metadata = result["rules"].get("generation_metadata", {}) if request_path is None else {
                "seed": self.config["seed"], "job_id": job_id, "attempt": attempt,
                "stage": stage, "request_path": str(request_path),
                "reviewed": False, "execution_verified": False}
            metadata = copy.deepcopy(metadata)
            if changes:
                audit_path = directory / "format_normalizations.json"
                _write(audit_path, {"source_path": str(source_path), "changes": changes,
                                    "semantic_content_changed": False})
                metadata["format_normalizations"] = changes
                metadata["format_normalizations_path"] = str(audit_path)
            if recovered:
                metadata["recovered_from_saved_response"] = str(source_path)
                _write(directory / "recovery.json", {
                    "response_path": str(source_path), "request_path": str(request_path),
                    "original_attempt": attempt, "format_normalizations": changes,
                    "recovered_at": time.time(), "new_api_call": False})
                _write(directory / "status.json", {"status": "completed", "attempt": attempt,
                                                     "recovered_from_saved_response": str(source_path)})
            result["rules"]["generation_metadata"] = metadata
            _write(result_path, result)
            return {"ok": True, "cached": cached, "stage": stage, "job_id": job_id,
                    "result": result, "result_path": str(result_path)}

        if result_path.exists() and self.config.get("resume", True):
            try:
                result, changes = _normalize_rule_shape(_read(result_path))
                _basic_rules(result, context)
                return finish(result, changes, result_path, cached=True)
            except (ValueError, OSError, TypeError, KeyError) as exc:
                reason = "Cached rule format: " + str(exc)
        if self.config.get("resume", True):
            public_context = {key: value for key, value in context.items() if not key.startswith("_")}
            # A response rejected by an older format validator may already have
            # all required content. Inspect every saved attempt, including those
            # marked failed, before spending another API call.
            for response_path in sorted(directory.glob("attempt-*/response.json")):
                request_path = response_path.parent / "request.json"
                try:
                    request = _read(request_path)
                    if request.get("input") != public_context:
                        continue
                    result, changes = _normalize_rule_shape(_read(response_path))
                    _basic_rules(result, context)
                    return finish(result, changes, response_path, cached=True,
                                  request_path=request_path, attempt=request["attempt"], recovered=True)
                except (ValueError, OSError, TypeError, KeyError):
                    continue
        _write(directory / "job.json", {"stage": stage, "job_id": job_id,
                                        "seed": self.config["seed"], "context": context})
        attempts = sorted(directory.glob("attempt-*"))
        start = len(attempts)
        if attempts and not (attempts[-1] / "status.json").exists():
            start -= 1
        for offset in range(self.config["max_attempts"]):
            attempt = start + offset + 1
            attempt_dir = directory / ("attempt-%06d" % attempt)
            request_path, response_path = attempt_dir / "request.json", attempt_dir / "response.json"
            request = {"job_id": job_id, "seed": self.config["seed"], "attempt": attempt,
                       "previous_error": reason,
                       "input": {key: value for key, value in context.items() if not key.startswith("_")}}
            if response_path.exists() and request_path.exists() and self.config.get("resume", True):
                request = _read(request_path)
            prompt = self.templates[stage].replace("{{CONTEXT}}", _json(request))
            _write(request_path, request)
            (attempt_dir / "prompt.md").write_text(prompt, encoding="utf-8")
            try:
                if response_path.exists() and self.config.get("resume", True):
                    result = _read(response_path)
                else:
                    result = self.call(stage, prompt)
                    _write(response_path, result)
                result, changes = _normalize_rule_shape(result)
                _basic_rules(result, context)
                outcome = finish(result, changes, response_path, cached=False,
                                 request_path=request_path, attempt=attempt)
                _write(attempt_dir / "status.json", {"status": "completed"})
                _write(directory / "status.json", {"status": "completed", "attempt": attempt})
                return outcome
            except Exception as exc:
                reason = type(exc).__name__ + ": " + str(exc)
                _write(attempt_dir / "status.json", {"status": "failed", "error": reason})
                if offset + 1 < self.config["max_attempts"]:
                    delay = min(10.0, self.config["retry_backoff_seconds"] * (2 ** offset))
                    if delay:
                        time.sleep(delay)
        _write(directory / "status.json", {"status": "failed", "error": reason})
        return {"ok": False, "cached": False, "stage": stage, "job_id": job_id, "error": reason}

    def job(self, stage, job_id, context):
        if stage == "bulk_tasks":
            self.reuse_task_job(job_id, context)
        directory = self.run_dir / "jobs" / job_id
        result_path = directory / "result.json"
        partial_path = directory / "partial.json"
        name, slot_key = (("tasks", "task_slots") if stage == "bulk_tasks"
                          else ("scripts", "script_slots"))
        validator = _basic_tasks if stage == "bulk_tasks" else _basic_scripts
        slots = {slot["id"]: slot for slot in context[slot_key]}
        accepted, fingerprints = {}, {}
        errors = []

        def retain(result, attempt=None, request_path=None, allowed=None, recovered=False):
            """Keep independently valid slots, including siblings of bad output."""
            if not isinstance(result, dict) or not isinstance(result.get(name), list):
                return ["response must be a JSON object with a " + name + " list"]
            problems, seen = [], set()
            for original in result[name]:
                item_id = original.get("id") if isinstance(original, dict) else None
                if not isinstance(item_id, str) or item_id not in slots or (allowed is not None and item_id not in allowed):
                    problems.append("unknown or unrequested item id: " + str(item_id))
                    continue
                if item_id in seen:
                    problems.append("duplicate item id: " + item_id)
                    continue
                seen.add(item_id)
                if item_id in accepted:
                    continue
                candidate, changes = original, []
                if stage == "bulk_scripts":
                    normalized, changes = _normalize_script_shape({"scripts": [original]})
                    candidate = normalized["scripts"][0]
                try:
                    validator({name: [candidate]}, {**context, slot_key: [slots[item_id]]})
                    fingerprint = _content_fingerprint(stage, candidate)
                    duplicate = fingerprints.get(fingerprint)
                    if duplicate is None and stage == "bulk_scripts":
                        duplicate = self.claim_script(candidate)
                    _check(duplicate is None, "duplicate content for %s; matches %s" % (item_id, duplicate))
                except (ValueError, TypeError, KeyError) as exc:
                    problems.append(item_id + ": " + str(exc))
                    continue
                item = copy.deepcopy(candidate)
                if attempt is not None:
                    item["generation_metadata"] = {
                        "seed": self.config["seed"], "job_id": job_id,
                        "attempt": attempt, "stage": stage,
                        "reviewed": False, "execution_verified": False,
                        "request_path": str(request_path),
                    }
                    if stage == "bulk_tasks":
                        source = context["environment"]
                        item["source_id"], item["kind"] = source["id"], source["kind"]
                        item["source_lineage"] = context.get("_source_lineage", {})
                        item["generation_metadata"]["sampled_direction_ids"] = [
                            direction["id"] for direction in slots[item_id]["directions"]]
                        item["generation_metadata"]["direction_sampling"] = "without_replacement_within_environment_v1"
                    else:
                        item["persona"], item["behavior"] = slots[item_id]["persona"], slots[item_id]["behavior"]
                        item["source_lineage"] = context.get("_source_lineage", {})
                    if changes:
                        item["generation_metadata"]["format_normalizations"] = changes
                        item["generation_metadata"]["raw_response_path"] = str(
                            Path(request_path).parent / "response.json")
                    if recovered:
                        item["generation_metadata"]["recovered_from_saved_response"] = str(
                            Path(request_path).parent / "response.json")
                accepted[item_id] = item
                fingerprints[fingerprint] = item_id
            return problems

        def assembled():
            return {name: [accepted[item_id] for item_id in slots if item_id in accepted]}

        if self.config.get("resume", True):
            for path in (result_path, partial_path):
                if path.exists():
                    try:
                        errors.extend(retain(_read(path)))
                    except (ValueError, OSError, TypeError, KeyError):
                        pass
            recovered_items = []
            if stage == "bulk_scripts" and len(accepted) != len(slots):
                for response_path in sorted(directory.glob("attempt-*/response.json")):
                    try:
                        response = _read(response_path)
                        _, changes = _normalize_script_shape(response)
                        if not changes:
                            continue
                        request_path = response_path.with_name("request.json")
                        request = _read(request_path)
                        before = set(accepted)
                        errors.extend(retain(response, request["attempt"], request_path,
                            {slot["id"] for slot in request["input"][slot_key]}, recovered=True))
                        recovered_items.extend({"item_id": item_id,
                            "source_response": str(response_path)} for item_id in accepted.keys() - before)
                    except (ValueError, OSError, TypeError, KeyError):
                        continue
                    if len(accepted) == len(slots):
                        break
                if recovered_items:
                    _write(partial_path, assembled())
                    _write(directory / "recovery.json", {
                        "recovered_at": time.time(), "items": recovered_items,
                        "policy": "withold_field_alias_only; all_original_basic_checks_required"})
            if len(accepted) == len(slots):
                result = assembled()
                validator(result, context)
                _write(result_path, result)
                if recovered_items:
                    _write(directory / "status.json", {"status": "completed",
                        "recovered_from_saved_response": True})
                return {"ok": True, "cached": True, "stage": stage, "job_id": job_id,
                        "result": result, "result_path": str(result_path)}
        directory.mkdir(parents=True, exist_ok=True)
        _write(directory / "job.json", {"stage": stage, "job_id": job_id,
                                        "seed": self.config["seed"], "context": context})
        attempts = sorted(directory.glob("attempt-*"))
        start = len(attempts)
        if attempts and not (attempts[-1] / "status.json").exists():
            start -= 1  # Resume a response saved before a process interruption.
        reason = "; ".join(errors) or None
        for offset in range(self.config["max_attempts"]):
            attempt = start + offset + 1
            attempt_dir = directory / ("attempt-%06d" % attempt)
            request_path = attempt_dir / "request.json"
            response_path = attempt_dir / "response.json"
            request_context = {key: value for key, value in context.items() if not key.startswith("_")}
            request_context[slot_key] = [slot for item_id, slot in slots.items() if item_id not in accepted]
            request_context["existing_items"] = self.existing_items(stage, accepted, context)
            request = {"job_id": job_id, "seed": self.config["seed"],
                       "attempt": attempt, "previous_error": reason, "input": request_context}
            # Preserve the exact request associated with an interrupted response.
            if response_path.exists() and request_path.exists() and self.config.get("resume", True):
                request = _read(request_path)
            prompt = self.templates[stage].replace("{{CONTEXT}}", _json(request))
            _write(request_path, request)
            (attempt_dir / "prompt.md").write_text(prompt, encoding="utf-8")
            try:
                if response_path.exists() and self.config.get("resume", True):
                    result = _read(response_path)
                else:
                    result = self.call(stage, prompt)
                    _write(response_path, result)
                errors = retain(result, attempt, request_path,
                                {slot["id"] for slot in request["input"][slot_key]})
                _write(partial_path, assembled())
                if len(accepted) == len(slots):
                    result = assembled()
                    validator(result, context)
                    _write(result_path, result)
                    _write(attempt_dir / "status.json", {"status": "completed", "retained": len(accepted),
                                                          "format_notes": errors})
                    _write(directory / "status.json", {"status": "completed", "attempt": attempt})
                    return {"ok": True, "cached": False, "stage": stage, "job_id": job_id,
                            "result": result, "result_path": str(result_path)}
                missing = [item_id for item_id in slots if item_id not in accepted]
                raise ValueError("; ".join(errors + ["regenerate missing slots: " + ", ".join(missing)]))
            except Exception as exc:
                reason = type(exc).__name__ + ": " + str(exc)
                _write(attempt_dir / "status.json", {"status": "failed", "error": reason,
                                                      "retained": len(accepted)})
                if offset + 1 < self.config["max_attempts"]:
                    delay = min(10.0, self.config["retry_backoff_seconds"] * (2 ** offset))
                    if delay:
                        time.sleep(delay)
        _write(directory / "status.json", {"status": "failed", "error": reason,
                                            "retained": len(accepted)})
        return {"ok": False, "cached": False, "stage": stage, "job_id": job_id, "error": reason}


def run_bulk(config, model=None, inventory_records=None, directions=None,
             personas=None, behaviors=None, *, model_factory=None, sources=None):
    """Generate a whole offline dataset and return counts plus artifact paths.

    Config: output_dir, seed=0, max_workers=16, max_attempts=3,
    tasks_per_base=6, scripts_per_task=1, retry_backoff_seconds=0.5, resume=True.
    Prebuilt sources avoid extraction; otherwise bulk_sources builds each source.
    ``failed_jobs`` are retained and do not stop other environments. Re-running
    retries failed jobs with the same sampled directions/personas/behaviors.
    """
    _check((model is None) != (model_factory is None), "provide model OR model_factory")
    cfg = dict(config)
    for key, default in (("seed", 0), ("max_workers", 16), ("max_attempts", 3),
                         ("tasks_per_base", 6), ("scripts_per_task", 1),
                         ("retry_backoff_seconds", 0.5)):
        cfg.setdefault(key, default)
    for key in ("max_workers", "max_attempts", "tasks_per_base", "scripts_per_task"):
        _check(isinstance(cfg[key], int) and cfg[key] > 0, key + " must be positive")
    _check(cfg["retry_backoff_seconds"] >= 0, "retry delay must be nonnegative")
    _check(bool(cfg.get("output_dir")), "output_dir is required")
    direction_list, persona_list, behavior_list = map(_collection, (directions, personas, behaviors))
    behavior_list = [item for item in behavior_list if str(item.get("id", "")).casefold()
                     not in {"0", "none", "baseline", "no_interaction", "no-interaction", "a5"}]
    for name, collection in (("personas", persona_list), ("behaviors", behavior_list)):
        _check(bool(collection), name + " cannot be empty")
        _check(all(item.get("id") is not None and str(item["id"]).strip() for item in collection),
               name + " need IDs")
        _check(len({str(item["id"]) for item in collection}) == len(collection), name + " IDs must be unique")
    persona_list.sort(key=lambda item: str(item["id"]))
    behavior_list.sort(key=lambda item: str(item["id"]))
    pools = {kind: sorted([item for item in direction_list if item.get("kind", item.get("domain")) == kind],
                          key=lambda item: str(item.get("id", ""))) for kind in ("code", "general")}
    direction_by_id = {item["id"]: item for pool in pools.values() for item in pool}
    if sources is None:
        from .bulk_sources import group_inventory_records
        groups = group_inventory_records(_collection(inventory_records))
        bases = [{"id": group[0]["sandbox_configuration_key"], "records": group} for group in groups]
    else:
        unique = {}
        for source in sources:
            key = source.get("sandbox_configuration_key", source.get("id"))
            _check(_text(key), "source needs id or sandbox_configuration_key")
            if key not in unique:
                item = copy.deepcopy(source)
                item["id"] = key
                unique[key] = {"id": key, "source": item}
            else:
                # Preserve duplicate source provenance while using one base.
                target = unique[key]["source"].setdefault("lineage", {})
                for field in ("source_task_members", "source_refs"):
                    target.setdefault(field, [])
                    for entry in source.get("lineage", {}).get(field, []):
                        if entry not in target[field]:
                            target[field].append(entry)
        bases = list(unique.values())
    bases.sort(key=lambda item: item["id"])
    prompt_dir = Path(cfg.get("prompt_dir", Path(__file__).resolve().parent.parent / "prompts"))
    templates = {stage: (prompt_dir / (stage + ".md")).read_text(encoding="utf-8")
                 for stage in ("bulk_tasks", "bulk_scripts", "bulk_rules")}
    identity = {"seed": cfg["seed"], "tasks_per_base": cfg["tasks_per_base"],
                "scripts_per_task": cfg["scripts_per_task"], "bases": bases,
                "directions": pools, "personas": persona_list, "behaviors": behavior_list,
                "templates": templates, "model_id": cfg.get("model_id", cfg.get("model")),
                "script_schema_version": 3, "turn_count_choices": [2, 3, 4],
                "input_policy": cfg.get("input_policy", "environment_only_v4_capability_grounded"),
                "direction_sampling": "without_replacement_within_environment_v1",
                "frontend_function_contract": cfg.get("frontend_function_contract")}
    run_dir = Path(cfg["output_dir"]) / "bulk" / _hash(identity)
    runner = _Runner(cfg, model, model_factory, run_dir, templates)
    summary = {"run_dir": str(run_dir), "seed": cfg["seed"], "base_count": len(bases),
               "tasks_per_base": cfg["tasks_per_base"], "scripts_per_task": cfg["scripts_per_task"],
               "directions_per_task": 50,
               "direction_sampling": "without_replacement_within_environment_v1",
               "expected_tasks": len(bases) * cfg["tasks_per_base"],
               "expected_scripts": len(bases) * cfg["tasks_per_base"] * cfg["scripts_per_task"],
               "expected_rules": len(bases) * cfg["tasks_per_base"] * cfg["scripts_per_task"],
               "expected_samples": len(bases) * cfg["tasks_per_base"] * cfg["scripts_per_task"],
               "tasks": 0, "scripts": 0, "rules": 0, "completed_samples": 0,
               "completed_jobs": 0, "cached_jobs": 0,
               "failed_jobs": [], "reviewed": False, "execution_verified": False,
               "max_workers": cfg["max_workers"], "status": "running",
               "completed_base_groups": 0, "failed_base_groups": 0,
               "completed_script_batches": 0, "failed_script_batches": 0,
               "completed_rule_jobs": 0, "failed_rule_jobs": 0,
               "started_at": time.time(), "updated_at": time.time()}
    _write(run_dir / "run.json", {key: value for key, value in summary.items()})
    _write(run_dir / "summary.json", summary)
    _write(Path(cfg["output_dir"]) / "latest_run.json", {
        "run_dir": str(run_dir), "summary_path": str(run_dir / "summary.json")})

    def task_job(base):
        if "source" in base:
            source = base["source"]
        else:
            from .bulk_sources import build_source
            kwargs = {key: cfg[key] for key in
                      ("project_root", "max_files", "max_chars_per_file", "max_total_chars", "read_local") if key in cfg}
            source = build_source(base["records"], **kwargs)
        kind = source.get("kind", source.get("domain"))
        _check(kind in pools, "source kind must be code or general")
        source = {**source, "id": base["id"], "kind": kind}
        pool = pools[kind]
        required_directions = cfg["tasks_per_base"] * 50
        _check(len(pool) >= required_directions and len({item["id"] for item in pool}) == len(pool),
               "need at least %s distinct same-domain directions for disjoint 50-item slots" % required_directions)
        rng = random.Random(int(_hash({"seed": cfg["seed"], "base": base["id"]}), 16))
        # Sample once without replacement, then partition: six task/script
        # pairs receive 300 unique candidates, 50 per pair. Every environment
        # starts with the full domain pool. Seed + base makes retries stable.
        selected_directions = rng.sample(pool, required_directions)
        slots = []
        for index in range(cfg["tasks_per_base"]):
            chosen = selected_directions[index * 50:(index + 1) * 50]
            slots.append({"id": "task-%s-%02d" % (_hash(base["id"]), index + 1),
                          "directions": [{key: item[key] for key in ("id", "title", "description")
                                          if key in item} for item in chosen]})
        from .bulk_sources import model_environment
        outcome = runner.job("bulk_tasks", "base-" + _hash(base["id"]),
                             {"environment": model_environment(source), "task_slots": slots,
                              "_source_lineage": source.get("lineage", {})})
        # Reuse the exact source evidence supplied during task creation. Do not
        # reconstruct environment facts from model-generated prose at script time.
        outcome["_environment"] = source
        return outcome

    def script_context(task, environment):
        from .bulk_sources import model_environment
        rng = random.Random(int(_hash({"seed": cfg["seed"], "task": task["id"]}), 16))
        slots = []
        for index in range(cfg["scripts_per_task"]):
            script_id = "%s-script-%02d" % (task["id"], index + 1)
            count_rng = random.Random(int(_hash({"seed": cfg["seed"], "script": script_id,
                                               "purpose": "planned_turn_count"}), 16))
            slots.append({"id": script_id, "persona": rng.choice(persona_list),
                          "behavior": rng.choice(behavior_list), "turn_count": count_rng.choice((2, 3, 4))})
        return {"task": {key: value for key, value in task.items()
                         if key not in {"generation_metadata", "source_lineage"}},
                "task_directions": [{key: direction_by_id[ident][key]
                                     for key in ("id", "title", "description")
                                     if key in direction_by_id[ident]}
                                    for ident in task["generation_metadata"]["sampled_direction_ids"]],
                "environment": model_environment(environment),
                "script_schema_version": 3,
                "script_slots": slots, "_source_lineage": task.get("source_lineage", {}),
                "_task_record": task}

    def rule_context(script, context):
        result = {"task": context["task"], "script": {key: value for key, value in script.items()
                  if key not in {"generation_metadata", "source_lineage", "persona", "behavior"}},
                  "environment": context["environment"], "persona": script["persona"],
                  "behavior": script["behavior"], "rule_slot": {"id": script["id"] + "-rules"},
                  "checklist_variants": sample_checklist_variants("sample-" + script["id"], cfg["seed"]),
                  "_script_record": script, "_task_record": context["_task_record"],
                  "_source_lineage": context.get("_source_lineage", {})}
        if cfg.get("frontend_function_contract") is not None:
            result["frontend_function_contract"] = cfg["frontend_function_contract"]
        return result

    sample_paths = []

    def publish_sample(rules, context):
        sample = {"id": "sample-" + context["script"]["id"], "schema_version": 3,
                  "task": context["_task_record"], "script": context["_script_record"],
                  "rules": rules, "environment": context["environment"],
                  "persona": context["persona"], "behavior": context["behavior"],
                  "source_lineage": context.get("_source_lineage", {}),
                  "reviewed": False, "execution_verified": False}
        path = run_dir / "samples" / (sample["id"] + ".json")
        _write(path, sample)
        sample_paths.append(path)
        first = run_dir / "first_sample.json"
        if not first.exists():
            _write(first, sample)
        summary["first_sample_path"] = str(first)
        summary["completed_samples"] += 1

    queue = deque(("bulk_tasks", base) for base in bases)
    outcomes = []
    with ThreadPoolExecutor(max_workers=cfg["max_workers"]) as executor:
        pending = {}
        while queue or pending:
            while queue and len(pending) < cfg["max_workers"]:
                stage, item = queue.popleft()
                if stage == "bulk_tasks":
                    job_id = "base-" + _hash(item["id"])
                    future = executor.submit(task_job, item)
                elif stage == "bulk_scripts":
                    job_id = "scripts-" + item["task"]["id"]
                    future = executor.submit(runner.job, stage, job_id, item)
                else:
                    job_id = "rules-" + item["script"]["id"]
                    future = executor.submit(runner.rule_job, job_id, item)
                pending[future] = (stage, job_id, item)
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                stage, job_id, context = pending.pop(future)
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = {"ok": False, "cached": False, "stage": stage,
                               "job_id": job_id, "error": type(exc).__name__ + ": " + str(exc)}
                    _write(run_dir / "jobs" / job_id / "status.json", {"status": "failed", **outcome})
                if outcome["ok"]:
                    summary["completed_jobs"] += 1
                    summary["cached_jobs"] += int(outcome["cached"])
                    if stage == "bulk_tasks":
                        summary["tasks"] += len(outcome["result"]["tasks"])
                        summary["completed_base_groups"] += 1
                        for task in reversed(outcome["result"]["tasks"]):
                            queue.appendleft(("bulk_scripts", script_context(task, outcome["_environment"])))
                    elif stage == "bulk_scripts":
                        summary["scripts"] += len(outcome["result"]["scripts"])
                        summary["completed_script_batches"] += 1
                        for script in reversed(outcome["result"]["scripts"]):
                            queue.appendleft(("bulk_rules", rule_context(script, context)))
                    else:
                        summary["rules"] += 1
                        summary["completed_rule_jobs"] += 1
                        publish_sample(outcome["result"]["rules"], context)
                    outcomes.append({key: value for key, value in outcome.items()
                                     if key != "result" and not key.startswith("_")})
                else:
                    summary[{"bulk_tasks": "failed_base_groups", "bulk_scripts": "failed_script_batches",
                             "bulk_rules": "failed_rule_jobs"}[stage]] += 1
                    outcome.pop("_environment", None)
                    summary["failed_jobs"].append(outcome)
                summary["updated_at"] = time.time()
                _write(run_dir / "summary.json", summary)
    for stage, name in (("bulk_tasks", "tasks"), ("bulk_scripts", "scripts"), ("bulk_rules", "rules")):
        destination = run_dir / (name + ".jsonl")
        temporary = destination.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for outcome in sorted(outcomes, key=lambda item: item["job_id"]):
                if outcome["stage"] == stage:
                    result = _read(outcome["result_path"])[name]
                    for row in ([result] if stage == "bulk_rules" else result):
                        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(destination)
        summary[name + "_path"] = str(destination)
    destination = run_dir / "samples.jsonl"
    temporary = destination.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for path in sorted(sample_paths):
            handle.write(json.dumps(_read(path), ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(destination)
    summary["samples_path"] = str(destination)
    summary["status"] = "completed_with_failures" if summary["failed_jobs"] else "completed"
    _write(run_dir / "summary.json", summary)
    return summary

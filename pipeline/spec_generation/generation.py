"""Auditable, resumable generation with an injected synchronous JSON model call.

No network client lives here. ``model_call(stage, prompt)`` must return a dict.
Stage names are directions, task, script, and review. All randomness is local
and deterministic; rejected attempts never change a sampled persona/behavior.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Mapping


ModelCall = Callable[[str, str], dict]
TURN_FIELDS = (
    "id", "intent", "instruction", "trigger", "allowed_facts",
    "must_not_say", "example_utterance",
)
PUBLIC_EVENTS = {
    "session_start", "after_message", "after_question", "after_status",
    "silence",
}
PERSONA_FIELDS = {
    "id", "name", "age", "role", "title", "background", "expertise", "language",
    "description", "explicit_preferences", "implementation_detail_expectation",
    "speaking_style", "tone", "verbosity", "patience", "preferences", "traits",
    "voice", "voice_id",
}
ZERO_BEHAVIORS = {"0", "none", "baseline", "no_interaction", "no-interaction"}
PRIVATE_TRIGGER = re.compile(
    r"backbrain|back_brain|backend|tool[_ -]?(?:call|result)|harness|"
    r"evaluator|sandbox|private[_ -]?state|backbrain|backend|internal[_ -]?state|tool(?:[_ -]?call|[_ -]?return|[_ -]?result)",
    re.IGNORECASE,
)


class GenerationError(RuntimeError):
    """All allowed generation attempts were rejected or failed."""


class ValidationError(ValueError):
    """An artifact violates a structural or grounding constraint."""


class _IncompleteDirectionBatch(ValidationError):
    """Valid directions are saved; only the missing entries should be retried."""


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()[:24]


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _strings(value: Any, *, nonempty: bool = False) -> bool:
    return (isinstance(value, list) and (bool(value) or not nonempty)
            and all(_text(item) for item in value))


def _normalized(value: str) -> str:
    return re.sub(r"[\W_]+", "", value.casefold(), flags=re.UNICODE)


def _source_context(source: Mapping[str, Any]) -> dict:
    _require(_text(source.get("id")), "source.id is required")
    _require(source.get("kind") in {"code", "general"}, "invalid source.kind")
    manifest = source.get("environment_manifest")
    _require(isinstance(manifest, dict) and bool(manifest),
             "a nonempty environment_manifest is required")
    files = source.get("files", [])
    _require(isinstance(files, list) and bool(files), "actual file snippets are required")
    snippets = []
    for item in files:
        _require(isinstance(item, dict), "invalid file snippet")
        content = item.get("snippet", item.get("content"))
        _require(_text(item.get("path")) and _text(content),
                 "each source file needs path and nonempty snippet/content")
        snippets.append({"path": item["path"], "snippet": content})
    _require(len({item["path"] for item in snippets}) == len(snippets),
             "source file paths must be unique")
    return {"id": source["id"], "kind": source["kind"],
            "environment_manifest": manifest, "files": snippets,
            "lineage": source.get("lineage", {})}


def validate_task(task: dict, source: Mapping[str, Any]) -> None:
    """Validate exact snippet evidence and explicit, covered acceptance criteria."""
    context = _source_context(source)
    _require(isinstance(task, dict), "task must be an object")
    _require(task.get("source_id") == context["id"], "task source_id changed")
    _require(task.get("kind") == context["kind"], "task kind changed")
    for field in ("title", "instruction"):
        _require(_text(task.get(field)), "task needs " + field)
    available = {item["path"]: item["snippet"] for item in context["files"]}
    grounding = task.get("grounding")
    _require(isinstance(grounding, list) and bool(grounding), "grounding is required")
    for evidence in grounding:
        _require(isinstance(evidence, dict), "invalid grounding entry")
        path = evidence.get("path")
        _require(path in available, "grounding cites an unavailable source file")
        _require(_text(evidence.get("evidence")) and
                 evidence["evidence"] in available[path],
                 "grounding evidence must occur verbatim in the supplied snippet")
        _require(_text(evidence.get("usage")), "grounding usage is required")
    _validate_acceptance_contract(task)


def _validate_acceptance_contract(task: Mapping[str, Any]) -> None:
    _require(_text(task.get("instruction")), "contract instruction is required")
    criteria = task.get("acceptance")
    _require(isinstance(criteria, list) and bool(criteria), "acceptance is required")
    ids = []
    for item in criteria:
        _require(isinstance(item, dict) and _text(item.get("id")) and
                 _text(item.get("requirement")), "invalid acceptance criterion")
        ids.append(item["id"])
    _require(len(ids) == len(set(ids)), "acceptance IDs must be unique")
    plans = task.get("verifier_plan")
    _require(isinstance(plans, list) and bool(plans), "verifier_plan is required")
    covered = set()
    for item in plans:
        _require(isinstance(item, dict), "invalid verifier plan")
        _require(item.get("criterion_id") in ids, "verifier references unknown criterion")
        _require(item.get("method") in {
            "new_test", "mapped_existing_test", "state_check", "artifact_check", "manual_review"
        }, "unsupported verifier method")
        _require(_text(item.get("procedure")), "verifier procedure is required")
        if item["method"] == "mapped_existing_test":
            _require(_text(item.get("mapping_rationale")),
                     "existing tests require an explicit new-criterion mapping rationale")
        covered.add(item["criterion_id"])
    _require(covered == set(ids), "every acceptance criterion needs a verifier plan")


def validate_script(script: dict, task: Mapping[str, Any],
                    persona: Mapping[str, Any], behavior: Mapping[str, Any]) -> None:
    """Validate public-only triggers and a single unchanged behavior assignment."""
    _require(isinstance(script, dict), "script must be an object")
    _require(script.get("task_id") == task["id"], "script task_id changed")
    _require(str(script.get("persona_id")) == str(persona["id"]), "persona changed")
    _require(str(script.get("behavior_id")) == str(behavior["id"]), "behavior changed")
    turns = script.get("turns")
    _require(isinstance(turns, list) and 3 <= len(turns) <= 5,
             "script needs 3–5 substantive user turns, including the initial request")
    ids = set()
    for index, turn in enumerate(turns):
        _require(isinstance(turn, dict), "turn must be an object")
        for field in ("id", "intent", "instruction", "example_utterance"):
            _require(_text(turn.get(field)), "turn needs " + field)
        _require(turn["id"] not in ids, "turn IDs must be unique")
        ids.add(turn["id"])
        for field in ("allowed_facts", "must_not_say"):
            _require(_strings(turn.get(field)), field + " must be a string list")
        trigger = turn.get("trigger")
        _require(isinstance(trigger, dict), "trigger must be an object")
        _require(set(trigger) == {"source", "event", "condition"},
                 "trigger only permits source/event/condition")
        _require(trigger["source"] == "public_forebrain", "trigger must be public_forebrain")
        _require(trigger["event"] in PUBLIC_EVENTS, "unsupported public trigger event")
        _require(_text(trigger["condition"]), "trigger condition is required")
        _require(not PRIVATE_TRIGGER.search(trigger["condition"]),
                 "trigger refers to private execution or harness state")
        _require((trigger["event"] == "session_start") == (index == 0),
                 "only the first turn must use session_start")
    _validate_contract_versions(script, task)


def _validate_contract_versions(script: dict, task: Mapping[str, Any]) -> None:
    """Check draft acceptance evolution, without claiming verifier execution."""
    versions = script.get("contract_versions")
    _require(isinstance(versions, list) and bool(versions), "contract_versions is required")
    fields = ("instruction", "acceptance", "verifier_plan")
    turn_order = {turn["id"]: index for index, turn in enumerate(script["turns"])}
    previous, previous_turn, version_ids = {}, -1, set()
    for index, version in enumerate(versions):
        _require(isinstance(version, dict) and _text(version.get("id")), "version needs id")
        _require(version["id"] not in version_ids, "duplicate contract version id")
        version_ids.add(version["id"])
        turn_id = version.get("after_turn_id")
        _require(turn_id in turn_order and turn_order[turn_id] > previous_turn,
                 "contract versions must follow distinct chronological user turns")
        previous_turn = turn_order[turn_id]
        _validate_acceptance_contract(version)
        current = {item["id"]: item for item in version["acceptance"]}
        delta = version.get("delta")
        _require(isinstance(delta, dict) and set(delta) == {"added", "removed", "modified"},
                 "contract delta needs added/removed/modified")
        _require(all(_strings(delta[key]) and len(delta[key]) == len(set(delta[key]))
                     for key in delta), "invalid contract delta IDs")
        if index == 0:
            _require(previous_turn == 0 and all(version.get(key) == task.get(key) for key in fields),
                     "initial contract must equal the original task at the first turn")
            expected = {"added": set(), "removed": set(), "modified": set()}
        else:
            expected = {"added": set(current) - set(previous),
                        "removed": set(previous) - set(current),
                        "modified": {key for key in set(current) & set(previous)
                                     if current[key] != previous[key]}}
        _require(all(set(delta[key]) == expected[key] for key in expected),
                 "contract delta does not match acceptance changes")
        previous = current
    final = script.get("final_task_contract")
    _require(isinstance(final, dict) and final.get("status") == "draft_unverified",
             "final_task_contract must be marked draft_unverified")
    _require(all(final.get(key) == versions[-1].get(key) for key in fields),
             "final_task_contract must equal the last contract version")


def runtime_turn_payload(script: Mapping[str, Any], turn_index: int,
                         public_forebrain_history: list | None = None) -> dict:
    """Return only the current turn (zero based), never the full task or agenda.

    The caller must supply already-public dialogue, not tool or backend logs.
    Task-level instructions are intentionally omitted: they may contain facts
    scheduled for later turns. Examples guide wording, not prerecorded replies.
    """
    turns = script["turns"]
    if not 0 <= turn_index < len(turns):
        raise IndexError("turn_index outside script")
    history = public_forebrain_history or []
    for message in history:
        _require(isinstance(message, dict) and
                 message.get("role") in {"user", "assistant", "forebrain"} and
                 isinstance(message.get("content"), str) and
                 not message.get("tool_calls"), "history must contain only public dialogue")
    persona = {key: value for key, value in script.get("persona", {}).items()
               if key in PERSONA_FIELDS}
    _require(all(isinstance(value, (str, int, float, bool)) or value is None or
                 _strings(value) for value in persona.values()),
             "persona fields must be scalars or string lists")
    return copy.deepcopy({
        "task_id": script["task_id"], "persona_id": script["persona_id"],
        "behavior_id": script["behavior_id"], "persona": persona,
        "turn": {key: turns[turn_index][key] for key in TURN_FIELDS},
        "public_forebrain_history": [
            {"role": item["role"], "content": item["content"]} for item in history
        ],
    })


class GenerationPipeline:
    def __init__(self, model_call: ModelCall, output_dir: str | Path, seed: int = 0,
                 *, prompt_dir: str | Path | None = None, review: bool = True,
                 max_attempts: int = 3):
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.model_call = model_call
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.review = review
        self.max_attempts = max_attempts
        self.prompt_dir = (Path(prompt_dir) if prompt_dir else
                           Path(__file__).resolve().parent.parent / "prompts")
        self.templates = {name: (self.prompt_dir / (name + ".md")).read_text(encoding="utf-8")
                          for name in ("directions", "task", "script", "review")}

    def _rng(self, key: Any) -> random.Random:
        return random.Random(int(_digest({"seed": self.seed, "key": key}), 16))

    def _call(self, stage: str, prompt: str, directory: Path) -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "prompt.md").write_text(prompt, encoding="utf-8")
        _write(directory / "request.json", {"stage": stage, "seed": self.seed,
                                             "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
        response_file = directory / "response.json"
        if response_file.exists():
            response = _read(response_file)
        else:
            try:
                response = self.model_call(stage, prompt)
                _write(response_file, response)
            except Exception as exc:
                _write(directory / "error.json", {"type": type(exc).__name__, "message": str(exc)})
                raise
        _require(isinstance(response, dict), "model must return a JSON object")
        return response

    def _produce(self, stage: str, context: dict, validator: Callable[[dict], None],
                 *, metadata: dict | None = None) -> dict:
        identity = {"stage": stage, "context": context, "seed": self.seed,
                    "template": self.templates[stage], "review": self.review,
                    "review_template": self.templates["review"] if self.review else None}
        operation_id = _digest(identity)
        directory = self.output_dir / "operations" / operation_id
        result_path = directory / "result.json"
        if result_path.exists():
            result = _read(result_path)
            if stage == "directions":
                repaired = self._complete_direction_batch(result, context, directory / "cached_direction_repair")
                validator(repaired)
                if repaired != result:
                    backup = directory / "result.before_exact_dedup.json"
                    if not backup.exists():
                        backup.write_bytes(result_path.read_bytes())
                    _write(result_path, repaired)
                return repaired
            validator(result)
            return result
        directory.mkdir(parents=True, exist_ok=True)
        _write(directory / "context.json", identity)
        # Reuse saved candidates after count/duplicate failures. A partially
        # successful batch is supplemented, never replaced by another full batch.
        if stage == "directions" and not self.review:
            recoverable = []
            for attempt_dir in sorted(directory.glob("attempt-*")):
                response_path = attempt_dir / "generation" / "response.json"
                if response_path.exists():
                    candidate = _read(response_path)
                    if isinstance(candidate, dict) and isinstance(candidate.get("directions"), list):
                        unique, _ = self._unique_direction_items(
                            candidate["directions"], context.get("existing_directions", []), context["kind"])
                        recoverable.append((len(unique), attempt_dir, candidate))
            if recoverable:
                _, recovery_dir, candidate = max(recoverable, key=lambda item: (item[0], item[1].name))
                try:
                    result = self._complete_direction_batch(candidate, context, recovery_dir)
                    validator(result)
                    result["generation_metadata"] = {
                        "seed": self.seed, "operation_id": operation_id,
                        "attempt": int(recovery_dir.name.split("-")[-1]), "reviewed": False,
                        "recovered_saved_directions": True, **(metadata or {}),
                    }
                    _write(recovery_dir / "recovery_status.json", {"status": "accepted_after_unique_completion"})
                    _write(result_path, result)
                    return result
                except Exception as exc:
                    _write(recovery_dir / "recovery_status.json", {"status": "failed", "reason": str(exc)})
                    if isinstance(exc, _IncompleteDirectionBatch):
                        raise GenerationError(str(exc)) from exc
        previous = sorted(directory.glob("attempt-*/status.json"))
        feedback = [_read(path).get("reason", "") for path in previous
                    if _read(path).get("status") == "rejected"]
        # A crash after a model response but before status leaves an unfinished
        # attempt. Reuse its saved response instead of paying for another call.
        attempts = sorted(directory.glob("attempt-*"))
        start = len(attempts)
        if attempts and not (attempts[-1] / "status.json").exists():
            start -= 1
        for offset in range(self.max_attempts):
            attempt_index = start + offset + 1
            attempt_dir = directory / ("attempt-%06d" % attempt_index)
            payload = {"input": context, "seed": self.seed, "attempt": attempt_index,
                       "previous_rejections": feedback}
            prompt = self.templates[stage].replace("{{CONTEXT}}", _json(payload))
            try:
                result = self._call(stage, prompt, attempt_dir / "generation")
                if stage == "directions":
                    result = self._complete_direction_batch(result, context, attempt_dir)
                validator(result)
                if self.review:
                    review_input = {"stage": stage, "input": context, "candidate": result,
                                    "seed": self.seed, "attempt": attempt_index}
                    review_prompt = self.templates["review"].replace("{{CONTEXT}}", _json(review_input))
                    verdict = self._call("review", review_prompt, attempt_dir / "review")
                    _require(type(verdict.get("approved")) is bool, "review needs boolean approved")
                    _require(_strings(verdict.get("issues")), "review needs an issues list")
                    _require(verdict["approved"] and not verdict["issues"],
                             "review rejected: " + "; ".join(verdict["issues"]))
                result = copy.deepcopy(result)
                result["generation_metadata"] = {
                    "seed": self.seed, "operation_id": operation_id,
                    "attempt": attempt_index, "reviewed": self.review,
                    "previous_rejections": feedback, **(metadata or {}),
                }
                _write(attempt_dir / "status.json", {"status": "accepted"})
                _write(result_path, result)
                return result
            except Exception as exc:
                reason = type(exc).__name__ + ": " + str(exc)
                _write(attempt_dir / "status.json", {"status": "rejected", "reason": reason})
                feedback.append(reason)
                if isinstance(exc, _IncompleteDirectionBatch) and not self.review:
                    raise GenerationError(str(exc)) from exc
        raise GenerationError("%s failed after %s attempts; audit: %s" %
                              (stage, self.max_attempts, directory))

    @staticmethod
    def _unique_direction_items(items: list, existing: list, kind: str) -> tuple[list, list]:
        """Keep first well-formed entries, matching exact normalized text per domain."""
        titles = {_normalized(item["title"]) for item in existing if item.get("kind") == kind}
        details = {_normalized(item["description"]) for item in existing if item.get("kind") == kind}
        retained, removed = [], []
        for index, item in enumerate(items):
            reason = None
            if (not isinstance(item, dict) or item.get("kind") != kind or
                    not _text(item.get("title")) or not _text(item.get("description"))):
                reason = "missing or invalid direction fields"
            else:
                title, detail = _normalized(item["title"]), _normalized(item["description"])
                if not title or not detail:
                    reason = "empty normalized title or description"
                elif title in titles or detail in details:
                    reason = "duplicate normalized title or description within domain"
                else:
                    titles.add(title)
                    details.add(detail)
                    retained.append(copy.deepcopy(item))
            if reason:
                removed.append({"index": index, "reason": reason, "item": copy.deepcopy(item)})
        return retained, removed

    def _complete_direction_batch(self, result: dict, context: dict, directory: Path) -> dict:
        """Keep unique entries and generate only the deficit, with bounded retries.

        Raw API responses are immutable. Saved supplements are reusable on resume;
        exact text duplicates are a basic data check, never a semantic model review.
        """
        original = result.get("directions")
        if not isinstance(original, list):
            return result
        count, kind = context["count"], context["kind"]
        existing = context.get("existing_directions", [])
        candidates = copy.deepcopy(original)
        supplement_dirs = sorted(directory.glob("supplement-*"))
        for supplement_dir in supplement_dirs:
            response_path = supplement_dir / "response.json"
            if response_path.exists():
                response = _read(response_path)
                if isinstance(response, dict) and isinstance(response.get("directions"), list):
                    candidates.extend(response["directions"])
        items, removed = self._unique_direction_items(candidates, existing, kind)
        if len(items) > count:
            removed.extend({"reason": "valid surplus beyond requested count", "item": item}
                           for item in items[count:])
            items = items[:count]
        if len(items) == count and not removed and not supplement_dirs and len(original) == count:
            return result
        assembled = copy.deepcopy(result)
        calls = 0
        call_errors = []

        def save() -> None:
            assembled["directions"] = copy.deepcopy(items)
            assembled["batch_completion"] = {
                "requested_count": count, "original_count": len(original),
                "supplement_calls": len(supplement_dirs) + calls,
                "returned_count": len(items), "removed_count": len(removed),
            }
            _write(directory / "assembled_response.json", assembled)
            _write(directory / "deduplication_report.json", {
                "kind": kind, "requested_count": count, "retained_count": len(items),
                "removed": removed, "call_errors": call_errors,
                "match_policy": "normalized exact title OR description within the same domain",
            })

        save()
        next_index = max((int(path.name.split("-")[-1]) for path in supplement_dirs), default=0)
        for offset in range(1, self.max_attempts + 1):
            missing = count - len(items)
            if missing <= 0:
                break
            index = next_index + offset
            extra_context = copy.deepcopy(context)
            extra_context["count"] = missing
            extra_context["existing_directions"] = existing + [
                {**item, "id": "pending-%04d" % position} for position, item in enumerate(items, 1)]
            extra_context["batch_completion_note"] = (
                "Already retained %d unique entries from a requested batch of %d. Generate exactly "
                "%d missing NEW entries, in English. All existing_directions are already saved; "
                "do not repeat their titles, descriptions, or merely rephrase the same direction. "
                "Only return the missing entries, never the retained entries." % (len(items), count, missing))
            extra_context["duplicate_feedback"] = [
                {"reason": item["reason"], "direction": item["item"]} for item in removed
                if "duplicate" in item["reason"]]
            payload = {"input": extra_context, "seed": self.seed, "attempt": index,
                       "previous_rejections": call_errors}
            prompt = self.templates["directions"].replace("{{CONTEXT}}", _json(payload))
            calls += 1
            try:
                supplement = self._call("directions", prompt, directory / ("supplement-%02d" % index))
                additions = supplement.get("directions")
                _require(isinstance(additions, list), "direction supplement needs a directions list")
                unique, rejected = self._unique_direction_items(additions, existing + items, kind)
                removed.extend(rejected)
                if len(unique) > missing:
                    removed.extend({"reason": "valid surplus beyond requested count", "item": item}
                                   for item in unique[missing:])
                items.extend(unique[:missing])
            except Exception as exc:
                call_errors.append(type(exc).__name__ + ": " + str(exc))
            save()
        if len(items) != count:
            raise _IncompleteDirectionBatch(
                "direction batch retained %d unique entries; supplement only the %d missing entries; audit: %s" %
                (len(items), count - len(items), directory))
        return assembled

    def generate_directions(self, total: int = 1000, batch_size: int = 25,
                            capabilities_summary: Any = None) -> list[dict]:
        """Generate a resumable bank, replacing only exact within-domain duplicates.

        Basic field/count/uniqueness checks require no independent model review.
        A direction is not execution evidence.
        """
        if total < 100 or batch_size < 1:
            raise ValueError("total must be at least 100 and batch_size must be positive")
        config = {"total": total, "batch_size": batch_size, "seed": self.seed,
                  "capabilities_summary": capabilities_summary,
                  "template": self.templates["directions"], "review": self.review,
                  "review_template": self.templates["review"] if self.review else None}
        path = self.output_dir / "direction_banks" / _digest(config) / "state.json"
        state = _read(path) if path.exists() else {"config": config, "directions": []}
        bank = state["directions"]
        cleaned, removed, used_ids = [], [], set()
        for item in bank:
            retained, rejected = self._unique_direction_items([item], cleaned, item.get("kind"))
            if retained and (not _text(item.get("id")) or item["id"] in used_ids):
                rejected = [{"item": item, "reason": "missing or duplicate direction ID"}]
                retained = []
            if retained:
                cleaned.extend(retained)
                used_ids.add(item["id"])
            removed.extend(rejected)
        if removed:
            backup_index = 1
            while path.with_name("state.before_exact_dedup-%04d.json" % backup_index).exists():
                backup_index += 1
            backup = path.with_name("state.before_exact_dedup-%04d.json" % backup_index)
            backup.write_bytes(path.read_bytes())
            report = path.with_name("deduplication_report-%04d.json" % backup_index)
            _write(report, {"backup": str(backup), "before_count": len(bank),
                            "retained_count": len(cleaned), "removed": removed})
            bank = state["directions"] = cleaned
            state["complete"] = False
            state.setdefault("deduplication_reports", []).append(str(report))
            _write(path, state)
        targets = {"code": total // 2, "general": total - total // 2}
        for kind, target in targets.items():
            while sum(item["kind"] == kind for item in bank) < target:
                existing = [item for item in bank if item["kind"] == kind]
                count = min(batch_size, target - len(existing))
                known = {_normalized(item["title"]) for item in existing}
                descriptions = {_normalized(item["description"]) for item in existing}

                def validate_batch(result: dict) -> None:
                    items = result.get("directions")
                    _require(isinstance(items, list) and len(items) == count,
                             "direction batch must contain exactly %d items" % count)
                    titles, details = set(known), set(descriptions)
                    for item in items:
                        _require(isinstance(item, dict) and item.get("kind") == kind,
                                 "direction kind must match requested kind")
                        for field in ("title", "description"):
                            _require(_text(item.get(field)), "direction needs " + field)
                        title, detail = _normalized(item["title"]), _normalized(item["description"])
                        _require(bool(title) and bool(detail) and title not in titles and detail not in details,
                                 "duplicate direction title or description")
                        titles.add(title)
                        details.add(detail)

                context = {"kind": kind, "count": count,
                           "existing_directions": [
                               {key: item[key] for key in ("id", "kind", "title", "description")}
                               for item in existing
                           ],
                           "capabilities_summary": capabilities_summary}
                result = self._produce("directions", context, validate_batch)
                used_ids = {item["id"] for item in bank}
                next_slot = 1
                for item in result["directions"]:
                    while "direction-%s-%04d" % (kind, next_slot) in used_ids:
                        next_slot += 1
                    direction_id = "direction-%s-%04d" % (kind, next_slot)
                    used_ids.add(direction_id)
                    bank.append({"id": direction_id,
                                 "kind": kind, "title": item["title"],
                                 "description": item["description"],
                                 "generation_metadata": result["generation_metadata"]})
                state["complete"] = len(bank) == total
                _write(path, state)
        return copy.deepcopy(bank)

    def generate_task(self, source: dict, directions: list[dict], *, task_index: int = 0) -> dict:
        context = _source_context(source)
        pool = [item for item in directions if item.get("kind") == source["kind"]]
        _require(len(pool) >= 50, "at least 50 compatible directions are required")
        _require(all(_text(item.get("id")) for item in pool), "directions need IDs")
        _require(len({item["id"] for item in pool}) == len(pool), "direction IDs must be unique")
        pool = sorted(pool, key=lambda item: item["id"])
        selection_key = {"source": context, "task_index": task_index}
        selected = self._rng(selection_key).sample(pool, 50)
        selected = [{key: item[key] for key in ("id", "kind", "title", "description")}
                    for item in selected]
        task_id = "task-" + _digest({"selection": selection_key, "seed": self.seed,
                                     "directions": selected})
        task_context = {"task_id": task_id, "source": context, "directions": selected}

        def validator(task: dict) -> None:
            _require(task.get("id") == task_id, "task id changed")
            _require(task.get("chosen_direction_id") in {item["id"] for item in selected},
                     "chosen_direction_id must belong to the sampled 50 directions")
            validate_task(task, context)

        return self._produce("task", task_context, validator, metadata={
            "source_lineage": context["lineage"], "source_id": context["id"],
            "selected_directions": selected, "task_index": task_index,
        })

    def generate_script(self, task: dict, personas: list[dict], behaviors: list[dict],
                        *, script_index: int = 0) -> dict:
        _require(_text(task.get("id")), "task needs id")
        _require(bool(personas), "personas cannot be empty")
        for item in personas + behaviors:
            _require(isinstance(item, dict) and item.get("id") is not None and
                     _text(str(item.get("id", ""))),
                     "personas and behaviors need IDs")
        candidates = [item for item in behaviors
                      if str(item["id"]).strip().casefold() not in ZERO_BEHAVIORS]
        _require(len(candidates) == 23 and len({str(item["id"]) for item in candidates}) == 23,
                 "exactly 23 distinct nonzero behavior types are required")
        _require(len({str(item["id"]) for item in personas}) == len(personas),
                 "persona IDs must be unique")
        rng = self._rng({"task_id": task["id"], "script_index": script_index})
        persona = rng.choice(sorted(personas, key=lambda item: str(item["id"])))
        behavior = rng.choice(sorted(candidates, key=lambda item: str(item["id"])))
        context = {"task": task, "persona": persona, "behavior": behavior,
                   "script_index": script_index}
        result = self._produce("script", context,
                               lambda script: validate_script(script, task, persona, behavior),
                               metadata={"persona_id": persona["id"], "behavior_id": behavior["id"],
                                         "script_index": script_index,
                                         "source_lineage": task.get("generation_metadata", {}).get("source_lineage", {}),
                                         "task_operation_id": task.get("generation_metadata", {}).get("operation_id")})
        # Keep the actual sampled persona, never a model-rewritten substitute.
        result["persona"] = copy.deepcopy(persona)
        result["behavior"] = copy.deepcopy(behavior)
        return result

    def run(self, source: dict, directions: list[dict], personas: list[dict],
            behaviors: list[dict], *, task_index: int = 0, script_index: int = 0) -> dict:
        task = self.generate_task(source, directions, task_index=task_index)
        script = self.generate_script(task, personas, behaviors, script_index=script_index)
        return {"task": task, "script": script}

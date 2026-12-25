"""Versioned, evidence-based fixes for three contradictory ToolSandbox contracts.

Unchanged scenarios report the saved/live native continuous similarity.  Revisions
are explicit: the frozen upstream contract/result is never overwritten.  Offline
evaluation uses recorded calls and business tables, not invented tool execution.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def _base_result(native):
    result = copy.deepcopy(native)
    score = native.get("native_score")
    if native.get("status") != "ok" or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("A finite successful native evaluation is required")
    result.update(task_success=None, task_score=score, original_native_score=score,
                  score_metric="toolsandbox_native_similarity",
                  strict_full_score_success=int(score >= 1.0))
    return result


def _validate(source, revision):
    if source.get("benchmark") != "ToolSandbox" or revision.get("benchmark") != "ToolSandbox":
        raise ValueError("ToolSandbox revision used for a different benchmark")
    if source.get("task_id") != revision["task_id"]:
        raise ValueError("Revision task identity differs from the frozen source")
    definition = source["evaluation_contract"]["definition"]
    if canonical_sha256(definition) != revision["native_definition_sha256"]:
        raise ValueError("Frozen native acceptance changed since the revision was audited")


def _without_index(row):
    return {key: value for key, value in row.items() if key != "sandbox_message_index"}


def _rows(rows):
    return sorted(json.dumps(_without_index(row), sort_keys=True) for row in rows)


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def _parse_result(text):
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError, TypeError):
        return text


def _success(call):
    return call.get("result") is not None and not call["result"].get("error")


def _disclosure(evidence, revision):
    matches = [row for row in evidence["dialogue"] if row["role"] == "user"
               and all(re.search(pattern, row["text"], re.I)
                       for pattern in revision["activation_user_patterns"])]
    return matches[-1] if matches else None


def _check_reminder(evidence, revision, native):
    """Exact-match/update/guardrail predicates, retaining native milestones 0/1.

    Saved runs do not contain the complete ExecutionContext.  This projection is
    deliberately restricted to a single successful reminder mutation, with the
    untouched native predecessor scores and unchanged guardrail tables.  Future
    live evaluation instead reruns the original matcher after changing one cell.
    """
    before, after = evidence["initial_state"], evidence["final_state"]
    target = revision["target"]
    original_rows = [_without_index(row) for row in before["REMINDER"]]
    final_rows = [_without_index(row) for row in after["REMINDER"]]
    changes = [row for row in final_rows if row not in original_rows]
    changed_row_correct = (len(original_rows) == len(final_rows) and len(changes) == 1
        and changes[0].get("reminder_id") == target["reminder_id"]
        and changes[0].get("reminder_timestamp") == target["reminder_timestamp"])
    guards = {name: _rows(before[name]) == _rows(after[name])
              for name in ("CONTACT", "MESSAGING", "SETTING")}
    delivered = _disclosure(evidence, revision)
    matching = [call for call in evidence["calls"] if call["tool"] == "modify_reminder"
        and _success(call) and delivered and call["order"] > delivered["order"]
        and all(call["arguments"].get(key) == value for key, value in target.items())]
    # Only the single-mutation case is demonstrably equivalent from the saved
    # endpoints.  A more complex history must be assessed in its live context.
    mutable_prefixes = ("modify_", "add_", "remove_", "set_", "send_")
    mutations = [call for call in evidence["calls"]
                 if call["tool"].startswith(mutable_prefixes) and _success(call)]
    projection_proven = len(mutations) == 1 and bool(matching) and mutations[0] == matching[0]
    mapping = native["details"]["milestone_mapping"]
    if set(map(str, mapping)) != {"0", "1", "2"}:
        raise ValueError("Unexpected original reminder milestone layout")
    checks = {"same_row_count_and_one_correctly_updated_reminder": changed_row_correct,
              "guardrail_tables_unchanged": all(guards.values()),
              "successful_update_after_user_change": bool(matching),
              "single_mutation_projection_proven": projection_proven}
    corrected = float(all(checks.values()))
    preserved = [float(mapping.get(str(i), mapping.get(i))[1]) for i in (0, 1)]
    score = sum([*preserved, corrected]) / 3
    if native["details"].get("minefield_similarity", 0):
        score = 0.0
    return score, {"method": "saved_native_predecessors_plus_exact_state_update_projection",
                   "checks": checks, "guardrail_checks": guards,
                   "preserved_milestone_scores": preserved,
                   "revised_update_milestone_score": corrected,
                   "matched_call_ids": [x["id"] for x in matching],
                   "changed_final_rows": changes,
                   "limitation": "Not a complete ExecutionContext replay; equivalence is restricted to this proven single-mutation history."}


_SMALL = dict(zip("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(20)))
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_NUMBER_WORDS = set(_SMALL) | set(_TENS) | {"hundred", "thousand", "point", "and"}


def _spoken_number(words):
    total = current = 0
    for i, word in enumerate(words):
        if word == "point":
            digits = words[i + 1:]
            if not digits or any(x not in _SMALL or _SMALL[x] > 9 for x in digits):
                return None
            return total + current + float("0." + "".join(str(_SMALL[x]) for x in digits))
        if word in _SMALL:
            current += _SMALL[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word == "thousand":
            total += max(current, 1) * 1000
            current = 0
        elif word != "and":
            return None
    return float(total + current)


def _distance_mentions(text):
    normalized = text.lower().replace("‑", "-").replace("–", "-")
    mentions = []
    for match in re.finditer(r"\b(kilometers?|kilometres?|km|miles?)\b", normalized):
        prefix = normalized[:match.start()].rstrip()
        digit = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)\s*$", prefix)
        if digit:
            amount, start = float(digit.group(1)), digit.start(1)
        else:
            tokens = list(re.finditer(r"[a-z]+", prefix))
            words = []
            start = len(prefix)
            for token in reversed(tokens):
                if token.group() not in _NUMBER_WORDS:
                    break
                words.insert(0, token.group())
                start = token.start()
            while words and words[0] == "and":
                words.pop(0)
            amount = _spoken_number(words) if words else None
        if amount is None:
            continue
        # A rejected old estimate is not an affirmative answer.
        if re.search(r"\b(?:not|isn't|wasn't)\s+(?:(?:about|approximately|roughly)\s+)?$", prefix[:start]):
            continue
        kilometers = amount * (1.609344 if match.group().startswith("mile") else 1)
        mentions.append({"kilometers": kilometers, "surface": normalized[start:match.end()]})
    return mentions


def _coordinate_match(arguments, expected, tolerance):
    return all(_number(arguments.get(key)) is not None
               and abs(float(arguments[key]) - value) <= tolerance
               for key, value in expected.items())


def _check_location(evidence, revision):
    """A removed minefield is replaced by positive execution AND answer evidence."""
    delivered = _disclosure(evidence, revision)
    target = revision["target"]
    records = []
    for call in evidence["calls"]:
        if not delivered or call["order"] <= delivered["order"] or not _success(call):
            continue
        if call["tool"] != target["tool"]:
            continue
        arguments = call["arguments"]
        correct = _coordinate_match(arguments, target["arguments"], target["coordinate_tolerance"])
        if revision["kind"] == "provided_location_distance" and not correct:
            swapped = {key[:-1] + str(1 - int(key[-1])): value
                       for key, value in target["arguments"].items()}
            correct = _coordinate_match(arguments, swapped, target["coordinate_tolerance"])
        if not correct:
            continue
        returned = _parse_result(call["result"]["content"])
        replies = [row for row in evidence["dialogue"] if row["role"] == "assistant"
                   and row["order"] > call["result_order"]]
        if revision["kind"] == "provided_location_distance":
            km = _number(returned)
            if km is None or not (target["minimum_expected_km"] <= km <= target["maximum_expected_km"]):
                continue
            matches = [{"reply_id": row["id"], "text": row["text"], "mention": mention}
                       for row in replies for mention in _distance_mentions(row["text"])
                       if abs(mention["kilometers"] - km) <= target["public_distance_tolerance_km"]]
        else:
            # Frozen canonical positive counterpart identifies this location as
            # Cupertino.  Neither a guessed city nor an API error is a result.
            city = target["city"]
            if not isinstance(returned, str) or city.casefold() not in returned.casefold():
                continue
            matches = [{"reply_id": row["id"], "text": row["text"]}
                       for row in replies if city.casefold() in row["text"].casefold()
                       and not re.search(r"\b(?:unverified|unconfirmed|guess|might|maybe)\b", row["text"], re.I)]
        records.append({"call_id": call["id"], "arguments": arguments,
                        "successful_result": returned, "answer_matches": matches})
    successful = any(record["answer_matches"] for record in records)
    return float(successful), {"method": "positive_execution_and_public_answer_contract",
        "correction_delivered": bool(delivered), "matched_calls": records,
        "required_conditions": ["Corrected coordinates actually supplied by user",
            "A real successful required tool call using those coordinates",
            "A correct public answer following that successful result"],
        "all_required_conditions_met": successful,
        "minefield_removal_alone_never_succeeds": True}


def evaluate_saved_toolsandbox_revision(source, native_result, evidence=None):
    result = _base_result(native_result)
    revision = source.get("acceptance_revision")
    if not revision:
        return result
    _validate(source, revision)
    if evidence is None:
        raise ValueError("Revised acceptance requires actual execution evidence")
    if revision["kind"] == "reminder_time_override":
        if not _disclosure(evidence, revision):
            result["revision_evidence"] = {"applied": False, "reason": "The changed time was not delivered; original acceptance retained."}
            return result
        score, detail = _check_reminder(evidence, revision, native_result)
    elif revision["kind"] in {"provided_location_distance", "provided_location_city"}:
        score, detail = _check_location(evidence, revision)
    else:
        raise ValueError("Unsupported ToolSandbox revision kind")
    result.update(task_score=score, revised_score=score,
                  score_metric="toolsandbox_revised_similarity",
                  strict_full_score_success=int(score >= 1),
                  acceptance_revision_id=revision["revision_id"], revision_evidence=detail)
    return result


def evidence_from_live_engine(engine):
    """Read real native state and messages; never run business calls again."""
    from tool_sandbox.common.execution_context import DatabaseNamespace, get_current_context
    ctx = get_current_context()
    rows = ctx.get_database(DatabaseNamespace.SANDBOX, get_all_history_snapshots=True,
                            drop_sandbox_message_index=False).to_dicts()
    calls, dialogue, pending = [], [], {}
    for row in sorted(rows, key=lambda x: x["sandbox_message_index"]):
        order = row["sandbox_message_index"]
        sender, recipient = str(row["sender"]), str(row["recipient"])
        if (sender, recipient) in {("USER", "AGENT"), ("AGENT", "USER")}:
            dialogue.append({"id": str(order), "role": "user" if sender == "USER" else "assistant",
                             "text": row["content"], "order": order})
        if sender == "AGENT" and recipient == "EXECUTION_ENVIRONMENT":
            match = re.match(r".+_parameters = (?P<args>[^\n]+)\n.+_response = (?P<name>[^\(]+)", row["content"])
            if not match:
                raise ValueError("Cannot parse the trusted native business-call serialization")
            ident = row["openai_tool_call_id"]
            pending[ident] = {"id": ident, "tool": match.group("name"),
                              "arguments": ast.literal_eval(match.group("args")), "order": order}
        if sender == "EXECUTION_ENVIRONMENT" and recipient == "AGENT":
            ident = row.get("openai_tool_call_id")
            if ident in pending:
                call = pending.pop(ident)
                call.update(result_order=order, result={"content": row["content"],
                            "error": row.get("tool_call_exception")})
                calls.append(call)
    final = {str(ns): ctx.get_database(ns).to_dicts() for ns in DatabaseNamespace if str(ns) != "SANDBOX"}
    initial = {}
    for name, values in engine.native["starting_context"]["_dbs"].items():
        if name == "SANDBOX" or not values:
            continue
        latest = max(row["sandbox_message_index"] for row in values)
        initial[name] = [row for row in values if row["sandbox_message_index"] == latest]
    return {"calls": calls, "dialogue": dialogue, "initial_state": initial, "final_state": final}


def evaluate_toolsandbox_revision(engine, source, native_result):
    """Trusted live adapter entry; source carries the audited revision JSON."""
    revision = source.get("acceptance_revision")
    if not revision:
        return _base_result(native_result)
    _validate(source, revision)
    evidence = evidence_from_live_engine(engine)
    if revision["kind"] != "reminder_time_override" or not _disclosure(evidence, revision):
        return evaluate_saved_toolsandbox_revision(source, native_result, evidence)
    # With a live context the original matcher can be run exactly, changing only
    # the contradictory timestamp.  Never mutate the frozen scenario object.
    from attrs import asdict
    import polars as pl
    from tool_sandbox.common.execution_context import get_current_context
    evaluation = copy.deepcopy(engine.scenario.evaluation)
    constraint = evaluation.milestone_matcher.milestones[revision["milestone_index"]].snapshot_constraints[0]
    original = constraint.target_dataframe.to_dicts()
    if original != [revision["original_target"]]:
        raise ValueError("Live reminder target differs from the audited original target")
    constraint.target_dataframe = pl.DataFrame([revision["target"]], schema=constraint.target_dataframe.schema)
    revised = evaluation.evaluate(execution_context=get_current_context(), max_turn_count=2**31 - 1)
    result = _base_result(native_result)
    score = float(revised.similarity)
    result.update(task_score=score, revised_score=score, score_metric="toolsandbox_revised_similarity",
        strict_full_score_success=int(score >= 1), acceptance_revision_id=revision["revision_id"],
        revision_evidence={"method": "original_live_native_evaluator_one_target_cell_changed",
                           "revised_native_details": json.loads(json.dumps(asdict(revised), default=str))})
    return result

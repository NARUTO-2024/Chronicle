"""Versioned, JSON-only boundaries shared by rollout and unequal-advantage GRPO.

Token intervals are half-open and relative to the *completion*, never to decoded
characters. Prefixes contain the exact generation prompt and immutable media
references. This module deliberately has no torch, Ray, or Docker dependency.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

SCHEMA_VERSION = "gander_unequal_advantage_v1"
BENCHMARK_REWARD_PROTOCOL = "benchmark_turn_based_v2_2"
SNAPSHOT_REWARD_PROTOCOL = "benchmark_single_turn_snapshot"
LEGACY_REWARD_PROTOCOL = "legacy_four_checklist_v1"
BENCHMARK_DIMENSIONS = {"USER": ("backend", "public_reply"),
                        "BACKEND": ("persona_consistency", "faithful_relay")}
BENCHMARK_EVIDENCE_MODES = ("snapshot_proposals", "snapshot_receipt_window", "executed_e2e")
SNAPSHOT_DIMENSIONS = {"USER": ("user_content", "persona_consistency", "backend_tool_choice", "backend_tool_arguments"),
                       "BACKEND": ("persona_consistency", "faithful_relay")}
CHITCHAT_DIMENSIONS = ("user_content", "persona_consistency", "no_backend_call")
SNAPSHOT_DIMENSIONS["CHITCHAT"] = CHITCHAT_DIMENSIONS
BENCHMARK_DIMENSIONS["CHITCHAT"] = CHITCHAT_DIMENSIONS

def is_chitchat(event):
    return event.get("source") == "user" and event.get("delivered_behavior_id") == "CHITCHAT"

OFFICIAL_REWARD_PROTOCOLS = (BENCHMARK_REWARD_PROTOCOL, SNAPSHOT_REWARD_PROTOCOL)


def reward_dimensions(protocol):
    return SNAPSHOT_DIMENSIONS if protocol == SNAPSHOT_REWARD_PROTOCOL else BENCHMARK_DIMENSIONS


class ContractError(ValueError):
    pass


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _identifier(value: Any, label: str) -> None:
    _require(isinstance(value, str) and bool(value), f"{label} must be a nonempty string")


def prefix_fingerprint(prefix: Mapping[str, Any], verify_media: bool = False) -> str:
    _require(isinstance(prefix, Mapping), "prefix must be an object")
    ids = prefix.get("input_ids")
    _require(isinstance(ids, list) and bool(ids) and
             all(type(i) is int and i >= 0 for i in ids), "prefix.input_ids must be nonempty token IDs")
    _identifier(prefix.get("preprocessing_version"), "prefix.preprocessing_version")
    for media in prefix.get("audio_inputs", []):
        _require(isinstance(media, dict), "audio_inputs entries must be immutable reference objects")
        _identifier(media.get("path"), "audio_inputs.path")
        checksum = media.get("sha256")
        _require(isinstance(checksum, str) and len(checksum) == 64 and
                 all(c in "0123456789abcdef" for c in checksum), "audio_inputs.sha256 is required")
        if verify_media:
            _require(file_sha256(media["path"]) == checksum, f"audio hash changed: {media['path']}")
    for bound in prefix.get("audio_bounds", []):
        _require(isinstance(bound, list) and len(bound) == 2 and
                 all(type(i) is int for i in bound) and
                 0 <= bound[0] < bound[1] <= len(ids), "audio_bounds must index the original prompt")
    # Includes complete system/tool/state context and references, not public text alone.
    return canonical_hash(dict(prefix))


def _benchmark_verdict(value: Any, input_kind: str, protocol=BENCHMARK_REWARD_PROTOCOL) -> dict:
    """Use the benchmark's actual strict validator, not a parallel RL rubric."""
    source = (Path(__file__).resolve().parents[3] / "benchmark/CVPR-2027/"
              "CVPR-becnhmark/src")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    _require(isinstance(value, dict), "benchmark_result must contain the official verdict")
    try:
        if protocol == SNAPSHOT_REWARD_PROTOCOL:
            from gander_benchmark.judging import validate_checklist_result
            from gander_benchmark.backend_snapshots import validate_backend_score
            validator = validate_checklist_result if input_kind == "USER" else validate_backend_score
            if input_kind == "CHITCHAT":
                from gander_benchmark.judging import validate_chitchat_result
                validator = validate_chitchat_result
            result = validator({"items": value.get("items")})
        else:
            from gander_benchmark.evaluation.turn_judging_v2 import validate_turn_result
            result = validate_turn_result({"category": value.get("category"),
                                           "scores": value.get("scores")}, input_kind)
    except (TypeError, ValueError, KeyError) as exc:
        raise ContractError("invalid benchmark verdict: " + str(exc)) from exc
    _require(value == result, "benchmark_result differs from official normalized verdict")
    return result


def parse_judge_reply(reply: Any, *, candidate_id: str, checklist_version: str,
                      reward_protocol: str | None = None, input_kind: str | None = None,
                      prompt_sha256: str | None = None, evidence_mode: str | None = None,
                      input_sha256: str | None = None) -> dict:
    """Validate scores with an explicit protocol; never reinterpret old labels.

    Missing protocol is supported only for historical four-item audit artifacts.
    New runs declare the benchmark protocol on their batch and checklist; those
    callers must supply it here, so an old cached score cannot enter a new loss.
    """
    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ContractError("judge reply is not JSON") from exc
    _require(isinstance(reply, dict), "judge reply must be an object")
    _require(reply.get("status", "valid") in ("valid", "ok"), "judge service error")
    _require(reply.get("candidate_id") == candidate_id, "judge candidate missing or mismatched")
    _require(reply.get("checklist_version") == checklist_version, "judge checklist mismatch")
    actual_protocol = reply.get("protocol", LEGACY_REWARD_PROTOCOL)
    expected_protocol = reward_protocol or actual_protocol
    _require(expected_protocol in (LEGACY_REWARD_PROTOCOL, *OFFICIAL_REWARD_PROTOCOLS),
             "unsupported reward protocol")
    _require(actual_protocol == expected_protocol, "judge reward protocol mismatch; old labels cannot be reused")
    bits, evidence = reply.get("bits"), reply.get("evidence")
    if expected_protocol in OFFICIAL_REWARD_PROTOCOLS:
        dimensions = reward_dimensions(expected_protocol)
        kind = input_kind or reply.get("source")
        _require(kind in dimensions and reply.get("source") == kind,
                 "judge input kind does not match benchmark boundary")
        digest = reply.get("prompt_sha256")
        _require(isinstance(digest, str) and len(digest) == 64 and
                 all(c in "0123456789abcdef" for c in digest), "benchmark prompt SHA256 is required")
        _require(prompt_sha256 is None or digest == prompt_sha256, "judge benchmark prompt hash mismatch")
        actual_mode = reply.get("evidence_mode")
        _require(actual_mode in BENCHMARK_EVIDENCE_MODES and
                 (evidence_mode is None or actual_mode == evidence_mode), "judge benchmark evidence mode mismatch")
        _require(expected_protocol != SNAPSHOT_REWARD_PROTOCOL or actual_mode in {"snapshot_proposals", "snapshot_receipt_window"},
                 "single-turn benchmark protocol requires proposal-only snapshot evidence")
        input_digest = reply.get("input_sha256")
        _require(isinstance(input_digest, str) and len(input_digest) == 64 and
                 all(c in "0123456789abcdef" for c in input_digest) and
                 (input_sha256 is None or input_digest == input_sha256), "judge benchmark input hash mismatch")
        result = _benchmark_verdict(reply.get("benchmark_result"), kind, expected_protocol)
        scores = ({item["id"]: item for item in result["items"]}
                  if expected_protocol == SNAPSHOT_REWARD_PROTOCOL else result["scores"])
        expected_bits = [scores[name]["score"] for name in dimensions[kind]]
        expected_evidence = [scores[name]["evidence"] for name in dimensions[kind]]
        _require(isinstance(bits, list) and len(bits) == len(dimensions[kind]) and
                 all(type(x) is int and x in (0, 1) for x in bits) and bits == expected_bits,
                 "judge bits must match the official input-specific benchmark dimensions")
        _require(evidence == expected_evidence, "judge evidence differs from official benchmark verdict")
        reward = reply.get("reward")
        _require(type(reward) in (int, float) and math.isfinite(reward) and reward == result["accuracy"],
                 "judge reward must be the mean of the official benchmark scores")
        return {"candidate_id": candidate_id, "checklist_version": checklist_version,
                "protocol": expected_protocol, "source": kind,
                "benchmark_result": result, "prompt_sha256": digest,
                "evidence_mode": actual_mode, "input_sha256": input_digest,
                "bits": expected_bits, "evidence": expected_evidence, "reward": result["accuracy"]}
    _require(input_kind is None and prompt_sha256 is None and evidence_mode is None and input_sha256 is None,
             "legacy score cannot satisfy a benchmark input or prompt contract")
    _require(isinstance(bits, list) and len(bits) == 4 and
             all(type(x) is int and x in (0, 1) for x in bits), "judge bits must be exactly four binary integers")
    _require(isinstance(evidence, list) and len(evidence) == 4 and
             all(isinstance(x, (str, dict)) and bool(x) for x in evidence), "judge evidence must explain all four criteria")
    return {"candidate_id": candidate_id, "checklist_version": checklist_version,
            "bits": list(bits), "evidence": evidence, "reward": sum(bits) / 4.0}


def validate_candidate(candidate: dict, decision: dict, policy_version: str, *,
                       allow_missing_delivery_result: bool = False) -> None:
    _identifier(candidate.get("candidate_id"), "candidate_id")
    index = candidate.get("index")
    _require(type(index) is int and 0 <= index <= 7, "candidate.index must be in 0..7")
    _require(candidate.get("policy_version") == policy_version, "mixed policy versions")
    _require(candidate.get("decision_id") == decision["decision_id"], "candidate decision mismatch")
    _require(candidate.get("prefix_hash") == decision["prefix_hash"], "candidate prefix mismatch")
    _require(type(candidate.get("seed")) is int, "candidate.seed must be recorded")
    sampling = candidate.get("sampling")
    if sampling is not None:
        _require(isinstance(sampling, dict), "candidate.sampling must be an object")
        for name in ("temperature", "top_p", "top_k", "repetition_penalty"):
            _require(name in sampling and type(sampling[name]) in (int, float) and
                     math.isfinite(sampling[name]), f"candidate.sampling.{name} is required and finite")
        _require(sampling["temperature"] > 0 and 0 < sampling["top_p"] <= 1 and
                 type(sampling["top_k"]) is int and sampling["top_k"] >= 0 and
                 sampling["repetition_penalty"] > 0, "invalid sampling distribution parameters")
        _require(candidate.get("sampling_config_hash") == canonical_hash(sampling),
                 "sampling_config_hash must fingerprint the complete recorded sampling config")
    ids, old = candidate.get("token_ids"), candidate.get("old_logprobs")
    _require(isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids), "completion token IDs invalid")
    _require(isinstance(old, list) and len(old) == len(ids) and
             all(type(x) in (int, float) and math.isfinite(x) and x <= 1e-5 for x in old), "old_logprobs invalid")
    reference = candidate.get("reference_logprobs")
    if reference is not None:
        _require(isinstance(reference, list) and len(reference) == len(ids) and
                 all(type(x) in (int, float) and math.isfinite(x) and x <= 1e-5 for x in reference), "reference_logprobs invalid")
    cursor = 0
    action_ids = set()
    for span in candidate.get("spans", []):
        _require(span.get("kind") in ("public", "coordination", "control"), "unknown output span kind")
        start, end = span.get("start"), span.get("end")
        _require(type(start) is int and type(end) is int and start == cursor < end <= len(ids),
                 "spans must partition every native completion token exactly once")
        _require(type(span.get("submitted", False)) is bool, "span.submitted must be boolean")
        if span.get("submitted"):
            _require(index == 0, "counterfactual candidate must not have actual deliveries")
        if span["kind"] == "coordination":
            _identifier(span.get("action_id"), "coordination.action_id")
            _require(span["action_id"] not in action_ids, "duplicate action ID in candidate")
            action_ids.add(span["action_id"])
            if span.get("submitted") and not allow_missing_delivery_result:
                _require("delivery_result" in span, "submitted action requires a delivery result (including failures)")
        cursor = end
    _require(cursor == len(ids), "spans must cover the complete generated token sequence")
    if index > 0:
        for name, count in candidate.get("delivery_counts", {}).items():
            _require(count == 0, f"counterfactual delivery to {name} is forbidden")
    window = candidate.get('local_window')
    if window and window.get('status') == 'complete':
        _require(window['parent_candidate_id'] == candidate['candidate_id'] and
                 window['parent_prefix_hash'] == decision['prefix_hash'], 'local window identity mismatch')
        stages = window['continuations']
        prediction = window['prediction']
        expected = decision['input_event']['source'] == 'user' and prediction['first_output_tool_first']
        _require(len(stages) == int(expected) and prediction['generation_count'] == 1 + int(expected),
                 'single-turn continuation condition/count differs from benchmark')
        _require(prediction['receipt_continuation_performed'] == expected and
                 prediction['backend_execution_performed'] is False, 'invalid local execution scope')
        for stage in stages:
            _require(prefix_fingerprint(stage['prefix']) == stage['prefix_hash'], 'continuation prefix fingerprint mismatch')
            _require(stage['prefix'].get('audio_inputs', []) == decision['prefix'].get('audio_inputs', []),
                     'continuation must reuse exactly the same frozen user audio')
            second = stage['candidate']
            _require(second.get('status') == 'ok' and second.get('sampling_config_hash') == candidate.get('sampling_config_hash'),
                     'continuation incomplete or sampling distribution changed')
            _require(not second.get('local_window') and not second.get('delivered') and
                     not any(s.get('submitted') for s in second['spans']), 'continuation is not a real main-trajectory dispatch')
            validate_candidate(second, {**decision, 'prefix_hash': stage['prefix_hash']}, policy_version)


def validate_batch(batch: dict, *, verify_media: bool = False, max_nodes: int = 4,
                   allow_missing_delivery_result: bool = False,
                   allow_incomplete_local: bool = False) -> None:
    _identifier(batch.get("batch_id"), "batch_id")
    _identifier(batch.get("policy_version"), "policy_version")
    if "schema_version" in batch:
        _require(batch["schema_version"] == SCHEMA_VERSION, "unsupported rollout schema")
    reward_protocol = batch.get("reward_protocol", LEGACY_REWARD_PROTOCOL)
    _require(reward_protocol in (LEGACY_REWARD_PROTOCOL, *OFFICIAL_REWARD_PROTOCOLS),
             "unsupported batch reward protocol")
    group_ids, candidate_keys = set(), set()
    for group in batch.get("groups", []):
        _identifier(group.get("group_id"), "group_id")
        _identifier(group.get("sample_id"), "sample_id")
        _require(group["group_id"] not in group_ids, "duplicate group_id")
        group_ids.add(group["group_id"])
        branch_ids = set()
        for branch in group.get("branches", []):
            _identifier(branch.get("branch_id"), "branch_id")
            _require(branch["branch_id"] not in branch_ids, "duplicate branch_id")
            branch_ids.add(branch["branch_id"])
            last_seq = -1
            decision_ids, input_ids, action_ids = set(), set(), set()
            selected_count = 0
            for decision in branch.get("decisions", []):
                _identifier(decision.get("decision_id"), "decision_id")
                _require(decision["decision_id"] not in decision_ids, "duplicate decision_id")
                decision_ids.add(decision["decision_id"])
                event = decision.get("input_event", {})
                _identifier(event.get("input_id"), "input_event.input_id")
                _require(event["input_id"] not in input_ids, "one delivered input cannot create duplicate decisions")
                input_ids.add(event["input_id"])
                _require(event.get("source") in ("user", "backbrain", "backend", "tool", "harness"), "invalid decision input source")
                seq = event.get("delivery_seq")
                _require(type(seq) is int and seq > last_seq, "decisions must follow strictly increasing actual delivery sequence")
                last_seq = seq
                _require(event.get("triggers_decision", True) is True, "ordinary receipt/log is not a decision boundary")
                _require(prefix_fingerprint(decision.get("prefix", {}), verify_media) == decision.get("prefix_hash"), "prefix fingerprint mismatch")
                selected_count += bool(decision.get("selected"))
                if decision.get("selected"):
                    checklist = decision.get("checklist", {})
                    local_protocol = checklist.get("protocol", LEGACY_REWARD_PROTOCOL)
                    _require((allow_incomplete_local and not checklist) or local_protocol == reward_protocol,
                             "selected decision reward protocol differs from batch; re-score with the new contract")
                    if reward_protocol in OFFICIAL_REWARD_PROTOCOLS and (checklist or not allow_incomplete_local):
                        dimensions = reward_dimensions(reward_protocol)
                        source = checklist.get("source")
                        _require(source in BENCHMARK_DIMENSIONS,
                                 "benchmark checklist requires an actual USER or BACKEND boundary")
                        expected_source = {"user": "USER", "backend": "BACKEND", "backbrain": "BACKEND"}.get(event.get("source"))
                        if is_chitchat(event):expected_source = "CHITCHAT"
                        _require(source == expected_source,
                                 "benchmark checklist source differs from actual delivered input; ACKs are not backend turns")
                        _require(checklist.get("criterion_ids") == list(dimensions[source]),
                                 "benchmark checklist dimensions differ from actual input kind")
                        _require(checklist.get("evidence_mode") in BENCHMARK_EVIDENCE_MODES,
                                 "benchmark checklist requires an explicit evidence mode")
                        _identifier(checklist.get("version"), "benchmark checklist version")
                        _require(checklist.get("prefix_hash") == decision["prefix_hash"],
                                 "benchmark checklist belongs to another native prefix")
                        criteria = checklist.get("criteria")
                        _require(isinstance(criteria, list) and len(criteria) == len(dimensions[source]) and
                                 all(isinstance(item, str) and item.strip() for item in criteria),
                                 "benchmark checklist must contain the input-specific fixed criteria")
                        digest = checklist.get("prompt_sha256")
                        _require(isinstance(digest, str) and len(digest) == 64 and
                                 all(c in "0123456789abcdef" for c in digest),
                                 "benchmark checklist requires a pinned prompt SHA256")
                indices = set()
                for candidate in decision.get("candidates", []):
                    validate_candidate(candidate, decision, batch["policy_version"],
                                       allow_missing_delivery_result=allow_missing_delivery_result)
                    key = (group["group_id"], branch["branch_id"], decision["decision_id"], candidate["candidate_id"])
                    _require(key not in candidate_keys, "duplicate candidate identity")
                    candidate_keys.add(key)
                    _require(candidate["index"] not in indices, "duplicate candidate index (candidate 0 trains once)")
                    indices.add(candidate["index"])
                    if candidate["index"] == 0:
                        for span in candidate["spans"]:
                            if span["kind"] == "coordination" and span.get("submitted"):
                                _require(span["action_id"] not in action_ids, "duplicate submitted action ID in branch")
                                action_ids.add(span["action_id"])
                _require(0 in indices, "each recorded decision requires actual candidate 0")
                _require(decision.get("selected") or indices == {0}, "unselected positions must not consume counterfactual sampling budget")
            _require(selected_count <= max_nodes, f"at most {max_nodes} selected decisions per branch")
        _require(len(branch_ids) <= 4, "at most four actual branches per script group")

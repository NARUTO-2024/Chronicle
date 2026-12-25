"""Two independent population-Z groups, then explicit per-token advantages.

No GRPO reward-to-advantage normalization is allowed after this export. Candidate
zero is emitted once with local and task signals added on its native token spans.
"""
from __future__ import annotations

import math
from .contracts import (BENCHMARK_DIMENSIONS, BENCHMARK_REWARD_PROTOCOL, LEGACY_REWARD_PROTOCOL,
                        OFFICIAL_REWARD_PROTOCOLS, reward_dimensions,
                        ContractError, SCHEMA_VERSION, canonical_hash, parse_judge_reply, validate_batch)


def population_z(values: list[float], epsilon: float = 1e-8) -> list[float]:
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ContractError("epsilon must be positive and finite")
    if not values:
        return []
    if not all(math.isfinite(v) for v in values):
        raise ContractError("normalization input contains nonfinite reward")
    if all(v == values[0] for v in values):
        return [0.0] * len(values)
    mean = math.fsum(values) / len(values)
    std = math.sqrt(math.fsum((x - mean) ** 2 for x in values) / len(values))
    return [(x - mean) / (std + epsilon) for x in values]


def _task_group(group: dict, eta: float, epsilon: float, zero_when_native_identical: bool) -> dict:
    branches = group.get("branches", [])
    result = {"valid": False, "reason": None, "native_outcomes_identical": None,
              "advantages": {}, "rewards": {}, "retained_branch_ids": [],
              "excluded_branches": {}, "task_excluded_branches": {},
              "task_eligible_branch_ids": [], "normalization_size": 0}
    if group.get("local_only") or any(b.get("local_only") for b in branches):
        result["reason"] = "fixed_history_or_local_only_group"
        result["retained_branch_ids"] = [b["branch_id"] for b in branches]
        return result
    if not branches:
        result["reason"] = "no_valid_online_branches"
        return result
    seeds = [b.get("seed") for b in branches]
    if any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(branches):
        result["reason"] = "branch_random_streams_missing_or_not_independent"
        return result
    rewards, outcomes, retained, native_retained = [], [], [], []
    for branch in branches:
        reward = branch.get("task_reward", {})
        reason = None
        if branch.get("status") not in ("complete", "completed", "succeeded", "record_complete"):
            reason = "technical_or_incomplete_branch"
        elif reward.get("native_status", reward.get("status")) not in ("valid", "ok"):
            reason = "native_reward_invalid_or_inapplicable"
        y, e = reward.get("native_y", reward.get("y")), reward.get("e")
        if not reason and (type(y) not in (int, float) or y not in (0, 1)):
            reason = "native_outcome_not_binary"
        if not reason and not reward.get("evidence"):
            reason = "task_reward_evidence_missing"
        if reason:
            result["excluded_branches"][branch["branch_id"]] = reason
            continue
        # A missing experience score invalidates y+eta*e, not an independently
        # valid native task outcome or complete local candidate judgments.
        native_retained.append(branch)
        experience_reason = None
        if type(e) not in (int, float) or not math.isfinite(e) or not 0 <= e <= 1:
            experience_reason = "experience_reward_invalid"
        elif reward.get("experience_status", "valid") not in ("valid", "ok"):
            experience_reason = "experience_reward_unavailable"
        elif reward.get("experience_scope", "user_visible_only") != "user_visible_only":
            experience_reason = "experience_used_private_evidence"
        if experience_reason:
            result["task_excluded_branches"][branch["branch_id"]] = experience_reason
            continue
        retained.append(branch)
        rewards.append(y + eta * e)
        outcomes.append(y)
    count = len(retained)
    result.update(retained_branch_ids=[b["branch_id"] for b in native_retained], normalization_size=count,
                  task_eligible_branch_ids=[b["branch_id"] for b in retained])
    if not count:
        result["reason"] = "no_valid_task_composite_rewards" if native_retained else "no_valid_online_branches"
        return result
    identical = all(x == outcomes[0] for x in outcomes)
    advantages = [0.0] * count if identical and zero_when_native_identical else population_z(rewards, epsilon)
    result.update(valid=count >= 2, reason=None if count >= 2 else "one_valid_branch_task_advantage_zero",
                  native_outcomes_identical=identical,
                  rewards={b["branch_id"]: r for b, r in zip(retained, rewards)},
                  advantages={b["branch_id"]: a for b, a in zip(retained, advantages)})
    return result


def _local_group(decision: dict, epsilon: float) -> dict:
    if not decision.get("selected"):
        return {"valid": False, "reason": "not_selected", "advantages": {}, "rewards": {}}
    candidates = sorted(decision["candidates"], key=lambda c: c["index"])
    result = {"valid": False, "reason": None, "advantages": {}, "rewards": {}}
    if [c["index"] for c in candidates] != list(range(8)):
        result["reason"] = "incomplete_eight_candidate_group"
        return result
    if len({c["seed"] for c in candidates}) != 8:
        result["reason"] = "candidate_random_streams_not_independent"
        return result
    sampling_hashes = {c.get("sampling_config_hash") for c in candidates}
    if len(sampling_hashes) != 1:
        result["reason"] = "candidate_sampling_distributions_differ"
        return result
    checklist = decision.get("checklist", {})
    version, criteria = checklist.get("version"), checklist.get("criteria")
    protocol = checklist.get("protocol", LEGACY_REWARD_PROTOCOL)
    dimensions = len(reward_dimensions(protocol).get(checklist.get("source"), ())) if protocol in OFFICIAL_REWARD_PROTOCOLS else 4
    if not version or not isinstance(criteria, list) or len(criteria) != dimensions:
        result["reason"] = ("shared_benchmark_dimension_contract_missing"
                            if protocol in OFFICIAL_REWARD_PROTOCOLS else "shared_four_item_checklist_missing")
        return result
    rewards = []
    try:
        for candidate in candidates:
            parsed = parse_judge_reply(candidate.get("judge"), candidate_id=candidate["candidate_id"],
                                       checklist_version=version, reward_protocol=protocol,
                                       input_kind=checklist.get("source") if protocol in OFFICIAL_REWARD_PROTOCOLS else None,
                                       prompt_sha256=checklist.get("prompt_sha256") if protocol in OFFICIAL_REWARD_PROTOCOLS else None,
                                       evidence_mode=checklist.get("evidence_mode") if protocol in OFFICIAL_REWARD_PROTOCOLS else None)
            rewards.append(parsed["reward"])
    except ContractError as exc:
        result["reason"] = f"judge_invalid:{exc}"
        return result
    advantages = population_z(rewards, epsilon)
    result.update(valid=True,
                  rewards={c["candidate_id"]: r for c, r in zip(candidates, rewards)},
                  advantages={c["candidate_id"]: a for c, a in zip(candidates, advantages)})
    return result


def export_training_rows(batch: dict, *, eta: float = .05, discount: float = .9,
                         epsilon: float = 1e-8, zero_when_native_identical: bool = False,
                         verify_media: bool = False, mode: str = 'legacy_combined_v1',
                         G_min: int = 3, max_seq_length: int = 40960,
                         mask_explicitly_rejected_task_actions: bool = True,
                         task_coverage: str = 'submitted_coordination_v1') -> dict:
    """Validate a frozen-policy batch and export rows, complete audit, and counts.

    Technically failed branches are excluded; valid survivors normalize together.
    One survivor retains local8 only; zero survivors skip the group. Broken
    provenance, mutated prefixes, overlapping spans and counterfactual side
    effects are hard errors. Zero-signal rows stay in audit but leave the loss
    denominator entirely; trainer must use sum(loss_mask), not sequence count.
    """
    if mode == 'separate_channel_token_mean_v2':
        from .channels import export_channels
        return export_channels(batch, discount=discount, epsilon=epsilon, G_min=G_min,
            max_seq_length=max_seq_length, verify_media=verify_media,
            reject_mask=mask_explicitly_rejected_task_actions, task_coverage=task_coverage)
    if mode != 'legacy_combined_v1':
        raise ValueError('Unknown advantage/loss version: ' + mode)
    if not math.isfinite(eta) or eta < 0 or not math.isfinite(discount) or not 0 < discount <= 1:
        raise ContractError("eta must be nonnegative; discount must be in (0,1]")
    validate_batch(batch, verify_media=verify_media)
    reward_protocol = batch.get("reward_protocol", LEGACY_REWARD_PROTOCOL)
    rows, audit = [], []
    stats = {"groups": 0, "task_groups_valid": 0, "local_groups_valid": 0,
             "local_groups_invalid": 0, "generated_candidates": 0,
             "training_rows": 0, "training_tokens": 0, "zero_signal_candidates": 0,
             "retained_branches": 0, "excluded_branches": 0, "singleton_groups": 0,
             "empty_groups": 0}
    for group in batch.get("groups", []):
        stats["groups"] += 1
        task = _task_group(group, eta, epsilon, zero_when_native_identical)
        stats["task_groups_valid"] += int(task["valid"])
        stats["retained_branches"] += len(task["retained_branch_ids"])
        stats["excluded_branches"] += len(task["excluded_branches"])
        stats["singleton_groups"] += int(task["normalization_size"] == 1)
        stats["empty_groups"] += int(not task["retained_branch_ids"])
        for branch in group.get("branches", []):
            bid = branch["branch_id"]
            retained = bid in task["retained_branch_ids"]
            task_advantage = task["advantages"].get(bid, 0.0)
            submitted = []
            for decision in branch.get("decisions", []):
                original = next(c for c in decision["candidates"] if c["index"] == 0)
                for span in original["spans"]:
                    if span["kind"] == "coordination" and span.get("submitted"):
                        submitted.append((decision["input_event"]["delivery_seq"], span["start"], span))
            # The model output stream, bounded by ordered delivered inputs, is the
            # authoritative causal order. Failed submissions still count.
            submitted.sort(key=lambda item: (item[0], item[1]))
            k_total = len(submitted)
            action_order = {span["action_id"]: i + 1 for i, (_, _, span) in enumerate(submitted)}
            for decision in branch.get("decisions", []):
                local = (_local_group(decision, epsilon) if retained else
                         {"valid": False, "reason": "excluded_branch", "advantages": {}, "rewards": {}})
                if decision.get("selected"):
                    stats["local_groups_valid" if local["valid"] else "local_groups_invalid"] += 1
                for candidate in sorted(decision["candidates"], key=lambda c: c["index"]):
                    stats["generated_candidates"] += 1
                    cid = candidate["candidate_id"]
                    local_advantage = local["advantages"].get(cid, 0.0)
                    token_advantages = [local_advantage] * len(candidate["token_ids"])
                    span_audit = []
                    for span in candidate["spans"]:
                        action_index, exponent, factor, terminal = None, None, 0.0, 0.0
                        if candidate["index"] == 0 and span["kind"] == "coordination" and span.get("submitted"):
                            action_index = action_order[span["action_id"]]
                            exponent = k_total - action_index + 1
                            factor = discount ** exponent
                            terminal = factor * task_advantage
                        for i in range(span["start"], span["end"]):
                            token_advantages[i] += terminal
                        span_audit.append({**span, "action_index": action_index, "actions_total": k_total,
                                           "reverse_action_index": exponent, "discount": factor,
                                           "local_advantage": local_advantage, "task_component": terminal,
                                           "final_advantage": local_advantage + terminal,
                                           "training_tokens": (span["end"] - span["start"]) if local_advantage + terminal != 0 else 0})
                    mask = [int(value != 0.0) for value in token_advantages]
                    identity = {"batch_id": batch["batch_id"], "policy_version": batch["policy_version"],
                                "group_id": group["group_id"], "sample_id": group["sample_id"],
                                "branch_id": bid, "decision_id": decision["decision_id"],
                                "candidate_id": cid, "candidate_index": candidate["index"]}
                    if reward_protocol in OFFICIAL_REWARD_PROTOCOLS:
                        identity["reward_protocol"] = reward_protocol
                    row_id = canonical_hash(identity)
                    detail = {**identity, "id": row_id, "input_event": decision["input_event"],
                              "prefix_hash": decision["prefix_hash"], "selected": bool(decision.get("selected")),
                              "termination": branch.get("termination"), "task_reward": branch.get("task_reward"),
                              "task_group_valid": task["valid"], "task_group_skip_reason": task["reason"],
                              "task_normalization_size": task["normalization_size"],
                              "task_reward_eligible": bid in task["task_eligible_branch_ids"],
                              "task_reward_exclusion_reason": task["task_excluded_branches"].get(bid),
                              "branch_retained": retained,
                              "branch_exclusion_reason": task["excluded_branches"].get(bid),
                              "task_reward_composite": task["rewards"].get(bid), "task_advantage": task_advantage,
                              "native_outcomes_identical": task["native_outcomes_identical"],
                              "local_group_valid": local["valid"], "local_group_skip_reason": local["reason"],
                              "node_reward": local["rewards"].get(cid), "local_advantage": local_advantage,
                              "local_reward_protocol": reward_protocol,
                              "local_reward_dimensions": (list(reward_dimensions(reward_protocol)[decision["checklist"]["source"]])
                                  if reward_protocol in OFFICIAL_REWARD_PROTOCOLS and decision.get("selected") else None),
                              "checklist": decision.get("checklist"), "judge": candidate.get("judge"),
                              "output": candidate.get("output"), "spans": span_audit,
                              "sampling_config_hash": candidate.get("sampling_config_hash"),
                              "sampling": candidate.get("sampling"),
                              "training_tokens": sum(mask), "skip_reason": None if any(mask) else "zero_effective_advantage"}
                    audit.append(detail)
                    if not any(mask):
                        stats["zero_signal_candidates"] += 1
                        continue
                    row = {**identity, "id": row_id, "schema_version": SCHEMA_VERSION,
                           "prefix": decision["prefix"], "prefix_hash": decision["prefix_hash"],
                           "token_ids": candidate["token_ids"], "old_logprobs": candidate["old_logprobs"],
                           "advantages": token_advantages, "loss_mask": mask, "spans": span_audit}
                    if candidate.get("reference_logprobs") is not None:
                        row["reference_logprobs"] = candidate["reference_logprobs"]
                    if candidate.get("sampling_config_hash") is not None:
                        row["sampling_config_hash"] = candidate["sampling_config_hash"]
                    if candidate.get("sampling") is not None:
                        row["sampling"] = candidate["sampling"]
                    rows.append(row)
                    stats["training_tokens"] += sum(mask)
    stats["training_rows"] = len(rows)
    return {"schema_version": SCHEMA_VERSION, "batch_id": batch["batch_id"],
            "reward_protocol": reward_protocol,
            "policy_version": batch["policy_version"], "batch_hash": canonical_hash(batch),
            "config": {"eta": eta, "discount": discount, "epsilon": epsilon,
                       "zero_when_native_identical": zero_when_native_identical,
                       "normalization": "independent_local8_retained_task_n_population_z_once",
                       "loss_denominator": "nonzero_final_advantage_completion_tokens"},
            "rows": rows, "audit": audit, "stats": stats}

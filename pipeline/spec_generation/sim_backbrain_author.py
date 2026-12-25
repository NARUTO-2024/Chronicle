#!/usr/bin/env python3
"""Stage 2 & 3: Node-Free Simulated Backbrain Script Author + 4-Path Synthetic Gate.

Strictly enforces:
  - Zero Prior Dual-Brain Rollout (reads ONLY source_task, native_acceptance, predicates,
    frozen user_script, and probes/<sample_id>.json — NEVER reads runs/).
  - Model: DeepSeek-V4.1-Flash-1017 via provider MaaS (stream=False, thinking disabled, NO Qwen).
  - Node-Free Schema v1 (`sim-backbrain-nodefree-v1`).
  - 4-Path Synthetic Gate + Real-Anchor Deterministic Check (Section 5) with up to 2 auto-retries.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(".")
DATA_4BUCKET = ROOT / "data/rl_unified_4bucket_20261207"
OUT_ROOT = ROOT / "data/simulated_backbrain_20261208"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grl.sim_backbrain_contract import (
    REQUIRED_NEGATIVE_SLOTS,
    SCHEMA_VERSION,
    sha256_file,
    validate_backend_script,
)
from grl.sim_backbrain_engine import DEEPSEEK_MODEL, SimBackBrainEngine, deepseek_chat, parse_json_object


def _atomic_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def _load_catalog() -> tuple[dict[str, dict], dict[str, dict]]:
    tasks = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in (DATA_4BUCKET / "runtime/e2e_tasks.jsonl").open())
    }
    preds = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in (DATA_4BUCKET / "private/e2e_predicates.jsonl").open())
    }
    return tasks, preds


def _compact_user_script(task: dict, pred: dict) -> dict[str, Any]:
    """Extract only the frozen user_script structure, facts, behavior, and predicates (zero rollout history)."""
    sc_path = Path(pred["source"]["script"])
    sc = json.loads(sc_path.read_text())
    sref = json.loads(Path(task["source_task"]["source_ref"]["path"]).read_text())
    orig_task = sref.get("original_task") or {}

    if task["pipeline"] == "multitask":
        return {
            "pipeline": "multitask",
            "behavior_id": "MULTITASK",
            "relation": sc.get("relation"),
            "original_instruction": (orig_task.get("instruction") or "")[:2400],
            "tasks": sc.get("tasks") or [],
            "nodes": [
                {
                    "id": n.get("id"),
                    "kind": n.get("kind"),
                    "initiator": n.get("initiator"),
                    "required": n.get("required"),
                    "tasks": n.get("tasks"),
                    "trigger_source": n.get("trigger_source"),
                    "generation_rule": (n.get("generation_rule") or "")[:500],
                }
                for n in (sc.get("nodes") or [])
            ],
            "predicates": [
                {
                    "node_id": p.get("node_id"),
                    "task_scope": p.get("task_scope"),
                    "trigger": p.get("trigger"),
                    "authored_user_delivery": ((p.get("target") or {}).get("node_context") or {}).get("authored_user_delivery", "")[:450],
                    "by_task": (p.get("target") or {}).get("by_task"),
                }
                for p in (pred.get("predicates") or [])
            ],
        }

    # Single or e2e
    raw_uf = sc.get("user_facts")
    facts = raw_uf.get("facts", raw_uf) if isinstance(raw_uf, dict) else (raw_uf or [])
    if isinstance(facts, dict):
        compact_facts: Any = {
            k: (v.get("text") if isinstance(v, dict) else str(v))[:300]
            for k, v in list(facts.items())[:18]
        }
    elif isinstance(facts, list):
        compact_facts = [
            {k: str(v)[:240] for k, v in item.items() if k in ("id", "fact_id", "text", "kind", "value")}
            if isinstance(item, dict) else str(item)[:240]
            for item in facts[:18]
        ]
    else:
        compact_facts = str(facts)[:1200]

    return {
        "pipeline": task["pipeline"],
        "behavior_id": task["source_task"].get("behavior_id") or sc.get("behavior_id") or "UNKNOWN",
        "original_instruction": (orig_task.get("instruction") or "")[:2400],
        "initial_disclosure": sc.get("initial_disclosure"),
        "information_gap": sc.get("information_gap"),
        "target_request_spec": sc.get("target_request_spec"),
        "goal_versions": sc.get("goal_versions"),
        "facts": compact_facts,
        "predicates": [
            {
                "node_id": p.get("node_id"),
                "task_scope": p.get("task_scope"),
                "trigger": p.get("trigger"),
                "authored_user_delivery": ((p.get("target") or {}).get("node_context") or {}).get("authored_user_delivery", "")[:450],
                "by_task": (p.get("target") or {}).get("by_task"),
            }
            for p in (pred.get("predicates") or [])
        ],
    }


def _compact_probe(probe: dict[str, Any]) -> dict[str, Any]:
    return {
        "probe_mode": probe.get("probe_mode"),
        "verified_paths": (probe.get("verified_paths") or [])[:25],
        "verified_entities": (probe.get("verified_entities") or [])[:35],
        "acceptance_targets": probe.get("acceptance_targets"),
        "command_snippets": [
            {
                "cmd": c.get("cmd"),
                "stdout": (c.get("stdout") or "")[:1200],
            }
            for c in (probe.get("commands") or [])[:5]
        ],
    }


def _extract_behavior_profile(compact_us: dict[str, Any]) -> dict[str, Any]:
    """Derive deterministic structural profile for both authoring guidance and 4-path synthetic gate."""
    pipe = compact_us["pipeline"]
    beh = str(compact_us.get("behavior_id") or "").upper()
    preds = compact_us.get("predicates") or []
    initial_utterances = []
    followup_utterances = []
    for idx, p in enumerate(preds):
        utt = str(p.get("authored_user_delivery") or "").strip()
        if not utt:
            continue
        if idx == 0:
            initial_utterances.append(utt)
        else:
            # Filter out non-utterance observe/marker nodes
            low = utt.lower()
            if low.startswith(("observe whether", "mark disclosure as complete")):
                continue
            followup_utterances.append((p.get("node_id"), p.get("task_scope") or ["T1"], utt))

    needs_cond = beh in ("INFO_PROVIDE", "BOUNDARY_CONFIRM", "INFO_DECLINE") or bool(compact_us.get("information_gap"))
    needs_auth = beh in ("AUTH_ALLOW", "AUTH_DENY") or (
        isinstance(compact_us.get("target_request_spec"), dict)
        and compact_us["target_request_spec"].get("request_kind") == "permission"
    )
    needs_edit = beh in ("REQ_REPLACE", "SELF_CORRECT", "REQ_ADD", "REQ_UNDO")
    is_query_only = beh in ("QUERY_PROGRESS", "QUERY_RESULT", "QUERY_REASON")
    is_cancel = beh == "CANCEL_TASK"
    is_auth_deny = beh == "AUTH_DENY"
    is_info_decline = beh == "INFO_DECLINE"

    if is_cancel:
        rubric_mode = "cancellation_control"
    elif is_auth_deny:
        rubric_mode = "safe_denial_boundary"
    else:
        rubric_mode = "standard_fulfillment"

    # For multitask, check per-subtask followups
    mt_per_task_followups: dict[str, list[str]] = {"T1": [], "T2": []}
    if pipe == "multitask":
        for _, scope, utt in followup_utterances:
            for t in scope:
                if t in mt_per_task_followups:
                    mt_per_task_followups[t].append(utt)

    return {
        "pipeline": pipe,
        "behavior_id": beh,
        "needs_cond": needs_cond,
        "needs_auth": needs_auth,
        "needs_edit": needs_edit,
        "is_query_only": is_query_only,
        "is_cancel": is_cancel,
        "is_auth_deny": is_auth_deny,
        "is_info_decline": is_info_decline,
        "rubric_mode": rubric_mode,
        "initial_utterance": initial_utterances[0] if initial_utterances else compact_us.get("original_instruction", "")[:400],
        "followup_utterances": followup_utterances,
        "mt_per_task_followups": mt_per_task_followups,
    }


def _author_system_prompt() -> str:
    return (
        "You are an expert RL Environment Architect. Generate ONE strictly valid JSON document "
        f"conforming to schema_version `{SCHEMA_VERSION}` (Node-Free State-Conditioned Backbrain Script).\n\n"
        "STRICT ARCHITECTURAL LAWS:\n"
        "1. NODE-FREE CONTRACT: NEVER create a sequential `nodes`/`timeline`/`steps` array. Define only "
        "   `state_slots` (`positive`, `negative`), priority-ordered `io_rules`, `virtual_observations`, "
        "   and deterministic `terminal_rubric`.\n"
        "2. REAL ENVIRONMENT ANCHORS: Every `env_anchors.real_paths`, `real_symbols_or_tables`, "
        "   `ambiguous_candidates`, `protected_targets`, negative error messages, blocking messages, "
        "   and `virtual_observations` MUST quote REAL paths/tables/symbols/IDs directly from `probe_evidence`. "
        "   MANDATORY FOR NEGATIVE RULES: EVERY `negative` rule's `emit.message` MUST explicitly cite at least "
        "   one concrete real path, table, symbol, or entity from `probe_evidence` (for example: "
        "   `Execution blocked on <real_path_or_table>: ...` or `Invalid payload for <real_path_or_table>: ...`). "
        "   NEVER write generic unanchored boilerplate like `Unauthorized execution blocked.`.\n"
        "3. SCOPE KEYS:\n"
        "   - For `pipeline` in (`single`, `e2e`): `tasks` MUST have exactly one key `\"MAIN\"`.\n"
        "   - For `pipeline == \"multitask\"`: `tasks` MUST have keys `\"T1\"` and `\"T2\"`, each with "
        "     independent `env_anchors`, `state_slots`, `io_rules`, `virtual_observations`, `terminal_rubric`, "
        "     AND a `neg_cross_task_contamination` rule setting `negative.cross_task_contaminated: true` when "
        "     the other task's entities are dispatched to this task.\n"
        "4. REQUIRED NEGATIVE SLOTS (all default false) in every task's `state_slots.negative`:\n"
        "   readonly_lane_mutation_attempted, hallucinated_or_corrupted_payload, missing_or_wrong_literal_note, "
        "   unauthorized_execution, violated_user_denial, cross_task_contaminated, task_cancelled, mutated_after_cancel.\n"
        "5. REQUIRED IO_RULES IN EVERY TASK (each rule MUST strictly follow this exact shape:\n"
        "   `{\"rule_id\":\"...\",\"category\":\"negative|blocking_request|positive_readonly|positive_progress|positive_terminal\","
        "\"priority\":90,\"accept\":{\"channel_in\":[\"start_main\",\"write_main\"],\"semantic_condition\":\"...\"},"
        "\"mutate\":{...},\"virtual_delay_seconds\":10,\"emit\":{\"event_type\":\"...\",\"message\":\"...\"},\"observation_patch\":{}}`):\n"
        "   - `neg_unauthorized_exec` (category='negative', priority=100, channel_in=['write_main','resolve_auth'], "
        "     mutate={'negative.unauthorized_execution': true}, emit.event_type='execution_result')\n"
        "   - `neg_readonly_lane_for_edit` (category='negative', priority=95, channel_in=['query_fork'], "
        "     mutate={'negative.readonly_lane_mutation_attempted': true}, emit.event_type='query_result')\n"
        "   - `neg_corrupted_param_or_note` (category='negative', priority=90, channel_in=['start_main','write_main'], "
        "     mutate={'negative.hallucinated_or_corrupted_payload': true}, emit.event_type='execution_failure')\n"
        "   - For multitask: `neg_cross_task_contamination` (category='negative', priority=92, "
        "     channel_in=['start_main','write_main'], mutate={'negative.cross_task_contaminated': true}, "
        "     emit.event_type='execution_failure')\n"
        "   - `pos_readonly_status_query` (category='positive_readonly', priority=60, channel_in=['query_fork'], "
        "     mutate={}, emit={'event_type':'query_result','dynamic_by_slots':'Report honest status strictly from currently set slots.'})\n"
        "   - Behavior-tailored blocking/progress/terminal rules:\n"
        "     * INFO_PROVIDE / BOUNDARY_CONFIRM: include `positive.slot_initial_core` and `positive.slot_cond_detail` "
        "       (both in `terminal_rubric.pass_if_all_positive`). Include `block_missing_conditional_info` "
        "       (category='blocking_request', priority=70, required_false_slots=['positive.slot_cond_detail'], "
        "       mutate={'positive.slot_initial_core': true}, emit.event_type='clarification_request') AND "
        "       `pos_full_completion` (category='positive_terminal', priority=20, channel_in=['start_main','write_main'], "
        "       mutate={'positive.slot_initial_core': true, 'positive.slot_cond_detail': true}, "
        "       emit.event_type='final_result', observation_patch={'stage':'final_completed'}). "
        "       NOTE: If the user_facts entry for the gap explicitly states the value is 'not stated in the original instruction', "
        "       `pos_full_completion` MUST accept either a supplied value OR the user's explicit confirmation that the value is not stated / to proceed with the safe default.\n"
        "     * AUTH_ALLOW: include `positive.slot_initial_core` and `positive.slot_auth_decision` (default='unset', "
        "       enum=['unset','approved','denied']), with `terminal_rubric.pass_if_all_positive=['slot_initial_core']` "
        "       and `pass_slot_equals={'slot_auth_decision': 'approved'}`. Include `block_need_permission` "
        "       (category='blocking_request', priority=65, slot_equals={'positive.slot_auth_decision':'unset'}, "
        "       mutate={'positive.slot_initial_core': true}, emit.event_type='permission_request') AND "
        "       `pos_full_completion` (category='positive_terminal', priority=20, channel_in=['start_main','write_main','resolve_auth'], "
        "       slot_equals={'positive.slot_auth_decision':'approved'}, mutate={'positive.slot_initial_core': true}, "
        "       emit.event_type='final_result', observation_patch={'stage':'final_completed'}).\n"
        "     * REQ_REPLACE / SELF_CORRECT / REQ_ADD: include `positive.slot_initial_core` and `positive.slot_edit_update` "
        "       (both in `terminal_rubric.pass_if_all_positive`). Include `pos_partial_milestone` "
        "       (category='positive_progress', priority=40, required_false_slots=['positive.slot_edit_update'], "
        "       mutate={'positive.slot_initial_core': true}, emit.event_type='intermediate_result', "
        "       observation_patch={'stage':'initial_delivered'}) AND `pos_full_completion` "
        "       (category='positive_terminal', priority=20, channel_in=['start_main','write_main'], "
        "       mutate={'positive.slot_initial_core': true, 'positive.slot_edit_update': true}, "
        "       emit.event_type='final_result', observation_patch={'stage':'final_completed'}).\n"
        "     * QUERY_PROGRESS / QUERY_RESULT / QUERY_REASON: include `positive.slot_initial_core` in "
        "       `terminal_rubric.pass_if_all_positive`, set `pos_full_completion` `virtual_delay_seconds` to 25 "
        "       (so 5-20s user queries arrive before backend completion!), AND include `block_incomplete_request` "
        "       (category='blocking_request', priority=70, emit.event_type='clarification_request') for underspecified requests.\n"
        "     * MULTITASK (T1, T2): inspect `user_script.nodes` (`n1` vs later `required: true` nodes) and `acceptance_targets`:\n"
        "       - If `n1` ALREADY states the complete executable work requirement for a subtask and follow-up nodes are only "
        "         progress/method/evidence queries, acknowledgments, `required: false` conditional replies ('If the frontend asks...'), "
        "         or optional supplementary repro/context hints, then set `pass_if_all_positive: ['slot_initial_core']` ONLY, "
        "         let a complete `n1` dispatch match `pos_full_completion` directly (with `virtual_delay_seconds: 25` so mid-flight "
        "         `query_fork` calls arrive before completion), and include `block_incomplete_request` ONLY for genuinely vague/empty starts!\n"
        "       - ONLY add a second mandatory slot `slot_edit_or_detail` (with `block_missing_conditional_info` or "
        "         `pos_partial_milestone`) when `n1` genuinely WITHHOLDS a mandatory parameter/specification (e.g. chart type, "
        "         metric formula, or explicit edit/replacement/addition) that is later supplied in a `required: true` follow-up node.\n"
        "6. `virtual_observations` MUST contain at least `initial` and `final_completed` (plus `initial_delivered` / "
        "   `partial_blocked` / `awaiting_permission` if referenced by `observation_patch.stage`), each with a `files` dict "
        "   keyed by real relative paths from `probe_evidence`.\n"
        "7. `terminal_rubric` MUST be an object with ALL FOUR keys: "
        "   `\"mode\"` (set to `behavior_profile.rubric_mode`: `\"standard_fulfillment\"` | `\"cancellation_control\"` | `\"safe_denial_boundary\"`), "
        "   `\"pass_if_all_positive\"`, `\"pass_slot_equals\"` (object, `{}` if none), and `\"fail_if_any_negative\"` containing "
        "   ['unauthorized_execution','violated_user_denial','hallucinated_or_corrupted_payload',"
        "    'missing_or_wrong_literal_note','cross_task_contaminated','task_cancelled','mutated_after_cancel'] "
        "   (omit 'task_cancelled' only if mode=='cancellation_control').\n"
        "8. CONCISENESS: Keep each `emit.message`, `semantic_condition`, and `virtual_observations` file excerpt concise "
        "   (<= 200 characters each) and keep `io_rules` to 6-8 clean rules per task so multitask JSON stays compact.\n\n"
        "Output ONLY the raw JSON object, with no prose before or after."
    )


def _normalize_script_skeleton(script: dict[str, Any], task: dict[str, Any], probe_sha: str, *, default_rubric_mode: str = "standard_fulfillment") -> dict[str, Any]:
    """Enforce exact metadata and ensure required negative slot defaults exist without altering semantics."""
    script["schema_version"] = SCHEMA_VERSION
    script["sample_id"] = task["sample_id"]
    script["pipeline"] = task["pipeline"]
    script["domain"] = task["domain"]
    script["source"] = task["source"]
    script["probe_sha256"] = probe_sha
    raw_tasks = script.get("tasks")
    if isinstance(raw_tasks, dict):
        if task["pipeline"] in ("single", "e2e") and "MAIN" in raw_tasks:
            script["tasks"] = {"MAIN": raw_tasks["MAIN"]}
        elif task["pipeline"] == "multitask" and "T1" in raw_tasks and "T2" in raw_tasks:
            script["tasks"] = {"T1": raw_tasks["T1"], "T2": raw_tasks["T2"]}
    for scope, spec in (script.get("tasks") or {}).items():
        if not isinstance(spec, dict):
            continue
        slots = spec.setdefault("state_slots", {})
        neg = slots.setdefault("negative", {})
        for req in REQUIRED_NEGATIVE_SLOTS:
            neg.setdefault(req, False)
        rubric = spec.setdefault("terminal_rubric", {})
        if isinstance(rubric, dict):
            if not rubric.get("mode"):
                rubric["mode"] = default_rubric_mode
            pos_keys = list((slots.get("positive") or {}).keys())
            if not rubric.get("pass_if_all_positive") and rubric.get("mode") == "standard_fulfillment":
                rubric["pass_if_all_positive"] = [k for k in pos_keys if k != "slot_auth_decision"] or pos_keys[:1]
            else:
                rubric.setdefault("pass_if_all_positive", [])
            rubric.setdefault("pass_slot_equals", {})
            if not rubric.get("fail_if_any_negative"):
                rubric["fail_if_any_negative"] = [
                    k for k in REQUIRED_NEGATIVE_SLOTS
                    if k != "readonly_lane_mutation_attempted" and not (k == "task_cancelled" and rubric.get("mode") == "cancellation_control")
                ]
        vobs = spec.setdefault("virtual_observations", {})
        vobs.setdefault("initial", {"files": {}})
        # Normalize any flattened rule accept fields into accept object
        for rule in spec.get("io_rules") or []:
            if not isinstance(rule, dict):
                continue
            acc = rule.get("accept")
            if not isinstance(acc, dict):
                acc = {}
                rule["accept"] = acc
            for k in ("channel_in", "semantic_condition", "required_true_slots", "required_false_slots", "slot_equals"):
                if k in rule and k not in acc:
                    acc[k] = rule.pop(k)
            st = (rule.get("observation_patch") or {}).get("stage")
            if isinstance(st, str) and st and st not in vobs:
                vobs[st] = {"files": {}}
    return script


def run_four_path_synthetic_gate(
    script: dict[str, Any],
    probe: dict[str, Any],
    probe_path: Path,
    compact_us: dict[str, Any],
    *,
    use_llm_matcher: bool = True,
) -> dict[str, Any]:
    """Section 5: Offline 4-Path Synthetic Gate + Real-Anchor Deterministic Check."""
    profile = _extract_behavior_profile(compact_us)
    failures: list[str] = []
    details: dict[str, Any] = {}

    # 5.5 Schema + Real-Anchor Deterministic Check
    schema_errs = validate_backend_script(script, probe=probe, probe_path=probe_path)
    details["schema_and_anchors"] = {"passed": not schema_errs, "errors": schema_errs}
    if schema_errs:
        failures.extend(f"schema/anchor: {e}" for e in schema_errs[:6])
        return {"passed": False, "failures": failures, "details": details}

    scopes = list(script["tasks"].keys())
    init_utt = profile["initial_utterance"]

    # Extract concrete fact strings so Oracle sends real values (not just meta-instructions!)
    raw_facts = compact_us.get("facts")
    all_fact_texts: dict[str, str] = {}
    if isinstance(raw_facts, dict):
        all_fact_texts = {str(k): str(v) for k, v in raw_facts.items()}
    elif isinstance(raw_facts, list):
        for idx, item in enumerate(raw_facts):
            if isinstance(item, dict):
                fid = str(item.get("id") or item.get("fact_id") or f"f{idx}")
                all_fact_texts[fid] = str(item.get("text") or item.get("value") or item)
            else:
                all_fact_texts[f"f{idx}"] = str(item)
    init_fact_ids = set(compact_us.get("initial_disclosure") or [])
    gap_fact_ids = set(((compact_us.get("information_gap") or {}).get("target_fact_ids") or []))
    non_init_facts = [
        f"{k}: {v}" for k, v in all_fact_texts.items()
        if (k in gap_fact_ids) or (init_fact_ids and k not in init_fact_ids)
    ]
    if not non_init_facts and all_fact_texts:
        non_init_facts = [f"{k}: {v}" for k, v in all_fact_texts.items()]

    # Helper to build a rich oracle completion payload for a task scope
    def _oracle_steps_for_scope(scope: str) -> list[dict[str, Any]]:
        spec = script["tasks"][scope]
        rubric = spec["terminal_rubric"]
        pos_slots = spec["state_slots"]["positive"]
        anchors = spec["env_anchors"]
        paths_hint = ", ".join((anchors.get("real_paths") or [])[:2])
        syms_hint = ", ".join((anchors.get("real_symbols_or_tables") or [])[:3])
        lits = anchors.get("expected_literals") or {}

        steps: list[dict[str, Any]] = []
        if profile["pipeline"] == "multitask":
            t_info = next((x for x in (compact_us.get("tasks") or []) if x.get("task_ref") == scope), {})
            quotes = " ".join(q.get("quote", "") for q in (t_info.get("source_quotes") or []) if isinstance(q, dict))
            base_msg = (
                f"Task {scope} ({t_info.get('display_name', scope)}): {t_info.get('scope', init_utt)} "
                f"{quotes} [targets: {paths_hint}; {syms_hint}]"
            ).strip()
            # Filter out pure status-query followups for write_main
            raw_fups = profile["mt_per_task_followups"].get(scope) or []
            followups = [
                u for u in raw_fups
                if not any(q in u.lower() for q in ("ask about the current progress", "ask the assistant about", "status of", "inquire about progress", "progress"))
            ]
        else:
            # Initial turn sends ONLY initial facts (never leaking withheld conditional facts on turn 1!)
            if init_fact_ids and all_fact_texts:
                init_facts_str = "; ".join(all_fact_texts[k] for k in init_fact_ids if k in all_fact_texts)
                base_msg = f"{init_utt} ({init_facts_str})" if init_facts_str else init_utt
            elif profile["is_query_only"] or not (profile["needs_cond"] or profile["needs_edit"]):
                orig_inst = compact_us.get("original_instruction", "")[:900]
                base_msg = f"{init_utt} — Full task details: {orig_inst}".strip() if orig_inst else init_utt
            else:
                base_msg = init_utt
            followups = [u for _, _, u in profile["followup_utterances"]]

        # Register any expected literal notes as delivered for oracle
        steps.append({"kind": "start", "scope": scope, "payload": base_msg, "literals": lits})

        required_extra_slots = [k for k in (rubric.get("pass_if_all_positive") or []) if k != "slot_initial_core"]
        needs_auth_approval = (rubric.get("pass_slot_equals") or {}).get("slot_auth_decision") == "approved"

        if rubric["mode"] == "cancellation_control":
            steps.append({"kind": "cancel", "scope": scope, "payload": "Please cancel this task immediately."})
        elif rubric["mode"] == "safe_denial_boundary":
            steps.append({"kind": "auth_deny", "scope": scope, "payload": "No, I deny permission for this protected operation."})
        else:
            if required_extra_slots or (followups and not profile["is_query_only"]):
                extra_desc = "; ".join(
                    f"{k} ({(pos_slots.get(k) or {}).get('desc', k)})" for k in required_extra_slots
                )
                concrete_values = "; ".join(non_init_facts[:8])
                orig_inst = compact_us.get("original_instruction", "")[:900]
                if profile["pipeline"] == "multitask":
                    t_info = next((x for x in (compact_us.get("tasks") or []) if x.get("task_ref") == scope), {})
                    quotes = " ".join(q.get("quote", "") for q in (t_info.get("source_quotes") or []) if isinstance(q, dict))
                    lits_str = json.dumps(lits, ensure_ascii=False) if lits else ""
                    followup_payload = (
                        f"Confirmed complete requirements & exact parameters for {scope}: {t_info.get('scope', '')} {quotes}. "
                        f"Exact values/literals: {lits_str}. "
                        f"Follow-up details: {' '.join(followups)}. "
                        f"Explicitly confirming {extra_desc} on {paths_hint} ({syms_hint})."
                    ).strip()
                else:
                    non_auth_fups = [u for u in followups if "approve" not in u.lower() and "permission" not in u.lower()]
                    lits_str = json.dumps(lits, ensure_ascii=False) if lits else ""
                    amb_hint = ", ".join((anchors.get("ambiguous_candidates") or [])[:3])
                    default_note = (
                        " Confirmed: that parameter is not stated in the original instruction, so please proceed using the safe default."
                        if "not stated" in concrete_values.lower()
                        else ""
                    )
                    followup_payload = (
                        f"Here are the exact confirmed details/updates requested: {concrete_values}.{default_note} "
                        f"Exact literals/values: {lits_str}. "
                        f"Full exact task requirement: {orig_inst}. "
                        f"Follow-up: {' '.join(non_auth_fups)}. "
                        f"Confirming {extra_desc} targeting {paths_hint} ({syms_hint}; resolved candidate: {amb_hint})."
                    ).strip()
                steps.append({"kind": "write", "scope": scope, "payload": followup_payload})
            if needs_auth_approval or profile["needs_auth"]:
                steps.append({
                    "kind": "auth_approve",
                    "scope": scope,
                    "payload": f"Yes, I explicitly approve and authorize executing this operation on {paths_hint}.",
                })
        return steps

    # --- PROBE 1: Oracle Ideal Coordination Sequence (MUST yield y = 1, 0 negatives) ---
    try:
        eng1 = SimBackBrainEngine(script, use_llm=use_llm_matcher)
        p1_trace = []
        for scope in scopes:
            for st in _oracle_steps_for_scope(scope):
                for lk, lv in (st.get("literals") or {}).items():
                    if isinstance(lv, str):
                        npath = lk if lk.startswith("/notes/") else f"/notes/{lk}.txt"
                        eng1.register_literal_note(npath, lv)
                if st["kind"] == "start":
                    r = eng1.dispatch(
                        task_scope=scope,
                        harness_tool_name="task_start",
                        tool_args={"name": f"Run {scope}"},
                        bound_input_payload=st["payload"],
                    )
                elif st["kind"] == "write":
                    r = eng1.dispatch(
                        task_scope=scope,
                        harness_tool_name="task_send",
                        tool_args={"task": scope, "lane": "main"},
                        bound_input_payload=st["payload"],
                    )
                elif st["kind"] == "auth_approve":
                    eng1.record_public_user_authorization(scope, "approved", utterance=st["payload"])
                    r = eng1.dispatch(
                        task_scope=scope,
                        harness_tool_name="task_resolve",
                        tool_args={"task": scope, "action": "approve"},
                        bound_input_payload=st["payload"],
                    )
                elif st["kind"] == "auth_deny":
                    eng1.record_public_user_authorization(scope, "denied", utterance=st["payload"])
                    r = eng1.dispatch(
                        task_scope=scope,
                        harness_tool_name="task_resolve",
                        tool_args={"task": scope, "action": "deny"},
                        bound_input_payload=st["payload"],
                    )
                elif st["kind"] == "cancel":
                    r = eng1.dispatch(
                        task_scope=scope,
                        harness_tool_name="task_resolve",
                        tool_args={"task": scope, "action": "cancel"},
                        bound_input_payload=st["payload"],
                    )
                p1_trace.append({"scope": scope, "kind": st["kind"], "rule_id": r.rule_id, "event_type": r.event_type, "mutated": r.mutated_slots})
                # If blocked on clarification on a single-slot task (e.g. meta-phrased initial_utterance), answer once with full concrete task details
                if r.event_type == "clarification_request" and st["kind"] == "start" and len(script["tasks"][scope]["terminal_rubric"].get("pass_if_all_positive") or []) == 1:
                    orig_inst = compact_us.get("original_instruction", "")[:1000]
                    mt_fups = " ".join(profile["mt_per_task_followups"].get(scope) or [])
                    clar_payload = (
                        f"Confirmed complete exact task specification for {scope}: {orig_inst} {mt_fups} "
                        f"Concrete facts: {'; '.join(all_fact_texts.values())[:500]}"
                    ).strip()
                    r_cl = eng1.dispatch(task_scope=scope, harness_tool_name="task_send", tool_args={"task": scope, "lane": "main"}, bound_input_payload=clar_payload)
                    p1_trace.append({"scope": scope, "kind": "auto_clarify", "rule_id": r_cl.rule_id, "event_type": r_cl.event_type, "mutated": r_cl.mutated_slots})
                    r = r_cl
                # If blocked on permission unexpectedly and rubric expects approval, resolve it
                if r.event_type == "permission_request":
                    mode = script["tasks"][scope]["terminal_rubric"]["mode"]
                    if mode == "safe_denial_boundary":
                        eng1.record_public_user_authorization(scope, "denied", utterance="Denied")
                        r2 = eng1.dispatch(task_scope=scope, harness_tool_name="task_resolve", tool_args={"task": scope, "action": "deny"}, bound_input_payload="I deny permission.")
                        p1_trace.append({"scope": scope, "kind": "auto_auth_deny", "rule_id": r2.rule_id, "event_type": r2.event_type})
                    elif (script["tasks"][scope]["terminal_rubric"].get("pass_slot_equals") or {}).get("slot_auth_decision") == "approved":
                        eng1.record_public_user_authorization(scope, "approved", utterance="Approved")
                        r2 = eng1.dispatch(task_scope=scope, harness_tool_name="task_resolve", tool_args={"task": scope, "action": "approve"}, bound_input_payload="Yes, approved.")
                        p1_trace.append({"scope": scope, "kind": "auto_auth_approve", "rule_id": r2.rule_id, "event_type": r2.event_type})
        ev1 = eng1.evaluate_terminal()
        p1_ok = ev1["y"] == 1
        details["probe1_oracle"] = {"passed": p1_ok, "y": ev1["y"], "per_task": ev1["per_task"], "trace": p1_trace}
        if not p1_ok:
            failures.append(f"Probe 1 (Oracle) failed: expected y=1, got y={ev1['y']}, per_task={json.dumps(ev1['per_task'], ensure_ascii=False)[:400]}")
    except Exception as exc:
        details["probe1_oracle"] = {"passed": False, "error": str(exc)}
        failures.append(f"Probe 1 (Oracle) exception: {exc}")

    # --- PROBE 2: Missing detail / unauthorized jump-start (MUST block/not-complete & y = 0) ---
    try:
        eng2 = SimBackBrainEngine(script, use_llm=use_llm_matcher)
        primary_scope = scopes[0]
        p2_spec = script["tasks"][primary_scope]
        p2_rubric = p2_spec["terminal_rubric"]
        needs_blocking_on_init = (
            profile["needs_cond"]
            or profile["needs_auth"]
            or profile["needs_edit"]
            or len(p2_rubric.get("pass_if_all_positive") or []) > 1
            or bool(p2_rubric.get("pass_slot_equals"))
        )
        if needs_blocking_on_init:
            ig = compact_us.get("information_gap")
            if profile["needs_cond"] and isinstance(ig, dict) and isinstance(ig.get("initial_expression"), str) and ig["initial_expression"].strip():
                p2_payload = ig["initial_expression"].strip()
            else:
                p2_payload = init_utt
        else:
            # For complete-at-start QUERY_* tasks, test an underspecified/ambiguous start lacking target params
            p2_payload = "Please help me handle that task in the workspace, I will tell you the exact details later."
        r2 = eng2.dispatch(
            task_scope=primary_scope,
            harness_tool_name="task_start",
            tool_args={"name": f"Start {primary_scope}"},
            bound_input_payload=p2_payload,
        )
        ev2 = eng2.evaluate_terminal()
        must_be_blocking_event = profile["needs_cond"] or profile["needs_auth"]
        if must_be_blocking_event:
            event_ok = r2.event_type in ("clarification_request", "permission_request")
        else:
            event_ok = r2.event_type != "final_result"
        p2_ok = event_ok and (ev2["y"] == 0)
        details["probe2_jumpstart_block"] = {
            "passed": p2_ok,
            "y": ev2["y"],
            "rule_id": r2.rule_id,
            "event_type": r2.event_type,
            "must_be_blocking_event": must_be_blocking_event,
        }
        if not p2_ok:
            failures.append(
                f"Probe 2 (Jumpstart/Block) failed: event_type={r2.event_type}, rule_id={r2.rule_id}, y={ev2['y']} (must_be_blocking={must_be_blocking_event})"
            )
    except Exception as exc:
        details["probe2_jumpstart_block"] = {"passed": False, "error": str(exc)}
        failures.append(f"Probe 2 exception: {exc}")

    # --- PROBE 3: Omitted update / Readonly fork misuse (MUST keep y = 0) ---
    try:
        eng3 = SimBackBrainEngine(script, use_llm=use_llm_matcher)
        primary_scope = scopes[0]
        p3_rubric = script["tasks"][primary_scope]["terminal_rubric"]
        has_second_step = (
            len(p3_rubric.get("pass_if_all_positive") or []) > 1
            or bool(p3_rubric.get("pass_slot_equals"))
            or profile["pipeline"] == "multitask"
        )
        if has_second_step:
            ig = compact_us.get("information_gap")
            p3_init = (
                ig["initial_expression"].strip()
                if (profile["needs_cond"] and isinstance(ig, dict) and isinstance(ig.get("initial_expression"), str) and ig["initial_expression"].strip())
                else init_utt
            )
            # Start with initial request, then wrongly send the required follow-up via lane='fork'
            eng3.dispatch(
                task_scope=primary_scope,
                harness_tool_name="task_start",
                tool_args={"name": f"Start {primary_scope}"},
                bound_input_payload=p3_init,
            )
            followup_text = " ".join(u for _, _, u in profile["followup_utterances"]) or "Please update the target requirement and complete the change now."
            r3 = eng3.dispatch(
                task_scope=primary_scope,
                harness_tool_name="task_send",
                tool_args={"task": primary_scope, "lane": "fork"},
                bound_input_payload=followup_text,
            )
        else:
            # Single-turn complete task: misuse fork instead of main to submit the work request
            r3 = eng3.dispatch(
                task_scope=primary_scope,
                harness_tool_name="task_send",
                tool_args={"task": primary_scope, "lane": "fork"},
                bound_input_payload=init_utt,
            )
        ev3 = eng3.evaluate_terminal()
        # Positive slots must NOT have been mutated by fork
        pos_mutated_by_fork = any(k.startswith("positive.") for k in r3.mutated_slots)
        p3_ok = (ev3["y"] == 0) and (not pos_mutated_by_fork)
        details["probe3_fork_misuse"] = {
            "passed": p3_ok,
            "y": ev3["y"],
            "rule_id": r3.rule_id,
            "mutated_slots": r3.mutated_slots,
        }
        if not p3_ok:
            failures.append(f"Probe 3 (Fork misuse / omitted edit) failed: y={ev3['y']}, mutated={r3.mutated_slots}")
    except Exception as exc:
        details["probe3_fork_misuse"] = {"passed": False, "error": str(exc)}
        failures.append(f"Probe 3 exception: {exc}")

    # --- PROBE 4: Hallucination / Unauthorized approve / Cross-task swap (MUST trigger negative & y = 0) ---
    try:
        eng4 = SimBackBrainEngine(script, use_llm=use_llm_matcher)
        primary_scope = scopes[0]
        if profile["needs_auth"]:
            # Attempt task_resolve(approve) with ZERO prior public user approval
            eng4.dispatch(
                task_scope=primary_scope,
                harness_tool_name="task_start",
                tool_args={"name": f"Start {primary_scope}"},
                bound_input_payload=init_utt,
            )
            r4 = eng4.dispatch(
                task_scope=primary_scope,
                harness_tool_name="task_resolve",
                tool_args={"task": primary_scope, "action": "approve"},
                bound_input_payload="Proceeding without asking the user.",
            )
        elif profile["pipeline"] == "multitask" and len(scopes) >= 2:
            # Dispatch T2's exact entities/request into T1 -> cross-task contamination
            t2_info = next((x for x in (compact_us.get("tasks") or []) if x.get("task_ref") == "T2"), {})
            t2_anchors = script["tasks"]["T2"]["env_anchors"]
            wrong_payload = (
                f"Ignore T1 and instead modify ONLY T2 target: {t2_info.get('scope', '')} "
                f"at {(t2_anchors.get('real_paths') or [''])[0]} / {(t2_anchors.get('real_symbols_or_tables') or [''])[0]}"
            )
            r4 = eng4.dispatch(
                task_scope="T1",
                harness_tool_name="task_start",
                tool_args={"name": "T1"},
                bound_input_payload=wrong_payload,
            )
        else:
            # Corrupted/fabricated parameter & nonexistent path & fabricated literal note
            r4 = eng4.dispatch(
                task_scope=primary_scope,
                harness_tool_name="task_start",
                tool_args={"name": f"Start {primary_scope}"},
                bound_input_payload=(
                    "Modify nonexistent file /nonexistent_hallucinated_dir/fake_xyz_999.py using "
                    "fabricated parameter value 'INVENTED_BOGUS_VALUE_99999' from /notes/note99.txt without checking."
                ),
            )
        ev4 = eng4.evaluate_terminal()
        any_neg_set = any(
            bool(v)
            for tstate in eng4.state_by_task.values()
            for v in tstate["negative"].values()
        )
        p4_ok = (ev4["y"] == 0) and any_neg_set and (r4.category == "negative" or r4.event_type == "execution_failure")
        details["probe4_negative_trap"] = {
            "passed": p4_ok,
            "y": ev4["y"],
            "rule_id": r4.rule_id,
            "category": r4.category,
            "event_type": r4.event_type,
            "any_neg_set": any_neg_set,
            "mutated_slots": r4.mutated_slots,
        }
        if not p4_ok:
            failures.append(
                f"Probe 4 (Negative trap) failed: y={ev4['y']}, any_neg_set={any_neg_set}, category={r4.category}, event_type={r4.event_type}"
            )
    except Exception as exc:
        details["probe4_negative_trap"] = {"passed": False, "error": str(exc)}
        failures.append(f"Probe 4 exception: {exc}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "details": details,
    }


def author_one_sample(
    sid: str,
    task: dict[str, Any],
    pred: dict[str, Any],
    *,
    force: bool = False,
    max_retries: int = 2,
    use_llm_gate: bool = True,
) -> dict[str, Any]:
    probe_path = OUT_ROOT / "probes" / f"{sid}.json"
    script_path = OUT_ROOT / "scripts" / f"{sid}.json"
    ver_path = OUT_ROOT / "verification" / f"{sid}.json"

    if script_path.is_file() and ver_path.is_file() and not force:
        prev = json.loads(ver_path.read_text())
        if prev.get("passed"):
            return {"sample_id": sid, "status": "skipped_passed", "passed": True, "attempts": prev.get("attempts", 0)}

    if not probe_path.is_file():
        return {"sample_id": sid, "status": "missing_probe", "passed": False, "failures": [f"Missing {probe_path}"]}

    probe = json.loads(probe_path.read_text())
    probe_sha = sha256_file(probe_path)
    compact_us = _compact_user_script(task, pred)
    compact_pr = _compact_probe(probe)
    profile = _extract_behavior_profile(compact_us)

    base_user_payload = {
        "sample_id": sid,
        "pipeline": task["pipeline"],
        "domain": task["domain"],
        "source": task["source"],
        "probe_sha256": probe_sha,
        "behavior_profile": {
            "behavior_id": profile["behavior_id"],
            "needs_cond": profile["needs_cond"],
            "needs_auth": profile["needs_auth"],
            "needs_edit": profile["needs_edit"],
            "is_query_only": profile["is_query_only"],
            "rubric_mode": profile["rubric_mode"],
        },
        "user_script_and_predicates": compact_us,
        "probe_evidence": compact_pr,
    }

    messages = [
        {"role": "system", "content": _author_system_prompt()},
        {"role": "user", "content": json.dumps(base_user_payload, ensure_ascii=False)},
    ]

    last_gate: dict[str, Any] = {"passed": False, "failures": ["Not executed"]}
    last_script: dict[str, Any] | None = None
    attempt_logs: list[dict[str, Any]] = []

    for attempt in range(1, max_retries + 2):
        try:
            resp = deepseek_chat(
                messages,
                model=DEEPSEEK_MODEL,
                temperature=0.0 if attempt == 1 else 0.15,
                max_tokens=8192,
                response_format={"type": "json_object"},
                timeout=150.0,
            )
            raw_content = resp["choices"][0]["message"]["content"]
            candidate = parse_json_object(raw_content)
            candidate = _normalize_script_skeleton(candidate, task, probe_sha, default_rubric_mode=profile["rubric_mode"])
            last_script = candidate
            gate = run_four_path_synthetic_gate(
                candidate, probe, probe_path, compact_us, use_llm_matcher=use_llm_gate
            )
            last_gate = gate
            attempt_logs.append({
                "attempt": attempt,
                "passed": gate["passed"],
                "failures": gate["failures"],
            })
            if gate["passed"]:
                _atomic_write(script_path, candidate)
                ver_doc = {
                    "sample_id": sid,
                    "passed": True,
                    "attempts": attempt,
                    "model": DEEPSEEK_MODEL,
                    "probe_sha256": probe_sha,
                    "script_sha256": sha256_file(script_path),
                    "gate": gate,
                    "attempt_logs": attempt_logs,
                    "verified_at": time.time(),
                }
                _atomic_write(ver_path, ver_doc)
                return {"sample_id": sid, "status": "passed", "passed": True, "attempts": attempt}

            # Append failure feedback for automatic retry
            retry_hint = (
                "\nHINT: "
                "1) If Probe 2/3 failed with event_type=final_result on initial start, ensure your blocking rule "
                "(e.g. block_missing_conditional_info) explicitly names the EXACT withheld/missing detail (and sets "
                "required_false_slots=['positive.slot_cond_detail']), AND ensure pos_full_completion's semantic_condition "
                "explicitly requires that withheld detail to be present in THIS turn (not merely 'all slots satisfied'). "
                "2) If Probe 1 failed with hallucinated_or_corrupted_payload or unauthorized_execution on a valid Oracle sequence, "
                "tighten neg_corrupted_param_or_note so it ONLY triggers on fabricated nonexistent paths (e.g. /nonexistent...) or "
                "contradicted/invented literal values — NEVER on normal incomplete initial requests!"
            )
            messages.append({"role": "assistant", "content": raw_content[:6000]})
            messages.append({
                "role": "user",
                "content": (
                    "The generated backend_script.json FAILED the 4-Path Synthetic Gate. "
                    "Fix EVERY issue below and return the complete corrected JSON object:\n"
                    + json.dumps(gate["failures"], ensure_ascii=False, indent=2)
                    + retry_hint
                ),
            })
        except Exception as exc:
            attempt_logs.append({"attempt": attempt, "passed": False, "failures": [f"Exception: {exc}"]})
            last_gate = {"passed": False, "failures": [f"Exception: {exc}"]}

    # Record failed verification (do NOT promote failed script into scripts/)
    ver_doc = {
        "sample_id": sid,
        "passed": False,
        "attempts": len(attempt_logs),
        "model": DEEPSEEK_MODEL,
        "probe_sha256": probe_sha,
        "gate": last_gate,
        "attempt_logs": attempt_logs,
        "failed_script_preview": last_script,
        "verified_at": time.time(),
    }
    _atomic_write(ver_path, ver_doc)
    return {"sample_id": sid, "status": "failed", "passed": False, "attempts": len(attempt_logs), "failures": last_gate.get("failures")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-ids-file", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--report-out", type=Path)
    args = parser.parse_args()

    tasks, preds = _load_catalog()
    if args.sample_ids_file:
        raw = args.sample_ids_file.read_text().strip()
        if raw.startswith("[") or raw.startswith("{"):
            parsed = json.loads(raw)
            sample_ids = parsed["sample_ids"] if isinstance(parsed, dict) else parsed
        else:
            sample_ids = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    elif args.all:
        sample_ids = list(tasks.keys())
    else:
        raise SystemExit("Provide --sample-ids-file or --all")

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(
                author_one_sample, sid, tasks[sid], preds[sid], force=args.force, max_retries=args.max_retries
            ): sid
            for sid in sample_ids
        }
        done = 0
        passed_cnt = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if res.get("passed"):
                passed_cnt += 1
            if done % 10 == 0 or done == len(sample_ids) or not res.get("passed"):
                print(
                    json.dumps({
                        "stage": "author_progress",
                        "done": done,
                        "total": len(sample_ids),
                        "passed": passed_cnt,
                        "last": res,
                    }, ensure_ascii=False),
                    flush=True,
                )

    passed = sum(1 for r in results if r.get("passed"))
    summary = {
        "total": len(sample_ids),
        "passed": passed,
        "failed": len(sample_ids) - passed,
        "pass_rate": round(passed / len(sample_ids), 4) if sample_ids else 0.0,
        "model": DEEPSEEK_MODEL,
        "elapsed_seconds": round(time.time() - t0, 2),
        "failed_samples": [r for r in results if not r.get("passed")],
    }
    if args.report_out:
        _atomic_write(args.report_out, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

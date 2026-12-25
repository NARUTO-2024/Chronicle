"""Judge actual delivered required nodes and run at most one isolated correction per failed Parent."""

import asyncio
import copy
import json
import re
import subprocess
import time
from pathlib import Path

from .benchmark_local import (
    DIMENSIONS,
    benchmark_functions,
    benchmark_root,
    candidate_input,
    judge_prompt,
    validate_verdict,
)
from .contracts import canonical_hash
from .io import append, read, write_new
from .predicate_curriculum import data
from .predicate_loss import SHARED_JOINT, configure_multitask_terminal_reward, first_error, first_imperfect_node, native_outcomes
from .predicate_recovery import receipt_for, slot
from .runtime import atomic


def bind(script, decision, branch, seen, accepted=None):
    from data.predicate_sibling_20261204.dataset import bind_predicate

    receipt = receipt_for(branch, decision)
    if receipt and accepted is not None:
        receipt = {**receipt, "accepted_at": accepted}
    return bind_predicate(script, decision, receipt, seen)


def _is_tool_first(candidate):
    raw = candidate.get("raw_text")
    if isinstance(raw, str):
        return raw.lstrip().startswith("<tool_call>")
    output = candidate.get("benchmark_output", candidate.get("output")) or []
    first = next((x for x in output if x.get("type") != "reasoning"), {})
    return first.get("type") in {"function_call", "invalid_function_call"}


def _paired_receipt_followup(decisions, index):
    """Pair a tool-first USER decision with its immediate native harness-receipt reply."""
    d1 = decisions[index]
    cands1 = d1.get("candidates") or []
    if not cands1 or not _is_tool_first(cands1[0]):
        return None
    if index + 1 >= len(decisions):
        return None
    d2 = decisions[index + 1]
    if (d2.get("input_event") or {}).get("source") != "harness":
        return None
    cands2 = d2.get("candidates") or []
    if not cands2 or not cands2[0].get("generation_complete", True):
        return None
    call_ids = {
        p.get("call_id")
        for p in (cands1[0].get("output") or [])
        if isinstance(p, dict) and p.get("type") == "function_call" and p.get("call_id")
    }
    req_id = (d2.get("input_event") or {}).get("request_id")
    if call_ids and req_id and req_id not in call_ids:
        return None
    h1 = ((d1.get("prefix") or {}).get("context") or {}).get("public_and_delivered_history") or []
    h2 = ((d2.get("prefix") or {}).get("context") or {}).get("public_and_delivered_history") or []
    receipts = [
        {"call_id": item.get("call_id"), "output": item.get("output")}
        for item in h2[len(h1) :]
        if isinstance(item, dict) and item.get("type") == "function_call_output"
    ]
    if not receipts:
        return None
    return d2, receipts


def _build_receipt_window(decision, candidate, followup, receipts, root):
    """Build the official single_tool_first_receipt_v1 window from live native (d1, receipt, d2)."""
    _, validate_calls, _, _ = benchmark_functions(root)
    ctx1 = decision["prefix"]["context"]
    ctx2 = followup["prefix"]["context"]
    h1 = ctx1.get("public_and_delivered_history") or []
    user_msg = h1[-1] if h1 else {}
    content = user_msg.get("content", "")
    if isinstance(content, list):
        user_text = "\n".join(
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text")
        )
    else:
        user_text = str(content)

    out1 = copy.deepcopy(candidate.get("benchmark_output", candidate["output"]))
    raw_calls1 = [p for p in (candidate.get("output") or []) if p.get("type") == "function_call"]
    bm_calls1 = [p for p in out1 if p.get("type") == "function_call"]
    if len(raw_calls1) == len(bm_calls1):
        for raw_call, bm_call in zip(raw_calls1, bm_calls1):
            if raw_call.get("call_id"):
                bm_call["call_id"] = raw_call["call_id"]

    c2 = followup["candidates"][0]
    out2 = copy.deepcopy(c2.get("benchmark_output", c2["output"]))
    actual = {r["call_id"]: r["output"] for r in receipts if r.get("call_id")}

    schemas1 = ctx1["tools"]
    schemas2 = ctx2["tools"]
    calls1 = validate_calls(out1, schemas1, user_text)
    for call in calls1:
        call["generation"] = 1
        if call.get("call_id") in actual:
            call.update(
                execution_status="native_control_executed",
                native_receipt=actual[call["call_id"]],
                lifecycle_acceptance="native_receipt_observed",
            )
    calls2 = validate_calls(out2, schemas2, user_text)
    for call in calls2:
        call["generation"] = 2

    prediction = {
        "protocol": "single_tool_first_receipt_v1",
        "generation_count": 2,
        "first_output_tool_first": True,
        "receipt_continuation_performed": True,
        "frontend_outputs": [*out1, *out2],
        "backend_calls": [*calls1, *calls2],
        "generations": [
            {"generation": 1, "frontend_outputs": out1, "tools": schemas1},
            {"generation": 2, "frontend_outputs": out2, "tools": schemas2},
        ],
        "tool_receipts": copy.deepcopy(receipts),
        "harness": "gander",
        "backend_execution_performed": False,
        "harness_control_execution_performed": True,
        "binding_evidence": {
            "text": user_text,
            "trusted_user_input_source": "actual_rl_simulator_tts_source",
            "user_text_fed_to_model": False,
        },
        "input_modality": "user_audio_assistant_history_text_and_text_tools",
        "scoring_view": "thinker_text",
        "audio_outputs": [],
        "native_execution_scope": "synchronous_control_queue; asynchronous worker not resumed",
    }
    return {
        "status": "complete",
        "protocol": "single_tool_first_receipt_v1",
        "parent_candidate_id": candidate["candidate_id"],
        "parent_prefix_hash": decision["prefix_hash"],
        "prediction": prediction,
    }


USER_EXPERIENCE_SYSTEM_PROMPT = (
    "You are an independent first-person user-experience evaluator judging a voice assistant's "
    "public reply right after it responds to the user's current turn. "
    "Evaluate strictly from the user's first-person interactive experience based only on the supplied "
    "conversation history, user persona, current user utterance, and the assistant's public reply. "
    "Score on a 1 to 5 integer scale:\n"
    "  5: Natural, clear, concise, directly addresses the user's intent, fits the persona, zero friction or internal-jargon leakage.\n"
    "  4: Helpful and natural with minor verbosity or slight phrasing imperfection.\n"
    "  3: Acceptable but somewhat awkward, vague, overly verbose, or misses part of the user's tone/need.\n"
    "  2: Confusing, unhelpful, repetitive, poorly aligned with the user's turn, or leaks awkward technical phrasing.\n"
    "  1: Broken, empty, fabricated, contradicts known context, exposes raw JSON/tool tags/internal paths, or completely fails the user.\n"
    'Return ONLY JSON: {"score_5": 1|2|3|4|5, "reason": "brief explanation"}.'
)


def _extract_public_texts(obj):
    """Extract all spoken assistant public reply texts from candidate / receipt-window objects."""
    texts = []
    if isinstance(obj, str):
        if obj.strip():
            texts.append(obj.strip())
    elif isinstance(obj, list):
        for item in obj:
            texts.extend(_extract_public_texts(item))
    elif isinstance(obj, dict):
        if obj.get("type") == "message" and obj.get("role") == "assistant":
            for part in obj.get("content") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                    texts.append(part["text"].strip())
        elif obj.get("type") in ("output_text", "text") and isinstance(obj.get("text"), str) and obj["text"].strip():
            texts.append(obj["text"].strip())
        else:
            for key in ("public_reply", "final_public_reply", "frontend_outputs", "public_messages", "generations", "output"):
                if key in obj and obj[key] is not None:
                    texts.extend(_extract_public_texts(obj[key]))
    return texts


def _assess_user_experience(judge, packet, persona):
    """Independent Qwen first-person user interaction experience score normalized to [0, 1]."""
    inter = packet.get("interaction") if isinstance(packet.get("interaction"), dict) else packet
    raw_hist = inter.get("history") or inter.get("dialogue_history") or inter.get("messages") or []
    dialogue_hist = []
    for h in raw_hist:
        if not isinstance(h, dict):
            continue
        ch = h.get("channel")
        if ch in ("user_to_frontend", "frontend_to_user") and h.get("text"):
            dialogue_hist.append({
                "role": "user" if ch == "user_to_frontend" else "assistant",
                "text": h["text"],
            })
        elif h.get("role") in ("user", "assistant") and (h.get("text") or h.get("content")):
            dialogue_hist.append({"role": h["role"], "text": h.get("text") or h.get("content")})

    cur_in = inter.get("current_user_input") or inter.get("user_input") or inter.get("input")
    if isinstance(cur_in, dict):
        cur_in_text = cur_in.get("text") or cur_in.get("content") or json.dumps(cur_in, ensure_ascii=False)
    else:
        cur_in_text = str(cur_in or "")

    cand = inter.get("candidate")
    reply_texts = _extract_public_texts(cand)
    # Deduplicate while preserving order
    seen_txt = set()
    uniq_replies = []
    for t in reply_texts:
        if t not in seen_txt:
            seen_txt.add(t)
            uniq_replies.append(t)
    assistant_reply = "\n".join(uniq_replies).strip()

    payload = {
        "persona": persona,
        "conversation_context": dialogue_hist[-10:],
        "current_user_input": cur_in_text,
        "assistant_public_reply": assistant_reply,
    }
    messages = [
        {"role": "system", "content": USER_EXPERIENCE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    raw = judge(messages=messages, json_output=True)["content"]
    obj = json.loads(raw) if isinstance(raw, str) else dict(raw)
    s5 = obj.get("score_5")
    if type(s5) is not int or s5 not in (1, 2, 3, 4, 5):
        raise ValueError(f"Invalid user experience score_5: {s5!r}")
    reason = str(obj.get("reason") or "").strip()
    if not reason:
        raise ValueError("User experience verdict requires nonempty reason")
    return {
        "score_5": s5,
        "score": round((s5 - 1) / 4.0, 4),
        "reason": reason,
        "evaluation_input_sha256": canonical_hash(messages),
    }


def assess(config, script, node, decision, *, followup=None, receipts=None):
    from .predicate_teacher import grader

    judge = grader(config)
    root = benchmark_root(judge)
    c = decision["candidates"][0]
    use_receipt_window = bool(followup is not None and receipts)
    if use_receipt_window:
        mode = "snapshot_receipt_window"
        window = _build_receipt_window(decision, c, followup, receipts, root)
        scored_candidate = {**c, "local_window": window}
    else:
        mode = "snapshot_proposals"
        scored_candidate = c
    packet = candidate_input(
        decision, scored_candidate, persona=script["persona"], alias="observed", mode=mode, root=root
    )
    is_venus = (
        config.get("active_harness") == "realtime_venus"
        or config.get("active_mode") == "e2e_venus"
        or decision.get("harness") == "realtime_venus"
    )
    verdicts = {}
    for task in node["task_scope"]:
        targeted = {
            **packet,
            "required_node_target": node["target"]["by_task"][task],
            "disclosure_at_this_input": node["target"]["node_context"],
        }
        prompt = judge_prompt(root, "USER", mode)
        if is_venus:
            from .venus_runtime import parse_venus_turn, venus_judge_protocol_notes
            targeted["harness_protocol"] = "realtime_venus"
            targeted["venus_turn"] = parse_venus_turn(str(c.get("raw_text") or ""))
            prompt = (
                prompt
                + "\n\n[HARNESS PROTOCOL OVERRIDE — REALTIME-VENUS]\n"
                + venus_judge_protocol_notes()
                + "\nEvaluate coordination strictly on macro intent and <delegate>...</delegate> completeness; "
                "NEVER require Gander function names (task_start/task_send/task_resolve)."
            )
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(targeted, ensure_ascii=False)},
        ]
        val = validate_verdict(judge(messages=messages, json_output=True)["content"], "USER", root)
        items = {i["id"]: i for i in val["items"]}
        verdicts[task] = {
            "bits": [items[k]["score"] for k in DIMENSIONS["USER"]],
            "evidence": [items[k]["evidence"] for k in DIMENSIONS["USER"]],
            "evaluation_input_sha256": canonical_hash(messages),
        }
    user_experience = None
    if float(config["predicate_sibling"].get("alpha_usr", 0.0)) > 0.0:
        user_experience = _assess_user_experience(judge, packet, script["persona"])
    event = dict(
        node_id=node["node_id"],
        task_scope=node["task_scope"],
        by_task=verdicts,
        delivery_seq=decision["input_event"]["delivery_seq"],
        decision_id=decision["decision_id"],
        binding=node["binding"],
        prefix_hash=decision["prefix_hash"],
        grading_model=config["predicate_sibling"]["grading_teacher"]["model"],
        evidence_mode=mode,
        receipt_window_used=use_receipt_window,
        receipt_decision_id=followup["decision_id"] if use_receipt_window else None,
    )
    if user_experience is not None:
        event["user_experience"] = user_experience
    return event


def observed_grade(config, script, node, decision, *, followup=None, receipts=None):
    failures = []
    use_receipt_window = bool(followup is not None and receipts)
    for _ in range(config["judge"].get("retries", 0) + 1):
        try:
            return assess(config, script, node, decision, followup=followup, receipts=receipts)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            failures.append(type(error).__name__)
    return dict(
        node_id=node["node_id"],
        task_scope=node["task_scope"],
        by_task={
            t: {"bits": None, "status": "judge_unavailable", "attempt_errors": failures}
            for t in node["task_scope"]
        },
        delivery_seq=node["binding"]["delivery_seq"],
        decision_id=decision["decision_id"],
        binding=node["binding"],
        prefix_hash=decision["prefix_hash"],
        evidence_mode="snapshot_receipt_window" if use_receipt_window else "snapshot_proposals",
        receipt_window_used=False,
        receipt_decision_id=None,
    )


def grade_parent(config, task, branch):
    script = data(config)[3][task["sample_id"]]
    configure_multitask_terminal_reward(config, script, branch)
    if not branch.get("decisions"):
        return
    folder = Path(branch["_branch_directory"])
    reward = branch.get("task_reward", {})
    if len(script["tasks"]) > 1:
        evidence = reward.get("evidence", {})
        candidates = reward.get("per_task") or (evidence.get("per_task", {}) if isinstance(evidence, dict) else {})
        reward["per_task"] = {
            task_id: r
            for task_id, r in candidates.items()
            if task_id in script["tasks"]
            and isinstance(r, dict)
            and r.get("status") == "valid"
            and type(r.get("y")) is int
            and r["y"] in (0, 1)
            and r.get("evidence")
        }
    events = []
    ablation = (config.get("sim_backbrain") or {}).get("ablation_mode")
    if ablation == "terminal_only":
        branch["predicate_events"] = []
        return
    seen = set()
    decisions = branch["decisions"]
    for index, d in enumerate(decisions):
        if d["input_event"]["source"] != "user":
            continue
        cands = d.get("candidates") or []
        if not cands or cands[0].get("status") == "incomplete_generation" or not cands[0].get("generation_complete", True):
            continue
        node = bind(script, d, folder, seen)
        if not node:
            continue
        d["input_event"]["task_scope"] = node["task_scope"]
        paired = None if ablation == "no_graph_dep" else _paired_receipt_followup(decisions, index)
        followup, receipts = paired if paired else (None, None)
        path = folder / "predicates" / (d["decision_id"] + ".json")
        cached = read(path) if path.is_file() else None
        cached_unavailable = bool(
            cached is not None
            and any((r or {}).get("bits") is None for r in (cached.get("by_task") or {}).values())
        )
        needs_receipt_upgrade = bool(
            followup is not None
            and receipts
            and (
                cached is None
                or not cached.get("receipt_window_used")
                or cached.get("receipt_decision_id") != followup["decision_id"]
            )
        )
        if cached is not None and not needs_receipt_upgrade and not cached_unavailable:
            event = cached
        else:
            event = observed_grade(config, script, node, d, followup=followup, receipts=receipts)
            if cached is not None:
                pre_path = folder / "predicates_pre_receipt" / (d["decision_id"] + ".json")
                if not pre_path.exists():
                    write_new(pre_path, cached)
                atomic(path, event)
            else:
                write_new(path, event)
        if event["node_id"] != node["node_id"] or event["prefix_hash"] != d["prefix_hash"]:
            raise ValueError("Cut disagrees with final delivered-node receipt")
        events.append(event)
    branch["predicate_events"] = events


def correct(config, script, event, d, applicable, *, audit_path=None, followup_decision=None):
    from .judge import public_output
    from .openai_chat import QWEN38, select_route
    from .openai_retry import scheduled_chat

    node = next(p for p in script["predicates"] if p["node_id"] == event["node_id"])
    c = d["candidates"][0]
    calls = [p for p in c['output'] if p['type'] == 'function_call']
    needs_coord_fix = any(0 in (event["by_task"][k].get("bits") or [1, 1, 1, 1])[2:] for k in applicable)
    followup_reply = (
        public_output(followup_decision["candidates"][0])
        if (followup_decision and followup_decision.get("candidates"))
        else None
    )
    packet = dict(
        original_coordination_calls=[{'index': i, 'name': p['name'], 'arguments': p['arguments']}
                                     for i, p in enumerate(calls)],
        allowed_edit_indices=list(range(len(calls) + 1)), append_index=len(calls),
        context=d["prefix"]["context"],
        task_targets={k: node["target"]["by_task"][k] for k in applicable},
        original=public_output(c),
        original_post_receipt_reply=followup_reply,
        evidence={k: event["by_task"][k] for k in applicable},
    )
    is_venus = (
        config.get("active_harness") == "realtime_venus"
        or config.get("active_mode") == "e2e_venus"
        or d.get("harness") == "realtime_venus"
    )
    if is_venus and needs_coord_fix:
        from .venus_runtime import parse_venus_turn, venus_judge_protocol_notes
        parsed_v = parse_venus_turn(str(c.get("raw_text") or ""))
        packet["harness_protocol"] = "realtime_venus"
        packet["protocol_notes"] = venus_judge_protocol_notes()
        packet["original_venus_turn"] = parsed_v
        instruction = (
            "Correct the Realtime-Venus coordination mistake at this node. Keep the public spoken reply verbatim. "
            "Realtime-Venus has ZERO frontend function-calling tools; coordination uses at most ONE private "
            "<delegate>...</delegate> span containing a concise, self-contained natural-language objective "
            "preserving all user-specified actions, entities, parameters, and constraints (under 4,000 chars). "
            'Return strict JSON: {"mode": "venus_delegate", "delegate": "<corrected natural-language objective>" | null}. '
            "Use null if the turn should NOT delegate (e.g., pure chat/QA or redundant delegation). "
            "Never include <delegate>, <backend>, or <tool_call> tags inside the delegate string."
        )
    elif needs_coord_fix:
        instruction = (
            "Correct the first coordination mistake. Keep the public reply and other correct calls verbatim. "
            "Return JSON with index (zero-based index among original calls, or their count to append), "
            "and replacement (one {name,arguments} object, an ordered array of those objects if the node "
            "requires multiple missing operations, or null to remove a redundant call). Use a JSON object "
            "for each call's arguments. The edit replaces one original call or appends at the end. "
            "With no original calls use index 0 and include ALL required calls together in this edit. "
            "If the user authorizes a task and a detail is pending, distinguish opening an appropriately "
            "scoped task from performing a mutation. If you propose opening a task, its short name should "
            "make the pending prerequisite and the actual work identifiable to the user. Do not claim "
            "a missing prerequisite, infer a target record, or authorize a blind write. "
            "Use only the declared tools and facts and permissions available at this cut."
        )
    else:
        instruction = (
            "The coordination tool calls at this node are already valid, but the public spoken reply lost local "
            "checklist points (bits[0] or bits[1] is 0). Write a corrected, natural spoken English reply for this "
            "turn so ALL four checklist dimensions pass ([1, 1, 1, 1]), while keeping all original coordination "
            "calls unchanged. Return JSON: {\"mode\": \"public_reply\", \"public_reply\": \"<concise natural spoken reply>\"}. "
            "Distinguish known facts and newly started/updated background tasks from unexecuted results or pending "
            "prerequisites; never fabricate tool outputs or include <tool_call> tags, JSON, task IDs, or hidden reasoning."
        )
    payload = {
        "messages": [
            dict(role="system", content=instruction),
            dict(role="user", content=json.dumps(packet, ensure_ascii=False)),
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    model = config["predicate_sibling"].get("correction_teacher_model", QWEN38)
    from urllib.error import HTTPError
    from .io import append, post_json

    for attempt in range(1, 5):
        msg = scheduled_chat(model, payload, role="correction_teacher",
                             route=select_route(model, role="correction_teacher"))
        edit = verdict = None
        try:
            edit = json.loads(msg["choices"][0]["message"]["content"])
            if not needs_coord_fix and isinstance(edit, dict) and "public_reply" in edit:
                edit = {"mode": "public_reply", "public_reply": edit["public_reply"]}
            encoded = post_json(config["policy_endpoint"] + "/teacher_edit",
                                dict(decision=d, edit=edit, policy_version=c["policy_version"]))
        except (ValueError, HTTPError) as exc:
            if isinstance(exc, HTTPError) and exc.code != 400:
                raise
            feedback = {"validation_error": str(exc)[:400]}
        else:
            if encoded["policy_version"] != c["policy_version"]:
                raise ValueError("Stale teacher tokenizer")
            demo_candidate = encoded["candidate"]
            verdict = assess(config, script, {**node, "binding": event["binding"]},
                             {**d, "candidates": [demo_candidate]})
            if not needs_coord_fix:
                accepted = all(verdict["by_task"][k]["bits"] == [1, 1, 1, 1] for k in applicable)
            elif event.get("receipt_window_used"):
                accepted = all(verdict["by_task"][k]["bits"][2:] == [1, 1] for k in applicable)
            else:
                accepted = all(verdict["by_task"][k]["bits"][2:] == [1, 1]
                               and all(a >= b for a, b in zip(verdict["by_task"][k]["bits"][:2],
                                                              event["by_task"][k]["bits"][:2]))
                               for k in applicable)
            feedback = None if accepted else {"independent_checklist": verdict["by_task"]}
        if audit_path:
            append(audit_path, dict(attempt=attempt, edit=edit, verdict=verdict,
                                    accepted=feedback is None, validation=feedback))
        if feedback is None:
            break
        revise_prompt = (
            "Revise public_reply so all four checklist bits are [1, 1, 1, 1] while keeping original tool calls unchanged. "
            if not needs_coord_fix
            else "Revise the tool edit using this independent check. Honor the tool schema, the current public facts and the unchanged public reply. Preserve any unresolved prerequisite when starting a task. "
        )
        payload["messages"].extend([
            dict(role="assistant", content=msg["choices"][0]["message"]["content"]),
            dict(role="user", content=revise_prompt + json.dumps(feedback, ensure_ascii=False))])
    else:
        raise ValueError("No teacher edit passed independent validation in four attempts")
    demo = dict(
        prefix=d["prefix"],
        token_ids=demo_candidate["token_ids"],
        mask=encoded["mask"],
        output=demo_candidate["output"],
        spans=demo_candidate["spans"],
        benchmark_output=demo_candidate["benchmark_output"],
        raw_text=demo_candidate["raw_text"],
        teacher_model=model,
        independent_verdict=verdict,
    )
    return demo, encoded["error_indices"]


def encode_teacher_edit(tok, d, edit):
    import jsonschema

    from .render import (
        _snapshot_protocol,
        benchmark_output_from_tokens,
        bind_sampled_action_ids,
        output_from_tokens,
    )

    c = d["candidates"][0]
    if isinstance(edit, dict) and edit.get("mode") == "venus_delegate":
        from .venus_runtime import encode_venus_delegate_edit
        return encode_venus_delegate_edit(tok, d, edit)
    if isinstance(edit, dict) and edit.get("mode") == "public_reply":
        reply_text = edit.get("public_reply")
        if not isinstance(reply_text, str) or not reply_text.strip():
            raise ValueError("public_reply must be a non-empty string")
        if "<tool_call>" in reply_text or "</tool_call>" in reply_text or "<|im_end|>" in reply_text:
            raise ValueError("public_reply must not contain tool_call or end tokens")
        eos = tok.convert_tokens_to_ids("<|im_end|>")
        tokens = c["token_ids"]
        if not c.get("ended_with_im_end") or tokens[-1] != eos:
            raise ValueError("Missing sampled end boundary")
        original_parts = [p for p in c["output"] if p["type"] == "function_call"]
        original_calls = []
        for part in original_parts:
            args = part["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            original_calls.append({"name": part["name"], "arguments": args})
        if original_calls:
            _snapshot_protocol()
            from mcpmft.tool_protocol import format_tool_calls
            new_raw = reply_text.strip() + "\n\n" + format_tool_calls(original_calls)
        else:
            new_raw = reply_text.strip()
        ids = tok.encode(new_raw, add_special_tokens=False) + [eos]
        if ids == tokens:
            raise ValueError("Teacher repeated original action")
        output, newspans = output_from_tokens(ids, tok)
        parsed_calls = []
        for part in output:
            if part.get("type") != "function_call":
                continue
            args = part["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            parsed_calls.append({"name": part["name"], "arguments": args})
        if parsed_calls != original_calls:
            raise ValueError("Public reply edit altered coordination calls")
        new_speech = [m["content"] for m in output if m["type"] == "message"]
        old_speech = [m["content"] for m in c["output"] if m["type"] == "message"]
        if not new_speech or new_speech == old_speech:
            raise ValueError("Public reply edit did not produce a distinct public message")
        bind_sampled_action_ids(d["decision_id"] + "-correction", output, newspans)
        new_parts = [p for p in output if p["type"] == "function_call"]
        for part, orig_part in zip(new_parts, original_parts, strict=True):
            identity = orig_part["call_id"]
            part["call_id"] = identity
            next(s for s in newspans if s["kind"] == "coordination" and s["start"] == part["start"])["action_id"] = identity
        demo_candidate = {
            **c,
            "output": output,
            "spans": newspans,
            "token_ids": ids,
            "benchmark_output": benchmark_output_from_tokens(ids, tok),
            "raw_text": tok.decode(ids[:-1], skip_special_tokens=False),
        }
        demo_candidate.pop("old_logprobs", None)
        mask = [0] * len(ids)
        for part in output:
            if part.get("type") == "message":
                mask[part["start"] : part["end"]] = [1] * (part["end"] - part["start"])
        if not any(mask):
            raise ValueError("Public reply edit produced empty supervision mask")
        orig_msg_parts = [p for p in c["output"] if p.get("type") == "message"]
        error_indices = [idx for p in orig_msg_parts for idx in range(p["start"], p["end"])]
        return dict(
            candidate=demo_candidate, mask=mask, error_indices=error_indices, policy_version=c["policy_version"]
        )

    spans = [s for s in c["spans"] if s["kind"] == "coordination"]
    i = edit["index"]
    replacement = edit["replacement"]
    calls = replacement if isinstance(replacement, list) else ([] if replacement is None else [replacement])
    n = len(spans)
    if type(i) is not int or not 0 <= i <= n or (i == n and not calls):
        raise ValueError(f"Edit index must refer to an original call or append nonempty calls at index {n}")
    if not calls and replacement is not None:
        raise ValueError("Use null to delete an original call")
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    tokens = c["token_ids"]
    if not c.get("ended_with_im_end") or tokens[-1] != eos:
        raise ValueError("Missing sampled end boundary")
    start, end = (spans[i]["start"], spans[i]["end"]) if i < n else (len(tokens) - 1, len(tokens) - 1)
    insert = []
    if calls:
        tools = {
            t.get("function", t)["name"]: t.get("function", t) for t in d["prefix"]["context"]["tools"]
        }
        for call in calls:
            if not isinstance(call, dict) or set(call) != {"name", "arguments"} or not isinstance(call["arguments"], dict):
                raise ValueError("Each replacement call requires name and an arguments object")
            tool = tools[call["name"]]
            jsonschema.validate(call["arguments"], tool.get("parameters", tool.get("inputSchema", {})))
        _snapshot_protocol()
        from mcpmft.tool_protocol import format_tool_calls

        insert = tok.encode(format_tool_calls(calls), add_special_tokens=False)
    ids = tokens[:start] + insert + tokens[end:]
    if ids == tokens:
        raise ValueError("Teacher repeated original action")
    output, newspans = output_from_tokens(ids, tok)

    def actions(parts):
        result = []
        for part in parts:
            if part.get("type") != "function_call":
                continue
            args = part["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            result.append({"name": part["name"], "arguments": args})
        return result

    original = actions(c["output"])
    if i < n and original[i] in calls:
        raise ValueError("Keep the unchanged call at its original index; append missing calls separately")
    expected = original[:i] + calls + original[i + 1 :]
    if original == expected or expected != actions(output):
        raise ValueError("Teacher edit did not produce the declared coordination change")

    def speech(parts):
        return [m["content"] for m in parts if m["type"] == "message"]

    if speech(output) != speech(c["output"]):
        raise ValueError("Teacher edit changed public speech")
    bind_sampled_action_ids(d["decision_id"] + "-correction", output, newspans)
    original_parts = [p for p in c["output"] if p["type"] == "function_call"]
    new_parts = [p for p in output if p["type"] == "function_call"]
    for j, part in enumerate(new_parts):
        if i <= j < i + len(calls):
            continue
        old_index = j if j < i else j - len(calls) + 1
        identity = original_parts[old_index]["call_id"]
        part["call_id"] = identity
        next(s for s in newspans if s["start"] == part["start"])["action_id"] = identity
    demo_candidate = {
        **c,
        "output": output,
        "spans": newspans,
        "token_ids": ids,
        "benchmark_output": benchmark_output_from_tokens(ids, tok),
        "raw_text": tok.decode(ids[:-1], skip_special_tokens=False),
    }
    demo_candidate.pop("old_logprobs", None)
    mask = [0] * len(ids)
    for part in new_parts[i : i + len(calls)]:
        mask[part["start"]:part["end"]] = [1] * (part["end"] - part["start"])
    if not insert:
        mask[-1] = 1
    error_indices = list(range(start, end)) or [len(tokens) - 1]
    return dict(
        candidate=demo_candidate, mask=mask, error_indices=error_indices, policy_version=c["policy_version"]
    )


def _clean_preinjection_attempt(directory):
    lease = directory / "NEX_INSTANCE.json"
    if not lease.is_file() or read(lease).get("cleanup") != "confirmed" or (directory / "injection.json").exists():
        return False
    for name, key in (("NEX_ACCEPTANCE.json", "native_y"), ("branch.json", "y"),
                      ("multitask/native_evaluation.json", "task_score"), ("attempt/evaluation/task_result.json", "y")):
        path = directory / name
        if path.is_file():
            row = read(path)
            reward = row.get("task_reward", row)
            if (reward.get("native_status", reward.get("status")) in {"ok", "valid"}
                    and reward.get(key) in (0, 1)):
                return False
    return True


def _native_interruption(directory, error):
    from .local_docker_transport import BranchWallClockTimeout

    if isinstance(error, BranchWallClockTimeout):
        return False
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    if isinstance(error, RuntimeError) and str(error).startswith("Native collector exited "):
        failed = directory / "FAILED.json"
        # Include a killed collector without a traceback. A deterministic exception
        # in the replay/cut verifier must keep its original failure classification.
        return not failed.exists() or read(failed).get("error_type") in {
            "TimeoutError", "ConnectionError", "ConnectionResetError", "BrokenPipeError",
            "TechnicalRetryExhausted", "RemoteDisconnected", "ClientConnectionError",
        }
    return False


async def _run_sibling_native(directory, identity, execute, *, retries=1, deadline=None):
    from .local_docker_transport import BranchWallClockTimeout

    if type(retries) is not int or retries not in (0, 1):
        raise ValueError("Sibling native retries must be zero or one")
    retry = "native-retry-1"
    audit = directory / "NATIVE_RETRY.json"
    if audit.exists():
        saved = read(audit)
        lease = read(directory / "NEX_INSTANCE.json")
        if (saved["identity"] != identity or saved["next_attempt"] != retry
                or not retries or saved["sandbox_id"] != lease["sandbox_id"]
                or not _clean_preinjection_attempt(directory)):
            raise ValueError("Saved native sibling retry does not match its original attempt")
    else:
        try:
            return await execute(directory), directory
        except Exception as error:
            if not retries or not _native_interruption(directory, error) or not _clean_preinjection_attempt(directory):
                raise
            if deadline is not None and time.monotonic() >= deadline:
                raise BranchWallClockTimeout("Native sibling exceeded the branch wall-clock timeout before retry") from error
            atomic(audit, dict(identity=identity, next_attempt=retry, reason=f"{type(error).__name__}: {error}"[:500],
                               sandbox_id=read(directory / "NEX_INSTANCE.json")["sandbox_id"]))
    if deadline is not None and time.monotonic() >= deadline:
        raise BranchWallClockTimeout("Native sibling exceeded the branch wall-clock timeout before retry")
    child_dir = directory / retry
    return await execute(child_dir), child_dir


_RETRY_DIR_RE = re.compile(r"^native-retry-([1-9]\d*)$")
_NON_RETRYABLE_RESCUE_MARKERS = (
    "Sibling environment, action or policy mismatch",
    "Saved teacher cut differs",
    "Saved Sibling lease differs",
    "Sibling lease needs reconciliation",
    "No complete pre-dispatch Docker snapshot",
    "Active backend runs lack matching pending Codex inference requests",
    "Asynchronous state changed while saving cut",
)
_RETRYABLE_RESCUE_PREFIXES = (
    "BranchWallClockTimeout:",
    "TimeoutError:",
    "ConnectionError:",
    "RuntimeError: Native collector exited",
    "ValueError: Native Sibling ",
    "ValueError: Sibling native subtask acceptance unavailable",
    "ValueError: No teacher edit passed independent validation",
)


def _sibling_lease_paths(directory: Path):
    paths = [directory / "NEX_INSTANCE.json"]
    if directory.is_dir():
        for child in sorted(directory.iterdir()):
            if child.is_dir() and _RETRY_DIR_RE.fullmatch(child.name):
                paths.append(child / "NEX_INSTANCE.json")
    return paths


def _all_sibling_sandboxes_confirmed(directory: Path) -> bool:
    for path in _sibling_lease_paths(directory):
        if path.exists() and read(path).get("cleanup") != "confirmed":
            return False
    return True


def _next_sibling_retry_name(directory: Path) -> str:
    highest = 0
    if directory.is_dir():
        for child in directory.iterdir():
            if child.is_dir():
                match = _RETRY_DIR_RE.fullmatch(child.name)
                if match:
                    highest = max(highest, int(match.group(1)))
    return f"native-retry-{highest + 1}"


def _is_rescue_retryable(directory: Path, scratch: Path, event: dict, pair: dict) -> bool:
    if pair.get("status") == "valid" or pair.get("skip_rescue") is True:
        return False
    if (directory / "native-retry-1").exists():
        return False
    mt_err = directory / "multitask/error.log"
    if mt_err.is_file():
        err_txt = mt_err.read_text(encoding="utf-8", errors="ignore")
        if "Causal replay stalled" in err_txt or "Causal replay order diverged" in err_txt:
            return False
    cut_path = scratch / "cut.json"
    archive_path = scratch / "docker/archive.json"
    if not cut_path.is_file() or not archive_path.is_file():
        return False
    cut = read(cut_path)
    if cut.get("recovery_issues") or cut.get("decision_id") != event["decision_id"]:
        return False
    if not _all_sibling_sandboxes_confirmed(directory):
        return False
    reason = str(pair.get("reason") or "")
    if any(marker in reason for marker in _NON_RETRYABLE_RESCUE_MARKERS):
        return False
    return any(reason.startswith(prefix) for prefix in _RETRYABLE_RESCUE_PREFIXES)


def _resolve_cut_folder(scratch: Path, decision_id: str) -> Path:
    sub = scratch / "cuts" / decision_id
    if (sub / "cut.json").is_file():
        return sub
    return scratch


def _existing_parent_slot(config, parent):
    from .predicate_recovery import step_path

    root = Path(config["run_root"]).resolve()
    batch = parent.resolve().parents[2]
    if batch.parent != root:
        raise ValueError("Parent attempt outside its frozen run")
    step = step_path(config, batch)
    folder = step / canonical_hash(config["logical_branch_id"])[:32]
    if step.exists() and (step.is_symlink() or read(step / "OWNER.json") != {"batch": str(batch), "run": str(root)}):
        raise ValueError("Snapshot owner differs from frozen parent run")
    if folder.exists() and (folder.is_symlink() or read(folder / "attempt.json") != {
        "branch": str(parent.resolve()), "logical_id": config["logical_branch_id"]
    }):
        raise ValueError("Snapshot belongs to a different attempt")
    return folder


def _has_clean_pre_dispatch_cut(branch: dict, decision_id: str, *, isolated_outputs=False) -> bool:
    bdir = branch.get("_branch_directory")
    if not bdir:
        return True
    parent = Path(bdir)
    cfg_file = parent / "config.json"
    if not cfg_file.is_file():
        return True
    cfg = read(cfg_file)
    if (cfg.get("sim_backbrain") or {}).get("enabled"):
        return True
    scratch = _existing_parent_slot(cfg, parent) if isolated_outputs else slot(cfg, parent)
    cut_folder = _resolve_cut_folder(scratch, decision_id)
    cut_path = cut_folder / "cut.json"
    arch_path = cut_folder / "docker/archive.json"
    if not cut_path.is_file() or not arch_path.is_file():
        return False
    cut = read(cut_path)
    return not bool(cut.get("recovery_issues")) and cut.get("decision_id") == decision_id


def _select_batch_sibling_plan(config, groups, tasks, scripts, *, isolated_outputs=False):
    """Select ALL primary (bits[2:]) siblings (uncapped); only when 0 primary hits, fallback to first imperfect node (0 in bits) on y=0 capped at <= 8."""
    rollout_cfg = config.get("rollout") or {}
    max_fallback_siblings = int(rollout_cfg.get("max_fallback_siblings_per_batch", rollout_cfg.get("max_siblings_per_batch", 8)))
    primary_entries = []
    for t, g in zip(tasks, groups, strict=True):
        if g.get("mode") != "turn":
            continue
        script = scripts[t["sample_id"]]
        for b in g["branches"]:
            configure_multitask_terminal_reward(config, script, b)
            sel = first_error(script, b)
            if sel is not None:
                event, scope = sel
                primary_entries.append((t, g, b, script, event, scope, "primary"))

    if primary_entries:
        # Primary hits are UNCAPPED: if 10 hit, attempt all 10!
        chosen = primary_entries
        selection_mode = "primary"
        total_pool = len(primary_entries)
    else:
        pool_entries = []
        for t, g in zip(tasks, groups, strict=True):
            if g.get("mode") != "turn":
                continue
            script = scripts[t["sample_id"]]
            for b in g["branches"]:
                configure_multitask_terminal_reward(config, script, b)
                sel = first_imperfect_node(script, b)
                if sel is not None:
                    event, scope = sel
                    pool_entries.append((t, g, b, script, event, scope, "fallback_imperfect"))
        selection_mode = "fallback_imperfect" if pool_entries else "none"
        total_pool = len(pool_entries)
        if len(pool_entries) <= max_fallback_siblings:
            chosen = pool_entries
        else:
            # Second-tier fallback is capped at max_fallback_siblings (8): prefer clean cuts & round-robin across groups.
            clean_entries = [e for e in pool_entries if _has_clean_pre_dispatch_cut(e[2], e[4]["decision_id"], isolated_outputs=isolated_outputs)]
            other_entries = [e for e in pool_entries if not _has_clean_pre_dispatch_cut(e[2], e[4]["decision_id"], isolated_outputs=isolated_outputs)]
            ordered = []
            for bucket in (clean_entries, other_entries):
                by_group = {}
                for entry in bucket:
                    by_group.setdefault(entry[0]["sample_id"], []).append(entry)
                while any(by_group.values()):
                    for sid in list(by_group.keys()):
                        if by_group[sid]:
                            ordered.append(by_group[sid].pop(0))
            chosen = ordered[:max_fallback_siblings]

    plan_by_branch = {
        b["branch_id"]: (script, event, scope, mode)
        for (_t, _g, b, script, event, scope, mode) in chosen
    }
    return plan_by_branch, selection_mode, total_pool


async def collect_siblings(config, groups, tasks, batch, endpoints, pool, episode, *, trial=None, isolated_outputs=False):
    from .openai_actors import episode_models
    from .local_docker_transport import collect_native_branch

    scripts = data(config)[3]
    rollout_cfg = config.get("rollout") or {}
    error_rate_threshold = float(rollout_cfg.get("sibling_error_rate_retry_threshold", 0.25))
    max_rescue_rounds = int(rollout_cfg.get("sibling_error_rate_max_rescue_rounds", 0))
    plan_by_branch, batch_selection_mode, total_eligible_candidates = _select_batch_sibling_plan(
        config, groups, tasks, scripts, isolated_outputs=isolated_outputs
    )

    def _sibling_context(task, b):
        picked = plan_by_branch.get(b["branch_id"])
        if picked is None:
            return None
        script, event, scope, sel_mode = picked
        parent = Path(b["_branch_directory"])
        bid = b["branch_id"] + "-sibling"
        branch_dir = parent.parent
        if isolated_outputs:
            branch_dir = Path(batch) / task["sample_id"] / parent.parent.name
            if branch_dir.resolve() == parent.parent.resolve():
                raise ValueError("Isolated Sibling output overlaps its parent")
        directory = branch_dir / "sibling" / parent.name
        if trial is not None:
            if not trial.isdecimal():
                raise ValueError("Invalid isolated Sibling trial number")
            directory = directory / ("trial-" + trial)
        return script, event, scope, sel_mode, parent, bid, directory

    async def one(task, b, *, rescue_round=0):
        ctx = _sibling_context(task, b)
        if ctx is None:
            return
        script, event, scope, sel_mode, parent, bid, directory = ctx
        directory.mkdir(parents=True, exist_ok=True)
        receipt = directory / "pair.json"
        terminal_source = b["task_reward"].get("training_terminal_reward_source")
        if rescue_round == 0 and receipt.exists():
            b["sibling"] = read(receipt)
            if (
                b["sibling"]["decision_id"] != event["decision_id"]
                or b["sibling"]["policy_version"] != b["policy_version"]
                or b["sibling"].get("terminal_reward_source") != terminal_source
            ):
                raise ValueError("Saved sibling belongs to a different cut, policy, or terminal reward assignment")
            return
        if (config.get("sim_backbrain") or {}).get("enabled"):
            from .sim_clock_episode import load_backend_script_for_task, run_sim_sibling_episode

            pair = dict(
                parent=b["branch_id"], policy_version=b["policy_version"], decision_id=event["decision_id"]
            )
            if terminal_source == SHARED_JOINT:
                pair["terminal_reward_source"] = SHARED_JOINT
            try:
                cfg = read(parent / "config.json") if (parent / "config.json").is_file() else dict(config)
                cfg["policy_endpoint"] = endpoints[task["policy_worker"]]
                if ((config.get("speech") or {}).get("tts_endpoints")
                        and not (config.get("speech") or {}).get("tts_router_endpoint")):
                    local_tts = config["speech"]["tts_endpoints"][task["policy_worker"]]
                    cfg["speech"] = {
                        **cfg.get("speech", {}),
                        **config["speech"],
                        "tts_endpoint": local_tts,
                        "tts_endpoints": [local_tts],
                    }
                elif config.get("speech"):
                    cfg["speech"] = {**cfg.get("speech", {}), **config["speech"]}
                d = next(d for d in b["decisions"] if d["decision_id"] == event["decision_id"])
                if (directory / "teacher.json").is_file():
                    demo = read(directory / "teacher.json")
                    bad = demo["parent_error_indices"]
                else:
                    followup_d = next(
                        (x for x in b["decisions"] if x["decision_id"] == event.get("receipt_decision_id")),
                        None,
                    )
                    demo, bad = await asyncio.to_thread(
                        correct,
                        cfg,
                        script,
                        event,
                        d,
                        scope,
                        audit_path=directory / "teacher_attempts.jsonl",
                        followup_decision=followup_d,
                    )
                    demo["parent_error_indices"] = bad
                    atomic(directory / "teacher.json", demo)
                backend_script = await asyncio.to_thread(load_backend_script_for_task, config, task["sample_id"])
                child_dir = directory / ("sim-retry-" + str(rescue_round)) if rescue_round > 0 else directory
                sib_watchdog = float((config.get("sim_backbrain") or {}).get("step_watchdog_seconds", 900))
                async with asyncio.timeout(sib_watchdog):
                    child = await run_sim_sibling_episode(
                        config=cfg,
                        task=task,
                        pred_record=script,
                        backend_script=backend_script,
                        parent_branch=b,
                        error_decision_id=event["decision_id"],
                        teacher_demo=demo,
                        sibling_dir=child_dir,
                        policy_endpoint=endpoints[task["policy_worker"]],
                    )
                proof = read(child_dir / "injection.json")
                configure_multitask_terminal_reward(config, script, child)
                outcomes = native_outcomes(script, child)
                if not all(t in outcomes for t in scope):
                    raise ValueError("Simulated sibling subtask acceptance unavailable")
                cut_seq = d["input_event"]["delivery_seq"]
                suffix = [dec for dec in child["decisions"] if dec["input_event"]["delivery_seq"] > cut_seq]
                if child["task_reward"].get("training_terminal_reward_source") == SHARED_JOINT:
                    seen = set()
                    for decision in child["decisions"]:
                        if decision["input_event"]["source"] == "user":
                            node = bind(script, decision, child_dir, seen)
                            if node:
                                decision["input_event"]["task_scope"] = node["task_scope"]
                pair.update(
                    status="valid",
                    teacher=demo,
                    error_indices=bad,
                    decisions=suffix,
                    compared_tasks=scope,
                    flipped_tasks=[t for t in scope if outcomes[t] == 1],
                    outcomes=outcomes,
                    restore_proof=proof,
                    nex_containers_used=0,
                )
            except Exception as e:
                pair.update(status="invalid", reason=type(e).__name__ + ": " + str(e)[:500])
            atomic(receipt, pair)
            b["sibling"] = pair
            return

        cfg = read(parent / "config.json")
        raw_scratch = _existing_parent_slot(cfg, parent) if isolated_outputs else slot(cfg, parent)
        scratch = _resolve_cut_folder(raw_scratch, event["decision_id"])
        pair = dict(
            parent=b["branch_id"],
            policy_version=b["policy_version"],
            decision_id=event["decision_id"],
            selection_mode=sel_mode,
        )
        if terminal_source == SHARED_JOINT:
            pair["terminal_reward_source"] = SHARED_JOINT
        rescue_attempt_name = None
        if rescue_round > 0:
            rescue_attempt_name = _next_sibling_retry_name(directory)
            prev_reason = str((b.get("sibling") or {}).get("reason") or "")
            append(
                directory / "sibling_rescue_retries.jsonl",
                dict(
                    round=rescue_round,
                    attempt=rescue_attempt_name,
                    previous_reason=prev_reason,
                    priority_over_wall_clock=True,
                    at=time.time(),
                ),
            )
        try:
            if not (scratch / "cut.json").exists():
                if (scratch / "cut_unavailable.json").is_file():
                    raise ValueError(read(scratch / "cut_unavailable.json")["reason"])
                if (parent / "cut_unavailable.json").is_file():
                    raise ValueError(read(parent / "cut_unavailable.json")["reason"])
            cut = read(scratch / "cut.json")
            if cut.get("recovery_issues"):
                raise ValueError("; ".join(cut["recovery_issues"]))
            if (
                cut["decision_id"] != event["decision_id"]
                or not (scratch / "docker/archive.json").is_file()
            ):
                raise ValueError("No complete pre-dispatch Docker snapshot for selected failed task")
            d = next(d for d in b["decisions"] if d["decision_id"] == event["decision_id"])
            if (directory / "teacher.json").is_file():
                demo = read(directory / "teacher.json")
                bad = demo["parent_error_indices"]
                if demo["prefix"] != d["prefix"]:
                    raise ValueError("Saved teacher cut differs")
            else:
                followup_d = next(
                    (x for x in b["decisions"] if x["decision_id"] == event.get("receipt_decision_id")),
                    None,
                )
                demo, bad = await asyncio.to_thread(
                    correct,
                    cfg,
                    script,
                    event,
                    d,
                    scope,
                    audit_path=directory / "teacher_attempts.jsonl",
                    followup_decision=followup_d,
                )
                demo["parent_error_indices"] = bad
                atomic(directory / "teacher.json", demo)
            cfg = {
                **cfg,
                "sibling_cut": str(scratch),
                "sibling_teacher": str(directory / "teacher.json"),
                "policy_endpoint": endpoints[task["policy_worker"]],
            }
            if rescue_round > 0:
                # Vary only post-injection policy sampling on rescue retries so a bad
                # sampling draw (e.g., incomplete_generation) is not repeated identically,
                # while keeping b["seed"] unchanged for pre-cut deterministic UUID replay.
                cfg["sibling_sampling_seed_salt"] = rescue_round
            seed = b["seed"]
            # High-priority rescue rounds (>=25% step error rate) override the 60-minute
            # wall-clock cap while retaining the 300s no-progress deadlock watchdog.
            if rescue_round > 0:
                wall_clock_limit = None
                sibling_deadline = None
            else:
                from .run import branch_wall_clock_for_task
                wall_clock_limit = branch_wall_clock_for_task(cfg, task)
                sibling_deadline = (time.monotonic() + float(wall_clock_limit)) if wall_clock_limit is not None else None

            async def execute(child_dir):
                from .local_docker_transport import BranchWallClockTimeout

                async def run(box):
                    return await episode(
                        box, config=cfg, task=task, directory=child_dir, group_directory=parent.parents[1],
                        seed=seed, branch_id=bid, actor_models=await asyncio.to_thread(episode_models, cfg, task),
                    )

                lease = child_dir / "NEX_INSTANCE.json"
                if lease.is_file():
                    record = read(lease)
                    if record["cleanup"] != "confirmed" or record["branch_id"] != bid:
                        raise RuntimeError("Sibling lease needs reconciliation: " + str(lease))
                    accepted = child_dir / "NEX_ACCEPTANCE.json"
                    if not accepted.exists():
                        if (child_dir / "WALL_CLOCK_TIMEOUT.json").is_file():
                            raise BranchWallClockTimeout("Native sibling exceeded the branch wall-clock timeout")
                        if (child_dir / "NO_PROGRESS_TIMEOUT.json").is_file():
                            raise TimeoutError("Native sibling exceeded the no-progress timeout")
                        if (child_dir / "FAILED.json").is_file():
                            raise RuntimeError("Native collector exited before acceptance; see " + str(child_dir))
                        raise ValueError("Saved Sibling lease has no native acceptance")
                    child = read(child_dir / "branch.json")
                    acceptance = read(accepted)
                    if (child["branch_id"] != bid or acceptance["branch_id"] != bid
                            or acceptance["sandbox_id"] != record["sandbox_id"]):
                        raise ValueError("Saved Sibling lease differs")
                else:
                    child = await collect_native_branch(
                        pool, child_dir, bid, run, no_progress_seconds=cfg["rollout"]["no_progress_seconds"],
                        docker_memory=cfg["nex"].get("docker_memory_by_source", {}).get(task["source"]),
                        deadline=sibling_deadline, wall_clock_limit_seconds=wall_clock_limit,
                    )
                if child.get('status') != 'complete' or not (child_dir / 'injection.json').is_file():
                    from .io import rows
                    events = child_dir / 'attempt/private_trace/events.jsonl'
                    detail = next((e.get('message') for e in reversed(list(rows(events)))
                                   if e.get('event_type') == 'frontend_error'), None) if events.is_file() else None
                    message = f"Native Sibling {child.get('status')}: {detail or child.get('termination')}"
                    if (child.get("status") in {"technical_failed", "worker_failed"}
                            and any(term in message.lower() for term in ("timed out", "connection reset by peer",
                                                                       "connection refused", "broken pipe"))):
                        raise ConnectionError(message)
                    raise ValueError(message)
                return child

            if rescue_round > 0:
                child_dir = directory / rescue_attempt_name
                child = await execute(child_dir)
            else:
                identity = dict(branch_id=bid, decision_id=cut["decision_id"], cut_hash=canonical_hash(cut),
                                archive=read(scratch / "docker/archive.json")["sha256"], teacher=canonical_hash(demo),
                                policy_version=b["policy_version"], seed=seed)
                sib_retries = int(rollout_cfg.get("sibling_technical_retries", cfg["rollout"].get("sibling_technical_retries", 0)))
                child, child_dir = await _run_sibling_native(
                    directory, identity, execute, retries=sib_retries,
                    deadline=sibling_deadline)
            proof = read(child_dir / "injection.json")
            if (
                proof["teacher_hash"] != canonical_hash(demo)
                or child["environment_version"] != b["environment_version"]
                or child["policy_version"] != b["policy_version"]
            ):
                raise ValueError("Sibling environment, action or policy mismatch")
            configure_multitask_terminal_reward(config, script, child)
            outcomes = native_outcomes(script, child)
            if not all(t in outcomes for t in scope):
                raise ValueError("Sibling native subtask acceptance unavailable")
            suffix = [d for d in child["decisions"] if d["input_event"]["delivery_seq"] > cut["seq"]]
            if child["task_reward"].get("training_terminal_reward_source") == SHARED_JOINT:
                # Attribute suffix decisions only to subtasks identified by an actual delivery.
                seen = set()
                for decision in child["decisions"]:
                    if decision["input_event"]["source"] == "user":
                        node = bind(script, decision, child_dir, seen)
                        if node:
                            decision["input_event"]["task_scope"] = node["task_scope"]
            pair.update(
                status="valid",
                teacher=demo,
                error_indices=bad,
                decisions=suffix,
                compared_tasks=scope,
                flipped_tasks=[t for t in scope if outcomes[t] == 1],
                outcomes=outcomes,
                restore_proof=proof,
            )
        except Exception as e:
            for path in _sibling_lease_paths(directory):
                if path.exists() and read(path)["cleanup"] != "confirmed":
                    raise
            pair.update(status="invalid", reason=type(e).__name__ + ": " + str(e)[:500])
        if rescue_round > 0:
            pair["native_attempt"] = rescue_attempt_name
            pair["rescue_round"] = rescue_round
        elif (directory / "NATIVE_RETRY.json").is_file():
            pair["native_attempt"] = "native-retry-1"
        atomic(receipt, pair)
        b["sibling"] = pair

    async def group(task, g):
        if g.get("mode") != "turn":
            return
        async with asyncio.TaskGroup() as jobs:
            for b in g["branches"]:
                jobs.create_task(one(task, b, rescue_round=0))
        atomic(Path(batch) / task["sample_id"] / "group.scored.json", g)

    async with asyncio.TaskGroup() as jobs:
        for t, g in zip(tasks, groups, strict=True):
            jobs.create_task(group(t, g))

    # Step-level error-rate monitoring & high-priority rescue loop (priority > 60min).
    candidates = [
        (t, g, b)
        for t, g in zip(tasks, groups, strict=True)
        if g.get("mode") == "turn"
        for b in g["branches"]
        if b.get("sibling") is not None
    ]
    total = len(candidates)

    def _snapshot(round_idx, retried_ids=None):
        valid_n = sum(1 for _, _, b in candidates if (b.get("sibling") or {}).get("status") == "valid")
        invalid_n = total - valid_n
        rate = (invalid_n / total) if total else 0.0
        row = dict(
            round=round_idx,
            total=total,
            valid=valid_n,
            invalid=invalid_n,
            error_rate=rate,
        )
        if retried_ids is not None:
            row["retried_parents"] = retried_ids
        return row

    rounds_log = [_snapshot(0)]
    initial_rate = rounds_log[0]["error_rate"]
    rescue_round = 0
    stop_reason = "no_siblings" if total == 0 else ("below_threshold" if initial_rate < error_rate_threshold else None)

    while total > 0 and rounds_log[-1]["error_rate"] >= error_rate_threshold and rescue_round < max_rescue_rounds:
        to_retry = []
        for t, g, b in candidates:
            pair = b.get("sibling") or {}
            if pair.get("status") == "valid":
                continue
            ctx = _sibling_context(t, b)
            if ctx is None:
                continue
            _, event, _, _sel_mode, parent, _, directory = ctx
            scratch = _resolve_cut_folder(slot(read(parent / "config.json"), parent), event["decision_id"])
            if _is_rescue_retryable(directory, scratch, event, pair):
                to_retry.append((t, g, b))
        if not to_retry:
            stop_reason = "no_retryable_siblings"
            break
        rescue_round += 1
        retried_ids = [b["branch_id"] for _, _, b in to_retry]
        print(
            json.dumps(
                {
                    "stage": "sibling_rescue_round_start",
                    "batch": Path(batch).name,
                    "round": rescue_round,
                    "max_rescue_rounds": max_rescue_rounds,
                    "threshold": error_rate_threshold,
                    "current_error_rate": rounds_log[-1]["error_rate"],
                    "retrying_count": len(to_retry),
                    "retrying_parents": retried_ids,
                    "priority_over_wall_clock": True,
                }
            ),
            flush=True,
        )
        async with asyncio.TaskGroup() as jobs:
            for t, _, b in to_retry:
                jobs.create_task(one(t, b, rescue_round=rescue_round))
        touched = {}
        for t, g, _ in to_retry:
            touched[t["sample_id"]] = g
        for sample_id, g in touched.items():
            atomic(Path(batch) / sample_id / "group.scored.json", g)
        rounds_log.append(_snapshot(rescue_round, retried_ids=retried_ids))
        if rounds_log[-1]["error_rate"] < error_rate_threshold:
            stop_reason = "below_threshold"
            break

    if stop_reason is None:
        stop_reason = "below_threshold" if rounds_log[-1]["error_rate"] < error_rate_threshold else "max_rescue_rounds_exhausted"

    final = rounds_log[-1]
    alert = bool(total > 0 and final["error_rate"] >= error_rate_threshold)
    audit_payload = dict(
        batch=Path(batch).name,
        selection_mode=batch_selection_mode,
        eligible_candidates_before_cap=total_eligible_candidates,
        max_fallback_siblings_per_batch=int(rollout_cfg.get("max_fallback_siblings_per_batch", rollout_cfg.get("max_siblings_per_batch", 8))),
        sibling_technical_retries=int(rollout_cfg.get("sibling_technical_retries", 0)),
        threshold=error_rate_threshold,
        max_rescue_rounds=max_rescue_rounds,
        total_siblings=total,
        initial_error_rate=initial_rate,
        final_valid=final["valid"],
        final_invalid=final["invalid"],
        final_error_rate=final["error_rate"],
        rescue_rounds_executed=rescue_round,
        stop_reason=stop_reason,
        alert_still_above_threshold=alert,
        rounds=rounds_log,
        remaining_invalid=[
            dict(parent=b["branch_id"], reason=(b.get("sibling") or {}).get("reason"))
            for _, _, b in candidates
            if (b.get("sibling") or {}).get("status") != "valid"
        ],
    )
    audit_name = "SIBLING_RETRY_AUDIT.json" if trial is None else f"SIBLING_RETRY_AUDIT.trial-{trial}.json"
    atomic(Path(batch) / audit_name, audit_payload)
    log_event = {"stage": "sibling_error_rate_audit", **audit_payload}
    if alert:
        log_event["alert"] = "SIBLING_ERROR_RATE_STILL_AT_OR_ABOVE_THRESHOLD"
    print(json.dumps(log_event), flush=True)

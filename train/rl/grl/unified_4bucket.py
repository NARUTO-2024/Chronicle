"""Unified 4-bucket 150-step post-SFT RL curriculum, collectors, and advantage exporters.

Buckets (8 GPUs x bs=1 per step, randomly shuffled without fixed switching cycles):
  - e2e         : 75 steps (600 samples: 450 single-task + 150 multi-task w/ T1/T2 predicates & chitchat)
  - single_step : 25 steps (200 samples: 75 chat + 75 tool_use + 30 backbrain_exec_request + 20 backbrain_other)
  - duplex      : 25 steps (200 samples: 100 nvidia_tool + 100 interact_full_duplex)
  - kaiyuan_qa  : 25 steps (200 samples: 200 kaiyuan audio QA w/ pure turn-base sys)
"""
from __future__ import annotations

import asyncio
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import fmean, pstdev
from urllib.error import HTTPError

from .contracts import canonical_hash, prefix_fingerprint
from .io import post_json, read, rows, sha256_file, write_new
from .render import history_sample

MODE = "unified_4bucket_150_v1"
BUCKET_MODES = ("e2e", "single_step", "duplex", "kaiyuan_qa")
ALL_BUCKET_MODES = ("e2e", "e2e_venus", "single_step", "single_step_venus", "duplex", "kaiyuan_qa")
SINGLE_STEP_REWARD_VERSION = "unified_single_step_group_relative_v1"
KAIYUAN_QA_REWARD_VERSION = "unified_kaiyuan_qa_audio_v1"


@lru_cache(maxsize=4)
def load_release(
    root: str,
    manifest_sha256: str,
    schedule_rel: str = "schedule/rl_schedule_150steps.json",
    expected_samples: tuple[tuple[str, int], ...] = (
        ("e2e", 600),
        ("single_step", 200),
        ("duplex", 200),
        ("kaiyuan_qa", 200),
    ),
):
    base = Path(root)
    manifest_path = base / "manifest.json"
    if sha256_file(manifest_path) != manifest_sha256:
        raise ValueError(f"Unified 4-bucket RL manifest changed: {manifest_path}")
    manifest = read(manifest_path)
    hashes = {f["path"]: f["sha256"] for f in manifest["files"]}
    exp_map = dict(expected_samples)
    required = (
        "runtime/e2e_tasks.jsonl",
        "private/e2e_predicates.jsonl",
        "public/single_step.jsonl",
        "private/single_step_grading.jsonl",
        "duplex/tasks.jsonl",
        "public/kaiyuan_qa.jsonl",
        "private/kaiyuan_qa_grading.jsonl",
        schedule_rel,
    )
    for rel in required:
        if rel not in hashes or sha256_file(base / rel) != hashes[rel]:
            raise ValueError(f"Unified 4-bucket RL release file changed or missing: {rel}")

    e2e_tasks = {r["sample_id"]: r for r in rows(base / "runtime/e2e_tasks.jsonl")}
    e2e_preds = {r["sample_id"]: r for r in rows(base / "private/e2e_predicates.jsonl")}
    st_pub = {r["sample_id"]: r for r in rows(base / "public/single_step.jsonl")}
    st_grd = {r["sample_id"]: r for r in rows(base / "private/single_step_grading.jsonl")}
    dp_tasks = {r["sample_id"]: r for r in rows(base / "duplex/tasks.jsonl")}
    ky_pub = {r["sample_id"]: r for r in rows(base / "public/kaiyuan_qa.jsonl")}
    ky_grd = {r["sample_id"]: r for r in rows(base / "private/kaiyuan_qa_grading.jsonl")}
    schedule = read(base / schedule_rel)

    exp_e2e = exp_map.get("e2e", 0) + exp_map.get("e2e_venus", 0)
    exp_st = exp_map.get("single_step", 0) + exp_map.get("single_step_venus", 0)
    if e2e_tasks.keys() != e2e_preds.keys() or len(e2e_tasks) != exp_e2e:
        raise ValueError(f"Expected {exp_e2e} aligned E2E tasks and predicates, got {len(e2e_tasks)}")
    if st_pub.keys() != st_grd.keys() or len(st_pub) != exp_st:
        raise ValueError(f"Expected {exp_st} aligned single_step samples and gradings, got {len(st_pub)}")
    if len(dp_tasks) != exp_map["duplex"]:
        raise ValueError(f"Expected {exp_map['duplex']} duplex samples, got {len(dp_tasks)}")
    if ky_pub.keys() != ky_grd.keys() or len(ky_pub) != exp_map["kaiyuan_qa"]:
        raise ValueError(f"Expected {exp_map['kaiyuan_qa']} aligned kaiyuan_qa samples and gradings, got {len(ky_pub)}")
    return {
        "manifest": manifest,
        "e2e_tasks": e2e_tasks,
        "e2e_predicates": e2e_preds,
        "single_step_public": st_pub,
        "single_step_grading": st_grd,
        "duplex_tasks": dp_tasks,
        "kaiyuan_qa_public": ky_pub,
        "kaiyuan_qa_grading": ky_grd,
        "schedule": schedule,
    }


def release_for_config(config: dict) -> dict:
    spec = config["unified_4bucket"]
    data_root = Path(spec["data_root"])
    sched_p = Path(spec.get("schedule_path") or (data_root / "schedule/rl_schedule_150steps.json"))
    schedule_rel = str(sched_p.relative_to(data_root)) if sched_p.is_relative_to(data_root) else "schedule/rl_schedule_150steps.json"
    bs = spec.get("bucket_samples") or {"e2e": 600, "single_step": 200, "duplex": 200, "kaiyuan_qa": 200}
    expected_samples = tuple(sorted((k, int(bs[k])) for k in ALL_BUCKET_MODES if k in bs))
    return load_release(
        str(data_root),
        spec["manifest_sha256"],
        schedule_rel=schedule_rel,
        expected_samples=expected_samples,
    )


def schedule_for_run(config: dict):
    rel = release_for_config(config)
    spec = config["unified_4bucket"]
    schedule = rel["schedule"]
    steps = schedule["steps"]
    expected = {k: int(v) for k, v in (spec.get("bucket_steps") or {"e2e": 75, "single_step": 25, "duplex": 25, "kaiyuan_qa": 25}).items()}
    total_steps = sum(expected.values())
    if len(steps) != total_steps:
        raise ValueError(f"Expected {total_steps} steps in unified_4bucket schedule, got {len(steps)}")
    counts = Counter(s["bucket"] for s in steps)
    if dict(counts) != expected:
        raise ValueError(f"Unified 4-bucket step counts mismatch: {dict(counts)} != {expected}")
    expected_weights = {k: int(v) for k, v in (spec.get("bucket_weights") or {"e2e": 3, "single_step": 1, "duplex": 1, "kaiyuan_qa": 1}).items()}
    if schedule.get("sampling_policy") != "weighted_until_exhausted_v1" or schedule.get("bucket_weights") != expected_weights:
        raise ValueError(f"Unified 4-bucket schedule must use weighted_until_exhausted_v1 with {expected_weights} weights")
    audit = {
        "version": MODE,
        "sampling_policy": schedule["sampling_policy"],
        "bucket_weights": schedule["bucket_weights"],
        "exclude_exhausted_buckets": bool(schedule.get("exclude_exhausted_buckets", True)),
        "bucket_exhaustion_step": schedule.get("bucket_exhaustion_step", {}),
        "steps": steps,
        "manifest_sha256": config["unified_4bucket"]["manifest_sha256"],
        "schedule_hash": schedule["schedule_hash"],
        "updates": dict(counts),
        "e2e_multitask_per_step_histogram": schedule.get("e2e_multitask_per_step_histogram", {}),
    }
    return [t for s in steps for t in s["tasks"]], audit


def score_single_step_tool(result: dict, calls: list[dict], trace: list[dict], *, declared_business: set[str]) -> float:
    """Compute a strictly ordered, anti-hackable score in [0, 1] for single-step business tool_use.

    Preserves exact binary acceptance (`y = int(result["passed"])`) while preventing
    all-zero gradient starvation when some branches invoke valid declared business tools
    and others refuse or wrongly delegate to backbrain.
    Hierarchy:
      1.00 : passed (exact tool_effect AND reply_correct)
      0.60 : exact tool_effect achieved, reply imperfect
      0.50 : >=1 valid declared business tool call w/ non-error receipt (0 bad/delegation calls) AND reply_correct
      0.25 : >=1 valid declared business tool call w/ non-error receipt (0 bad/delegation calls)
      0.00 : no valid business tool call, delegation/undeclared call, or tool execution error
    """
    if result.get("passed"):
        return 1.0
    if result.get("tool_effect"):
        return 0.6
    if not calls or not trace:
        return 0.0
    if any(c.get("name") not in declared_business for c in calls):
        return 0.0
    has_valid_receipt = any("receipt" in obs and "error" not in obs for obs in trace)
    has_error = any("error" in obs for obs in trace)
    if has_valid_receipt and not has_error:
        return 0.5 if result.get("reply_correct") else 0.25
    return 0.0


def score_single_step_qa(reward: dict) -> float:
    """Compute score in [0, 1] for single-step contextual chat/QA.

    Wrong factual answers strictly stay 0.0 so a wrong answer never receives positive reward.
    """
    y = int(reward.get("y") or 0)
    if y == 1:
        return 1.0
    ev = reward.get("evidence") or {}
    if ev.get("answer_correct") == 1:
        return 0.25
    return 0.0


def resolve_single_step_system_prompt(item: dict, config: dict) -> str:
    """Resolve Bucket 2 (single_step / single_step_venus) system prompt."""
    base = (item.get("system_prompt") or "").strip()
    if item.get("bucket") == "single_step_venus" or item.get("default_harness") == "realtime_venus":
        return base
    suffix = (config.get("single_step_system_prompt_suffix") or "").strip()
    if suffix and suffix not in base:
        return base + "\n\n" + suffix
    return base


async def collect_single_step(config, task, directory, endpoints, *, policy_version, batch_id):
    """Collect fresh candidates for Bucket 2 (chat / tool_use / backbrain single-step actions)."""
    from data.predicate_sibling_20261204 import dataset as ps_dataset
    from .contextual_turn import evaluate_qa, evaluate_sft, exclusive, grade_business, judge_json, prepare_business
    from .judge import backend
    from .predicate_teacher import grader

    rel = release_for_config(config)
    sid = task["sample_id"]
    item = rel["single_step_public"][sid]
    ref = rel["single_step_grading"][sid]
    is_sft = item["pool"] == "sft"
    judge = grader(config) if is_sft else backend(config["judge"])

    if item["pool"] == "tool":
        await asyncio.to_thread(prepare_business, config)

    is_venus = (
        item.get("bucket") == "single_step_venus"
        or item.get("default_harness") == "realtime_venus"
        or task.get("bucket") == "single_step_venus"
        or task.get("harness") == "realtime_venus"
    )
    # Use our unified SFT-aligned system prompt & canonical tools directly from the curated item!
    visible_messages = [
        {k: v for k, v in m.items() if k not in ("audio", "audio_abs_path")}
        for m in item["messages"]
    ]
    tools = [] if is_venus else (list(item["default_harness"]["tools"]) + list(item.get("business_tools", [])))
    system_prompt = resolve_single_step_system_prompt(item, config)
    audio = {
        i: {"path": m["audio_abs_path"]}
        for i, m in enumerate(item["messages"])
        if "audio_abs_path" in m
    }

    group = batch_id + "-" + sid
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ep = endpoints[task["policy_worker"]]
    declared_business = {t["function"]["name"] for t in item.get("business_tools", [])}

    def binary(messages):
        return judge_json(judge, messages)

    async def branch(index: int):
        bid = group + "-b" + str(index)
        dest = directory / f"branch-{index}.json"
        if dest.is_file():
            saved = read(dest)
            if (saved["branch_id"], saved["policy_version"], saved["task_hash"]) != (
                bid,
                policy_version,
                canonical_hash(task),
            ):
                raise ValueError("Single-step branch resume mismatch")
            return saved

        visible = list(visible_messages)
        actions, calls, reply, trace = [], [], [], []
        trial = (
            await asyncio.to_thread(exclusive, ps_dataset.business_trial, ref)
            if item["pool"] == "tool"
            else None
        )
        try:
            for step in range(config["rollout"]["max_model_steps"]):
                ident = f"{bid}-d{step}"
                sample = history_sample(visible, system_prompt, tools, audio, sample_id=ident)
                prefix = await asyncio.to_thread(post_json, ep + "/prefix", {"sample": sample})
                if prefix["policy_version"] != policy_version:
                    raise ValueError("Stale prefix")
                c = await asyncio.to_thread(
                    post_json,
                    ep + "/sample",
                    {
                        **prefix,
                        "decision_id": ident,
                        "candidate_id": ident,
                        "index": index,
                        "seed": int(canonical_hash([config["seed"], ident])[:15], 16),
                        "sampling": config["sampling"],
                    },
                )
                if (
                    c.get("policy_version") != policy_version
                    or c.get("prefix_hash") != prefix["prefix_hash"]
                    or (c.get("status") != "context_exhausted" and c.get("sampling") != config["sampling"])
                ):
                    raise ValueError("Incomplete or stale single-step action")
                if not c.get("generation_complete"):
                    if (
                        config.get("penalize_incomplete_generation", True)
                        and c.get("status") == "incomplete_generation"
                        and c.get("token_ids")
                        and c.get("old_logprobs")
                    ):
                        actions.append(
                            {
                                "chunk": step,
                                "token_ids": c["token_ids"],
                                "old_logprobs": c["old_logprobs"],
                                "prefix": prefix["prefix"],
                            }
                        )
                        reward = {
                            "status": "valid",
                            "y": 0,
                            "score": 0.0,
                            "reason": "incomplete_generation_penalized",
                            "token_count": len(c["token_ids"]),
                        }
                    else:
                        reward = {
                            "status": "infrastructure_error",
                            "y": None,
                            "reason": c.get("stop_reason") or c.get("status") or "incomplete_generation",
                            "token_count": len(c.get("token_ids") or ()),
                        }
                    break
                actions.append(
                    {
                        "chunk": step,
                        "token_ids": c["token_ids"],
                        "old_logprobs": c["old_logprobs"],
                        "prefix": prefix["prefix"],
                    }
                )
                visible.extend(c["output"])
                current = []
                for part in c["output"]:
                    if part["type"] == "message":
                        reply.extend(x["text"] for x in part["content"] if x.get("type") == "output_text")
                    if part["type"] == "function_call":
                        try:
                            args = (
                                json.loads(part["arguments"])
                                if isinstance(part["arguments"], str)
                                else part["arguments"]
                            )
                        except ValueError:
                            args = None
                        call = {"name": part["name"], "arguments": args}
                        calls.append(call)
                        current.append((part["call_id"], call))
                if is_venus:
                    from .venus_runtime import (
                        VenusRLMidbrainAdapter,
                        compute_venus_single_step_reward,
                        parse_venus_turn,
                        venus_judge_protocol_notes,
                    )
                    raw_out = str(c.get("raw_text") or "\n".join(reply))
                    parsed = parse_venus_turn(raw_out)
                    native_matched = None
                    midbrain_trace = None

                    if item["pool"] == "tool" and parsed["has_delegate"] and parsed["protocol_valid"] and trial is not None:
                        adapter = VenusRLMidbrainAdapter(multi_task=False)

                        def _exec_skill(cap_name: str, cap_args: dict):
                            call_obj = {"name": cap_name, "arguments": cap_args}
                            calls.append(call_obj)
                            try:
                                out_val = trial.call(cap_name, cap_args)
                            except Exception as exc:
                                out_val = {"error": str(exc)}
                            trace.append({"name": cap_name, "arguments": cap_args, "output": out_val})
                            return out_val if isinstance(out_val, dict) else {"result": out_val}

                        midbrain_trace = await asyncio.to_thread(
                            adapter.route_delegate,
                            parsed["delegate_text"],
                            business_tools=item.get("business_tools", []),
                            execute_skill=_exec_skill,
                            domain_policy=str(item.get("instance_instructions") or ""),
                        )
                        if midbrain_trace.get("backend_message"):
                            visible.append({"role": "user", "content": midbrain_trace["backend_message"]})
                            # One follow-up spoken reply after <backend> receipt
                            if step + 1 < config["rollout"]["max_model_steps"]:
                                ident2 = f"{bid}-d{step + 1}"
                                s2 = history_sample(visible, system_prompt, [], audio, sample_id=ident2)
                                p2 = await asyncio.to_thread(post_json, ep + "/prefix", {"sample": s2})
                                c2 = await asyncio.to_thread(
                                    post_json,
                                    ep + "/sample",
                                    {
                                        **p2,
                                        "decision_id": ident2,
                                        "candidate_id": ident2,
                                        "index": index,
                                        "seed": int(canonical_hash([config["seed"], ident2])[:15], 16),
                                        "sampling": config["sampling"],
                                    },
                                )
                                if c2.get("generation_complete"):
                                    actions.append(
                                        {
                                            "chunk": step + 1,
                                            "token_ids": c2["token_ids"],
                                            "old_logprobs": c2["old_logprobs"],
                                            "prefix": p2["prefix"],
                                        }
                                    )
                                    for pt in c2.get("output") or []:
                                        if pt.get("type") == "message":
                                            reply.extend(x["text"] for x in pt.get("content", []) if x.get("type") == "output_text")
                        try:
                            res_biz = await asyncio.to_thread(
                                grade_business, ref, calls, "\n".join(reply), lambda _pkt: 1
                            )
                            native_matched = bool(res_biz.get("tool_effect"))
                        except Exception:
                            native_matched = False

                    judge_packet = {
                        "protocol": "realtime_venus",
                        "protocol_notes": venus_judge_protocol_notes(),
                        "subtype": item.get("subtype"),
                        "conversation_history": visible_messages[-8:],
                        "reference_target": ref,
                        "frontbrain_public_reply": parsed["public_reply"] or "\n".join(reply),
                        "frontbrain_delegate": parsed["delegate_text"],
                        "has_delegate": parsed["has_delegate"],
                        "protocol_valid": parsed["protocol_valid"],
                        "violations": parsed["violations"],
                        "midbrain_executed_calls": calls,
                    }
                    judge_sys = (
                        "You are an impartial WavAgentBench evaluator grading a Realtime-Venus frontbrain turn. "
                        "Evaluate strictly from macro intent, factual accuracy, and the Realtime-Venus protocol "
                        "(NO Gander function names required). Return strict JSON with integer 0/1 scores: "
                        '{"output_mode": 0|1, "delegation_content": 0|1, "reply_quality": 0|1, "persona_consistency": 0|1, "evidence": "..."}.'
                    )
                    verdict = await asyncio.to_thread(
                        binary,
                        [
                            {"role": "system", "content": judge_sys},
                            {"role": "user", "content": json.dumps(judge_packet, ensure_ascii=False)},
                        ],
                    )
                    if not isinstance(verdict, dict):
                        verdict = {}
                    v_score = compute_venus_single_step_reward(
                        subtype=str(item.get("subtype") or "chat"),
                        parsed_turn=parsed,
                        verdict=verdict,
                        native_matched=native_matched,
                    )
                    reward = {
                        "status": "valid",
                        "y": float(v_score),
                        "score": float(v_score),
                        "venus_verdict": verdict,
                        "native_matched": native_matched,
                        "midbrain_trace": midbrain_trace,
                    }
                    break
                if is_sft:
                    reward = await asyncio.to_thread(
                        evaluate_sft, judge, item, ref, calls, "\n".join(reply),
                        retries=config["judge"].get("retries", 0),
                    )
                    if reward.get("status") == "valid" and "score" in reward:
                        reward["y"] = float(reward["score"])
                    break
                if item["pool"] == "qa":
                    reward = await asyncio.to_thread(
                        evaluate_qa, judge, item, ref, calls, "\n".join(reply),
                        retries=config["judge"].get("retries", 0),
                    )
                    if reward.get("status") == "valid" and reward.get("y") is not None:
                        reward["score"] = score_single_step_qa(reward)
                    break
                if not current:
                    from .openai_retry import Exhausted

                    errors = []

                    class GraderUnavailable(Exception):
                        pass

                    def grade_reply(packet):
                        messages = [
                            dict(
                                role="system",
                                content="Grade the public reply against the actual receipts and reference. Return JSON containing integer correct (0 or 1) and evidence.",
                            ),
                            dict(role="user", content=json.dumps(packet)),
                        ]
                        retries = config["judge"].get("retries", 0)
                        for attempt in range(retries + 1):
                            try:
                                msg = binary(messages)
                            except Exhausted:
                                errors.append("transport_exhausted")
                                break
                            except (KeyError, TypeError, ValueError):
                                errors.append("invalid_grader_json")
                            else:
                                score = msg.get("correct") if isinstance(msg, dict) else None
                                if type(score) is int and score in (0, 1):
                                    return score
                                errors.append("invalid_semantic_verdict")
                            if attempt == 0:
                                reminder = (
                                    " Return a JSON object with integer correct (0 or 1) "
                                    "and evidence explaining the decision."
                                )
                                messages = [
                                    {**messages[0], "content": messages[0]["content"] + reminder},
                                    *messages[1:],
                                ]
                        raise GraderUnavailable

                    try:
                        result = await asyncio.to_thread(
                            grade_business, ref, calls, "\n".join(reply), grade_reply
                        )
                    except GraderUnavailable:
                        reward = {"status": "judge_unavailable", "y": None, "attempt_errors": errors}
                        break
                    if not result["valid"]:
                        raise ValueError("Business outcome unavailable")
                    tool_score = score_single_step_tool(
                        result, calls, trace, declared_business=declared_business
                    )
                    reward = {
                        "status": "valid",
                        "y": int(result["passed"]),
                        "score": tool_score,
                        "evidence": result,
                    }
                    if errors:
                        reward["attempt_errors"] = errors
                    break
                if any(call["name"] not in declared_business for _, call in current):
                    reward = {"status": "valid", "y": 0, "score": 0.0, "reason": "delegation_or_undeclared_tool"}
                    break
                for cid, call in current:
                    try:
                        answer = await asyncio.to_thread(
                            exclusive, trial.call, call["name"], call["arguments"]
                        )
                        observed = {**call, "receipt": answer}
                    except (TypeError, KeyError, ValueError, SyntaxError) as exc:
                        answer = {"error": str(exc)}
                        observed = {"name": call["name"], "error": str(exc)}
                    trace.append(observed)
                    visible.append(
                        {
                            "type": "function_call_output",
                            "call_id": cid,
                            "output": json.dumps(answer, default=str),
                        }
                    )
            else:
                reward = {"status": "valid", "y": 0, "score": 0.0, "reason": "step_limit"}
        finally:
            if trial:
                trial.close()

        result = {
            "branch_id": bid,
            "policy_version": policy_version,
            "task_hash": canonical_hash(task),
            "task_reward": reward,
            "prediction": {"policy_version": policy_version, "actions": actions},
            "calls": calls,
            "receipts": trace,
            "reply": reply,
        }
        write_new(dest, result)
        return result

    group_size = int(config["rollout"].get("single_step_group_size", config["rollout"].get("group_size", 4)))
    branches = await asyncio.gather(*(branch(i) for i in range(group_size)))
    result = {
        "group_id": group,
        "sample_id": sid,
        "policy_version": policy_version,
        "mode": "single_step",
        "subtype": item["subtype"],
        "pool": item["pool"],
        "branches": branches,
    }
    dest = directory / "group.scored.json"
    if not dest.exists():
        write_new(dest, result)
    elif read(dest) != result:
        raise ValueError("Saved single_step result changed")
    return result


async def collect_kaiyuan_qa(config, task, directory, endpoints, *, policy_version, batch_id):
    """Collect Bucket 4 (kaiyuan turn-base audio QA, pure MiniCPM-o turn-base sys, tools=[])."""
    from data.turn_based_general_v1 import qa_reward

    rel = release_for_config(config)
    sid = task["sample_id"]
    item = rel["kaiyuan_qa_public"][sid]
    ref = rel["kaiyuan_qa_grading"][sid]

    # Bucket 4 (kaiyuan_qa) is pure turn-based audio QA with NO tool definitions;
    # never append single_step_system_prompt_suffix (<tools>...) to it.
    system_prompt = (item.get("system_prompt") or "").strip()
    tools = []
    visible_messages = [{"role": "user", "content": item["user"]}]
    audio = {0: {"path": item["audio_in"]["path"]}}

    group = batch_id + "-" + sid
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ep = endpoints[task["policy_worker"]]
    stored = directory / "group.scored.json"
    if stored.is_file():
        saved = read(stored)
        if saved["group_id"] != group or saved["policy_version"] != policy_version:
            raise ValueError("Kaiyuan QA resume mismatch")
        return saved

    async def policy_call(route, payload):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + config["rollout"].get("no_progress_seconds", 120)
        retries = config["rollout"].get("technical_retries", 3)
        for attempt in range(retries + 1):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError("No policy response before idle deadline")
            try:
                async with asyncio.timeout(remaining):
                    return await asyncio.to_thread(post_json, ep + route, payload, timeout=remaining)
            except OSError as error:
                if (
                    attempt == retries
                    or loop.time() >= deadline
                    or (isinstance(error, HTTPError) and error.code < 500 and error.code not in (408, 429))
                ):
                    raise
                await asyncio.sleep(min(2**attempt, max(0, deadline - loop.time())))

    async def branch(index: int):
        bid = group + "-b" + str(index)
        dest = directory / f"branch-{index}.json"
        if dest.is_file():
            saved = read(dest)
            if (saved["branch_id"], saved["policy_version"], saved["task_hash"]) != (
                bid,
                policy_version,
                canonical_hash(task),
            ):
                raise ValueError("Kaiyuan QA branch resume mismatch")
            return saved

        ident = f"{bid}-d0"
        sample = history_sample(visible_messages, system_prompt, tools, audio, sample_id=ident)
        seed = int(canonical_hash([config["seed"], sid, index, 0])[:15], 16)
        actions = []
        reply_parts = []
        calls = []
        try:
            prefix = await policy_call("/prefix", {"sample": sample})
            if prefix["policy_version"] != policy_version:
                raise ValueError("Kaiyuan QA policy version changed")
            candidate = await policy_call(
                "/sample",
                {
                    **prefix,
                    "candidate_id": ident,
                    "decision_id": ident,
                    "index": index,
                    "seed": seed,
                    "sampling": config["sampling"],
                },
            )
        except (OSError, json.JSONDecodeError) as error:
            reward = {"status": "infrastructure_error", "y": None, "reason": type(error).__name__}
        else:
            if (
                candidate.get("policy_version") != policy_version
                or candidate.get("prefix_hash") != prefix["prefix_hash"]
            ):
                reward = {
                    "status": "infrastructure_error",
                    "y": None,
                    "reason": candidate.get("stop_reason", "stale_generation"),
                }
            elif not candidate.get("generation_complete"):
                if (
                    config.get("penalize_incomplete_generation", True)
                    and candidate.get("status") == "incomplete_generation"
                    and candidate.get("token_ids")
                    and candidate.get("old_logprobs")
                ):
                    actions.append(
                        {
                            "chunk": 0,
                            "prefix": prefix["prefix"],
                            "token_ids": candidate["token_ids"],
                            "old_logprobs": candidate["old_logprobs"],
                        }
                    )
                    reward = {
                        "status": "valid",
                        "y": 0,
                        "reason": "incomplete_generation_penalized",
                        "token_count": len(candidate["token_ids"]),
                    }
                else:
                    reward = {
                        "status": "infrastructure_error",
                        "y": None,
                        "reason": candidate.get("stop_reason", "incomplete_generation"),
                    }
            else:
                actions.append(
                    {
                        "chunk": 0,
                        "prefix": prefix["prefix"],
                        "token_ids": candidate["token_ids"],
                        "old_logprobs": candidate["old_logprobs"],
                    }
                )
                for part in candidate["output"]:
                    if part.get("type") == "message":
                        reply_parts.extend(
                            x["text"] for x in part["content"] if x.get("type") in ("text", "output_text")
                        )
                    elif part.get("type") == "function_call":
                        calls.append({"name": part["name"], "arguments": part["arguments"]})
                answer = "".join(reply_parts).strip()
                if calls:
                    reward = {"status": "valid", "y": 0, "reason": "unexpected_tool_call", "calls": calls}
                elif not answer:
                    reward = {"status": "valid", "y": 0, "reason": "empty_answer"}
                else:
                    try:
                        correct = await asyncio.to_thread(
                            qa_reward.semantic_judge, item["user"], ref["target"], answer
                        )
                        reward = {"status": "valid", "y": int(bool(correct)), "answer_correct": bool(correct)}
                    except Exception as exc:
                        reward = {"status": "judge_error", "y": None, "error_type": type(exc).__name__}

        result = {
            "branch_id": bid,
            "policy_version": policy_version,
            "task_hash": canonical_hash(task),
            "task_reward": reward,
            "reply": "".join(reply_parts),
            "calls": calls,
            "prediction": {"policy_version": policy_version, "actions": actions},
        }
        write_new(dest, result)
        return result

    group_size = int(config["rollout"].get("group_size", 4))
    branches = await asyncio.gather(*(branch(i) for i in range(group_size)))
    result = {
        "group_id": group,
        "sample_id": sid,
        "task_hash": canonical_hash(task),
        "policy_version": policy_version,
        "mode": "kaiyuan_qa",
        "branches": branches,
    }
    write_new(stored, result)
    return result


def export_group_relative_rows(
    batch: dict,
    sampling: dict,
    *,
    reward_version: str,
    g_min: int = 2,
    base_weight: float = 0.5,
    g_min_groups: int = 3,
    min_std: float = 0.10,
    adv_clip: float = 2.0,
    verify_media: bool = True,
) -> dict:
    """Export legacy_combined_v1 group-relative advantage rows with bounded advantages & G_valid/G_min damping."""
    if base_weight <= 0 or not math.isfinite(float(base_weight)):
        raise ValueError("base_weight must be positive and finite")
    if g_min_groups < 1 or min_std < 0 or adv_clip <= 0:
        raise ValueError("Invalid group-relative normalization bounds")
    version = batch["policy_version"]
    out = []
    audit = []
    groups_with_signal_by_subtype = Counter()
    rows_by_subtype = Counter()
    valid_tokens_by_subtype = Counter()

    # Pass 1: score every group and count G_valid so batch-level damping is exact.
    scored_groups = []
    for g in batch["groups"]:
        if g.get("policy_version") != version:
            raise ValueError("Mixed policy versions in unified batch")
        scored = []
        ys = []
        for b in g["branches"]:
            tr = b.get("task_reward") or {}
            if tr.get("status") != "valid":
                continue
            val = tr.get("score") if tr.get("score") is not None else tr.get("y")
            if val is None or not math.isfinite(float(val)):
                continue
            scored.append((b, float(val)))
            if tr.get("y") is not None:
                ys.append(tr.get("y"))
        values = [v for _, v in scored]
        mean_v = fmean(values) if values else None
        std_v = pstdev(values) if len(values) >= 2 else 0.0
        has_signal = len(scored) >= g_min and std_v > 1e-8
        subtype = g.get("subtype") or g.get("mode") or "unknown"
        audit.append(
            {
                "group_id": g["group_id"],
                "sample_id": g["sample_id"],
                "mode": g.get("mode"),
                "subtype": g.get("subtype"),
                "valid_branches": len(scored),
                "mean_reward": mean_v,
                "std_reward": std_v,
                "outcomes_y": ys,
                "has_signal": has_signal,
            }
        )
        if has_signal:
            groups_with_signal_by_subtype[subtype] += 1
            scored_groups.append((g, subtype, scored, mean_v, std_v))

    from .predicate_loss import (
        FORBIDDEN_TURN_BASED_PENALTY,
        FORBIDDEN_TURN_BASED_TOKEN_IDS,
        MAX_PENALIZED_FORBIDDEN_TOKENS_PER_DECISION,
    )

    g_valid = len(scored_groups)
    legacy_loss_scale = float(base_weight) * min(1.0, g_valid / float(g_min_groups)) if g_valid > 0 else 0.0
    forbidden_stats = {"rows": 0, "occurrences": 0, "penalized_tokens": 0, "token_counts": {}}
    emitted_ids = set()

    def _emit_turn_action(row_id, subtype, action, base_adv, scale_val):
        tokens = action["token_ids"]
        old = action["old_logprobs"]
        if not tokens:
            return
        if len(tokens) != len(old) or any(not math.isfinite(x) or x > 1e-5 for x in old):
            raise ValueError(f"Invalid old_logprobs in {row_id}")
        bad_indices = [i for i, tok in enumerate(tokens) if tok in FORBIDDEN_TURN_BASED_TOKEN_IDS]
        if base_adv == 0.0 and not bad_indices:
            return
        token_advs = [float(base_adv)] * len(tokens)
        if bad_indices:
            penalized = 0
            for rank, idx in enumerate(bad_indices):
                tok_key = str(tokens[idx])
                forbidden_stats["token_counts"][tok_key] = forbidden_stats["token_counts"].get(tok_key, 0) + 1
                if token_advs[idx] > 0.0:
                    token_advs[idx] = 0.0
                if rank < MAX_PENALIZED_FORBIDDEN_TOKENS_PER_DECISION:
                    token_advs[idx] = min(token_advs[idx], FORBIDDEN_TURN_BASED_PENALTY)
                    penalized += 1
            forbidden_stats["rows"] += 1
            forbidden_stats["occurrences"] += len(bad_indices)
            forbidden_stats["penalized_tokens"] += penalized
        mask = [1 if a != 0.0 else 0 for a in token_advs]
        if not any(mask):
            return
        fp = prefix_fingerprint(action["prefix"], verify_media=verify_media)
        emitted_ids.add(row_id)
        out.append(
            {
                "id": row_id,
                "policy_version": version,
                "prefix": action["prefix"],
                "prefix_hash": fp,
                "token_ids": tokens,
                "old_logprobs": old,
                "loss_mask": mask,
                "advantages": token_advs,
                "loss_version": "legacy_combined_v1",
                "reward_version": reward_version,
                "subtype": subtype,
                "legacy_loss_scale": scale_val,
                "sampling": sampling,
                "sampling_config_hash": canonical_hash(sampling),
            }
        )
        rows_by_subtype[subtype] += 1
        valid_tokens_by_subtype[subtype] += sum(mask)

    # Pass 2: emit bounded-advantage rows with verified prefixes and batch legacy_loss_scale.
    for g, subtype, scored, mean_v, std_v in scored_groups:
        denom = max(std_v, float(min_std)) + 1e-8
        for b, val in scored:
            raw_adv = (val - mean_v) / denom
            adv = max(-float(adv_clip), min(float(adv_clip), raw_adv))
            for a_idx, action in enumerate(b["prediction"]["actions"]):
                _emit_turn_action(f"{b['branch_id']}-a{a_idx}", subtype, action, adv, legacy_loss_scale)

    # Catch-all turn-based guard for zero-signal groups/branches emitting forbidden duplex tokens.
    fallback_scale = legacy_loss_scale if legacy_loss_scale > 0.0 else float(base_weight) / max(1.0, float(g_min_groups))
    for g in batch["groups"]:
        subtype = g.get("subtype") or g.get("mode") or "unknown"
        for b in g["branches"]:
            actions = (b.get("prediction") or {}).get("actions") or []
            for a_idx, action in enumerate(actions):
                row_id = f"{b['branch_id']}-a{a_idx}"
                if row_id in emitted_ids:
                    continue
                if any(tok in FORBIDDEN_TURN_BASED_TOKEN_IDS for tok in (action.get("token_ids") or [])):
                    _emit_turn_action(row_id, subtype, action, 0.0, fallback_scale)
    if out and legacy_loss_scale == 0.0:
        legacy_loss_scale = fallback_scale
    stats = {
        "mode": reward_version,
        "reward_version": reward_version,
        "rows": len(out),
        "valid_tokens": sum(sum(r["loss_mask"]) for r in out),
        "local_valid_groups": sum(1 for a in audit if a["valid_branches"] >= g_min),
        "groups_with_signal": g_valid,
        "G_valid": g_valid,
        "G_min": int(g_min_groups),
        "legacy_loss_scale": legacy_loss_scale,
        "groups_with_signal_by_subtype": dict(groups_with_signal_by_subtype),
        "rows_by_subtype": dict(rows_by_subtype),
        "valid_tokens_by_subtype": dict(valid_tokens_by_subtype),
    }
    if forbidden_stats["rows"] > 0:
        stats["forbidden_turn_token_penalty"] = forbidden_stats
    return {
        "rows": out,
        "audit": audit,
        "stats": stats,
    }

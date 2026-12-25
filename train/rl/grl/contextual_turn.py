"""Collect fresh frontbrain candidates from the frozen multimodal history release."""

import asyncio
import json
import threading
from pathlib import Path

from data.predicate_sibling_20261204 import dataset

from .contracts import canonical_hash
from .io import post_json, read, write_new
from .predicate_curriculum import data
from .render import history_sample

# The native OfficeBench reader temporarily redirects process stdout.
# Serialize only the native call/replay. Model I/O remains concurrent.
business_lock = threading.Lock()


def prepare_business(config):
    import fcntl
    import importlib.util
    import os
    import subprocess
    import sys
    import tempfile

    needed = ("fire", "pandas", "docx", "openpyxl")
    if all(importlib.util.find_spec(name) for name in needed):
        return
    root = Path(config["run_root"]) / "runtime_dependencies"
    root.mkdir(parents=True, exist_ok=True)
    requirements = Path(config["predicate_sibling"]["data_root"]) / "requirements.txt"
    target = root / ("business-" + canonical_hash([sys.version_info[:2], requirements.read_text()])[:16])
    with (root / "business.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "packages"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--disable-pip-version-check",
                        "--target",
                        str(stage),
                        "--no-input",
                        "-r",
                        str(requirements),
                    ],
                    check=True,
                )
                os.rename(stage, target)
        if str(target) not in sys.path:
            sys.path.append(str(target))
        if any(importlib.util.find_spec(name) is None for name in needed):
            raise RuntimeError("Missing business runtime dependencies")


def exclusive(function, *args):
    with business_lock:
        return function(*args)


def grade_business(ref, calls, reply, grade_reply):
    packet = {}

    def evidence(value):
        packet.update(value)
        return 1

    result = exclusive(dataset.business_grade, ref, calls, reply, evidence)
    if result["valid"]:
        verdict = bool(grade_reply(packet))
        result.update(reply_correct=verdict, passed=bool(result["tool_effect"] and verdict))
    return result


def judge_json(judge, messages):
    return json.loads(judge(messages=messages, json_output=True)["content"])


def evaluate_qa(judge, item, grading, calls, reply, *, retries=0):
    from .openai_retry import Exhausted

    errors = []

    class GraderUnavailable(Exception):
        pass

    def verdict(messages):
        for attempt in range(retries + 1):
            try:
                value = judge_json(judge, messages)
            except Exhausted:
                errors.append("transport_exhausted")
                break
            except (KeyError, TypeError, ValueError):
                errors.append("invalid_grader_json")
            else:
                score = value.get("answer_correct") if isinstance(value, dict) else None
                evidence = value.get("evidence") if isinstance(value, dict) else None
                if type(score) is int and score in (0, 1) and isinstance(evidence, str) and evidence.strip():
                    return value
                errors.append("invalid_semantic_verdict")
            if attempt == 0:
                reminder = (" Return a JSON object with answer_correct as the integer 0 or 1 "
                            "and evidence as a nonempty string explaining the decision.")
                messages = [{**messages[0], "content": messages[0]["content"] + reminder}, *messages[1:]]
        raise GraderUnavailable

    prediction = {"new_turn": {"public_answer": reply, "tool_calls": calls,
                               "calls_complete": True, "response_complete": True}}
    try:
        result = dataset.qa_grade(item, grading, prediction, verdict)
    except GraderUnavailable:
        return {"status": "judge_unavailable", "y": None, "attempt_errors": errors}
    reward = {"status": "valid", "y": int(result["passed"]), "evidence": result}
    if errors:
        reward["attempt_errors"] = errors
    return reward


def evaluate_sft(judge, item, grading, calls, reply, *, retries=0):
    from .openai_retry import Exhausted

    dims = grading["dimensions"]
    criteria = {k: grading[k] for k in ("behavior", "target", "persona", "evidence_cut")}
    packet = dict(
        criteria=criteria,
        dimensions=dims,
        history=[dict(role=m["role"], content=m["content"]) for m in item["messages"]],
        available_tools=item["default_harness"]["tools"],
        reply=reply,
        calls=calls,
    )
    messages = [
        dict(
            role="system",
            content="Grade the actual response using only the supplied evidence. Return a JSON object with a bits object keyed by each requested dimension (integer 0 or 1), and evidence.",
        ),
        dict(role="user", content=json.dumps(packet, ensure_ascii=False)),
    ]
    failures = []
    for attempt in range(retries + 1):
        try:
            value = judge_json(judge, messages)
        except Exhausted:
            failures.append("transport_exhausted")
            break
        except (KeyError, TypeError, ValueError):
            value = None
        bits = value.get("bits") if isinstance(value, dict) else None
        if (isinstance(bits, dict) and set(bits) == set(dims)
                and all(type(b) is int and b in (0, 1) for b in bits.values())
                and value.get("evidence")):
            return dict(status="valid", score=sum(bits.values()) / len(dims),
                        bits=bits, evidence=value["evidence"])
        failures.append("invalid_checklist")
        if attempt == 0:
            messages[0]["content"] += (
                " The response must contain both top-level keys, bits and evidence. "
                "Required keys inside bits: " + json.dumps(dims) + "."
            )
    return dict(status="judge_unavailable", attempt_errors=failures)


async def collect(config, task, directory, endpoints, *, policy_version, batch_id):
    public, grading, _, _ = data(config)
    sid = task["sample_id"]
    item = public[sid]
    ref = grading[sid]
    independent = task["training_mode"] == "independent"
    if independent != (item["pool"] == "sft"):
        raise ValueError("Wrong pool for policy worker")
    from .judge import backend

    if independent:
        from .predicate_teacher import grader

        judge = grader(config)
    else:
        judge = backend(config["judge"])
    root = Path(config["predicate_sibling"]["data_root"])
    if item["pool"] == "tool":
        await asyncio.to_thread(prepare_business, config)
    request = dataset.model_input(item, audio=False)
    history = request["messages"][1:]
    audio = {i: {"path": str(root / m["audio"])} for i, m in enumerate(item["messages"]) if "audio" in m}
    group = batch_id + "-" + sid
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ep = endpoints[task["policy_worker"]]

    def binary(messages):
        return judge_json(judge, messages)

    async def branch(index):
        bid = group + "-b" + str(index)
        dest = directory / f"branch-{index}.json"
        if dest.is_file():
            result = read(dest)
            if (result["branch_id"], result["policy_version"], result["task_hash"]) != (
                bid,
                policy_version,
                canonical_hash(task),
            ):
                raise ValueError("Contextual branch resume mismatch")
            return result
        visible = list(history)
        actions = []
        calls = []
        reply = []
        trace = []
        trial = (
            await asyncio.to_thread(exclusive, dataset.business_trial, ref)
            if item["pool"] == "tool"
            else None
        )
        declared = {t["function"]["name"] for t in item["business_tools"]}
        try:
            for step in range(config["rollout"]["max_model_steps"]):
                ident = f"{bid}-d{step}"
                sample = history_sample(
                    visible, request["messages"][0]["content"], request["tools"], audio, sample_id=ident
                )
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
                    raise ValueError("Incomplete or stale action")
                if not c.get("generation_complete"):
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
                if independent:
                    reward = await asyncio.to_thread(
                        evaluate_sft, judge, item, ref, calls, "\n".join(reply),
                        retries=config["judge"].get("retries", 0),
                    )
                    break
                if item["pool"] == "qa":
                    reward = await asyncio.to_thread(
                        evaluate_qa, judge, item, ref, calls, "\n".join(reply),
                        retries=config["judge"].get("retries", 0),
                    )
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
                    if result["receipts"] != trace:
                        raise ValueError("Verifier replay differs from delivered business receipts")
                    reward = {"status": "valid", "y": int(result["passed"]), "evidence": result}
                    if errors:
                        reward["attempt_errors"] = errors
                    break
                if any(call["name"] not in declared for _, call in current):
                    reward = {"status": "valid", "y": 0, "reason": "delegation_or_undeclared_tool"}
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
                reward = {"status": "valid", "y": 0, "reason": "step_limit"}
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

    branches = await asyncio.gather(*(branch(i) for i in range(8 if independent else 4)))
    result = dict(
        group_id=group,
        sample_id=sid,
        policy_version=policy_version,
        mode=task["training_mode"],
        branches=branches,
    )
    dest = directory / "group.scored.json"
    if not dest.exists():
        write_new(dest, result)
    elif read(dest) != result:
        raise ValueError("Saved contextual result changed")
    return result

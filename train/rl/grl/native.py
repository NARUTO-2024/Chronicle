"""Native task acceptance adapters. No model judge may manufacture y."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def goal_applicability(task, config, *, record=None, goal_context=None):
    """Resolve native coverage for this sample's *actually delivered* goal.

    The optional registry is native.goal_applicability[sample_id][goal_version]
    with original_goal/not_applicable, or {mode: ..., reason: ...}. It is a
    reviewed coverage assertion, never a substitute evaluator for a new goal.
    A behavior-wide original_goal setting cannot authorize a changed goal.
    The explicit changed_goal_policy=original_goal choice scores the original
    source task even after a real goal change; it never rewrites that goal or
    sends an additional instruction to the frontbrain or backbrain.
    """
    behavior = str(task.get("behavior_id", ""))
    policy = config.get("native", {})
    sample_id = task.get("sample_id")
    goal = goal_context or {}
    audit = {"sample_id": sample_id, "behavior_id": behavior,
             "actual_goal_version": goal.get("actual_goal_version"),
             "goal_context": goal}
    if goal_context is not None and goal.get("status") != "available":
        return {**audit, "mode": "unavailable", "reason": "accepted_goal_state_unavailable_or_inconsistent"}
    change = ((record or {}).get("script", {}).get("goal_versions") or {}).get("change")
    if change and not goal_context:
        return {**audit, "mode": "unavailable", "reason": "changed_goal_script_requires_actual_delivery_evidence"}
    registry = policy.get("goal_applicability", {})
    per_sample = registry.get(sample_id, {})
    if not isinstance(per_sample, dict):
        raise ValueError("Native goal registry must map sample_id to exact goal versions")
    registered = per_sample.get(goal.get("actual_goal_version"))
    if registered is not None:
        mode = registered.get("mode") if isinstance(registered, dict) else registered
        if mode not in {"original_goal", "not_applicable"}:
            raise ValueError("Native goal registry mode must be original_goal or not_applicable")
        return {**audit, "mode": mode, "reason": "explicit_sample_goal_registry",
                "registry_entry": registered}
    if goal.get("goal_changed"):
        changed_policy = policy.get("changed_goal_policy", "local_only")
        if changed_policy not in {"original_goal", "local_only"}:
            raise ValueError("Native changed_goal_policy must be original_goal or local_only")
        if changed_policy == "original_goal":
            return {**audit, "mode": "original_goal",
                    "reason": "user_selected_original_task_acceptance_after_goal_change"}
        return {**audit, "mode": "not_applicable", "reason": "delivered_changed_goal_has_no_registered_native_coverage"}
    override = policy.get("behavior_applicability", {}).get(behavior)
    if override == "not_applicable" or (override is None and any(word in behavior.upper() for word in ("CANCEL", "STOP", "AUTH_DENY", "INFO_DECLINE"))):
        return {**audit, "mode": "not_applicable", "reason": "changed_or_denied_goal_has_no_native_completion_contract"}
    if override not in (None, "original_goal", "not_applicable"):
        raise ValueError("Unknown native behavior_applicability value")
    return {**audit, "mode": "original_goal", "reason": "original_goal_without_delivered_change"}


def applicability(task, config, *, record=None, goal_context=None):
    audit = goal_applicability(task, config, record=record, goal_context=goal_context)
    if audit["mode"] == "original_goal":
        return None
    return {"status": audit["mode"], "y": None, "evidence": audit}


def _source_path(dataset_root, value):
    text = str(value)
    marker = "train/dataset/"
    if marker not in text:
        raise ValueError("Native source outside immutable dataset")
    path = (Path(dataset_root) / text.split(marker, 1)[1]).resolve()
    if not path.is_relative_to(Path(dataset_root).resolve()):
        raise ValueError("Native path traversal")
    return path


def _swe_instance(acceptance, source, dataset_root):
    import pyarrow.parquet as parquet
    ref = acceptance["test_ids_ref"]
    path = _source_path(dataset_root, ref["path"])
    # The frozen row number is zero based (authoring source contract).
    row = parquet.read_table(path).slice(int(ref["row"]), 1).to_pylist()
    if len(row) != 1 or str(row[0][ref["key_field"]]) != str(ref["key"]):
        raise ValueError("SWE native task row identity changed")
    instance = row[0]
    if str(instance["instance_id"]) != str(source["source_task_id"]):
        raise ValueError("SWE acceptance does not describe this source task")
    for field in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        if isinstance(instance[field], str):
            instance[field] = json.loads(instance[field])
        if not isinstance(instance[field], list):
            raise ValueError("SWE native test list malformed")
    return instance


def evaluate_swe(context, acceptance, dataset_root):
    """Run frozen profile tests against actual final code after its snapshot.

    The official evaluation harness restores hidden/modified test files from
    task_branch~1. Restore those exact bytes here without resetting the agent's
    task code or invoking upstream container deletion. All before/after hashes
    and native logs are retained in this RL attempt.
    """
    source = context["source"]
    instance = _swe_instance(acceptance, source, dataset_root)
    sys.path.insert(0, str(Path(dataset_root) / "swe_smith/source"))
    from swesmith.profiles import registry
    from swesmith.harness.grading import get_eval_report, read_test_output
    from swesmith.constants import TEST_OUTPUT_START, TEST_OUTPUT_END
    from swebench.harness.constants import KEY_PREDICTION
    profile = registry.get_from_inst(instance)
    files_a, files_b = profile.get_test_files(instance)
    test_files = sorted(set(files_a + files_b))
    native = source["environment"].get("native", source["environment"])
    verifier_ref = native["verifier_checkout"]
    # Production initializes a detached, screened SHA. The image may only
    # contain origin/task_branch, so the bare task_branch~1 is not resolvable.
    # Never use the agent's final HEAD: the agent may have created commits.
    record = context.get("training_record", source)
    proof = record.get("sandbox_evidence", {})
    agent_commit = proof.get("agent_commit", "")
    verifier = proof.get("verifier_commit", "")
    if not all(re.fullmatch(r"[a-f0-9]{40}", value) for value in (agent_commit, verifier)):
        raise ValueError("SWE restoration requires screened agent/verifier commit identities")
    if verifier_ref != native["agent_checkout"] + "~1":
        raise ValueError("Unsupported SWE verifier revision contract")
    workspace = context["workspace"]
    directory = Path(context["run_dir"]) / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    runner = context["command_runner"]
    prefix = [context["docker_bin"], "exec", "-w", workspace, context["container_id"]]
    # Arguments and Git paths are passed through argv, never interpolated into
    # shell code. Only original test files are written; no source reset/clean.
    restore = '''import hashlib,json,pathlib,subprocess,sys
root=pathlib.Path.cwd();ref=sys.argv[1];records=[]
parent=subprocess.run(["git","rev-parse",sys.argv[3]+"~1"],capture_output=True,text=True)
if parent.returncode or parent.stdout.strip()!=ref:
 raise RuntimeError("Screened verifier is not the screened agent commit's parent: "+parent.stderr)
for name in json.loads(sys.argv[2]):
 p=(root/name).resolve()
 if not p.is_relative_to(root) or p==root: raise ValueError("Test path outside workspace")
 read=subprocess.run(["git","show",ref+":"+name],capture_output=True)
 if read.returncode: raise RuntimeError("Frozen test blob unavailable: "+read.stderr.decode(errors="replace"))
 blob=read.stdout
 before=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
 p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob)
 records.append({"path":name,"before_sha256":before,"verifier_sha256":hashlib.sha256(blob).hexdigest()})
print(json.dumps(records))
'''
    restoration_process = directory / "test_restoration_process.json"
    revision_proof = {"declared_verifier_ref": verifier_ref,
                      "screened_agent_commit": agent_commit, "screened_verifier_commit": verifier}
    try:
        result = runner(prefix + [context.get("python_bin", "python3"), "-c", restore,
                                  verifier, json.dumps(test_files), agent_commit], timeout=120)
    except Exception as error:
        restoration_process.write_text(json.dumps({**revision_proof, "error_type": type(error).__name__,
                                                  "error": str(error)}, indent=2) + "\n")
        raise
    restoration_process.write_text(json.dumps({**revision_proof, "returncode": result.returncode,
                                              "stdout": result.stdout, "stderr": result.stderr}, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError("Frozen SWE test restoration failed; diagnostics: " + str(restoration_process))
    restoration = json.loads(result.stdout)
    (directory / "test_restoration.json").write_text(json.dumps(restoration, indent=2) + "\n")
    command, _ = profile.get_test_cmd(instance, f2p_only=False)
    script = "\n".join(["exec 2>&1", "set -uxo pipefail", ": " + shlex.quote(TEST_OUTPUT_START), command,
                        "grl_native_exit=$?", ": " + shlex.quote(TEST_OUTPUT_END), "exit $grl_native_exit"]) + "\n"
    (directory / "native_eval.sh").write_text(script)
    timeout = int(native.get("profile", {}).get("timeout_seconds", 1200))
    output = runner(prefix + ["bash", "-c", script], timeout=timeout)
    if output.returncode in (126, 127):
        raise RuntimeError("Native SWE test executable is unavailable")
    log = directory / "native_test_output.log"
    log.write_text(output.stdout + "\n" + output.stderr)
    test_output, found = read_test_output(str(log))
    if not found:
        raise RuntimeError("Native SWE test output has no complete evaluation markers")
    if not profile.log_parser(test_output):
        raise RuntimeError("Native SWE parser found no test outcomes; not a valid task failure")
    report = get_eval_report({KEY_PREDICTION: "actual_live_final_code"}, instance, str(log), f2p_only=False)
    if "tests_status" not in report:
        raise RuntimeError("Native SWE evaluator produced no test report")
    return {"status": "valid", "y": int(report["resolved"]),
            "evidence": {"evaluator": "swesmith.harness.grading.get_eval_report", "report": report,
                         "test_log": str(log), "test_log_sha256": _hash(log), "process_exit_code": output.returncode,
                         "verified_test_commit": verifier, "test_restoration": str(directory / "test_restoration.json"),
                         "evaluation_scope": "actual_final_code_with_official_test_restoration", "f2p_only": False}}


def evaluate(context, task, record, config):
    """BeforeCleanupEvaluation callback; failures have task_success=None."""
    audit = goal_applicability(task, config, record=record, goal_context=context.get("goal_context"))
    if audit["mode"] != "original_goal":
        return {"status": audit["mode"], "y": None, "task_success": None, "evidence": {"goal_applicability": audit}}
    acceptance = record["native_acceptance"]
    dataset_root = config.get("paths", {}).get("dataset_root", "/cpfs_intern/users/user.lyz/Omni-Interaction-Agent/train/dataset")
    try:
        if task["source"] == "swe_smith":
            result = evaluate_swe({**context, "training_record": record}, acceptance, dataset_root)
        elif task["source"] in {"agent_world_model", "nvidia_workplace", "webshop"}:
            if not context.get("business_rpc"):
                raise RuntimeError("Live native private engine unavailable")
            public_path = Path(context["run_dir"]) / "public_dialogue.jsonl"
            responses = []
            if public_path.exists():
                with public_path.open() as dialogue:
                    for line in dialogue:
                        item = json.loads(line)
                        role = item.get("role")
                        if role == "assistant" or (role is None and item.get("actor") == "frontend"):
                            text = item.get("text", "")
                            if isinstance(text, str):
                                responses.append(text)
            final = "\n\n---\n\n".join(responses) if task["source"] == "agent_world_model" else (responses[-1] if responses else "")
            result = context["business_rpc"]({"op": "native_evaluate", "acceptance": acceptance, "final_answer": final})
        else:
            result = {"status": "unavailable", "y": None, "evidence": {"reason": "unsupported_native_source", "source": task["source"]}}
    except Exception as error:
        result = {"status": "infrastructure_error", "y": None,
                  "evidence": {"error_type": type(error).__name__, "message": str(error)[:1500]}}
    if not isinstance(result, dict) or result.get("y") not in (None, 0, 1):
        raise ValueError("Native evaluator returned an invalid outcome")
    if result.get("status") == "valid" and type(result.get("y")) is not int:
        raise ValueError("Valid native outcome must be the integer 0 or 1")
    return {**result, "task_success": result.get("y"),
            "evidence": {**result.get("evidence", {}), "goal_applicability": audit}}

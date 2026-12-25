"""Native acceptance runs against the completed, still-live task environment."""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from .revisions import load_revision, validate_task_result


def _list(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _result(score, details, threshold=1.0):
    score = float(score)
    if not math.isfinite(score):
        raise ValueError("Non-finite native score")
    return {"status": "ok", "task_success": int(score >= threshold),
            "native_score": score, "details": details}


_CANDIDATE_EXEC_FAILURE_MARKERS = (
    "FAIL ",
    "\nFAIL\n",
    "\nFAIL",
    "Test Suites:",
    "Tests:",
    "ModuleNotFoundError:",
    "ImportError:",
    "SyntaxError:",
    "IndentationError:",
    "NameError:",
    "AttributeError:",
    "TypeError:",
    "too many arguments in call to",
    "not enough arguments in call to",
    "undefined:",
    "cannot find package",
    "build failed",
    "compilation failed",
    "ERROR collecting",
    "=== ERRORS ===",
    "short test summary info",
)


def _is_candidate_test_execution_failure(rc: int, stdout: str, stderr: str) -> bool:
    """Distinguish candidate compile/import/suite failures from harness launch failures.

    When a test runner executed inside the task container and failed to build,
    collect, or pass any test due to candidate code (or a Jest/Go/pytest failure
    format the upstream regex parser skips), 0 parsed tests is a candidate
    failure (task_success=0), not an infrastructure evaluator_error.
    """
    combined = (stdout or "") + "\n" + (stderr or "")
    stripped = combined.strip()
    if not stripped:
        return False
    # If the eval wrapper script itself could not be invoked, keep evaluator_error.
    for harness_err in (
        "assets/run_script.sh: No such file or directory",
        "assets/eval.sh: No such file or directory",
        "OCI runtime exec failed",
        "Cannot connect to the Docker daemon",
    ):
        if harness_err in combined:
            return False
    if rc != 0:
        return True
    return any(marker in combined for marker in _CANDIDATE_EXEC_FAILURE_MARKERS)


class Docker:
    """Small injectable transport; a remote Docker client can supply command_runner."""
    def __init__(self, context):
        self.container = context["container_id"]
        self.workdir = context.get("workspace") or "/"
        self.runner = context.get("command_runner")
        self.logs = Path(context["run_dir"]) / "native_evaluation"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.counter = 0

    def command(self, argv, timeout=1200, check=True, env=None):
        self.counter += 1
        if self.runner:
            obj = self.runner(argv, timeout=timeout, **({"env": env} if env else {}))
            if isinstance(obj, dict):
                rc = obj.get("returncode", obj.get("exit_code", 0))
                out, err = obj.get("stdout", ""), obj.get("stderr", "")
            else:
                rc, out, err = obj.returncode, obj.stdout, obj.stderr
        else:
            obj = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                env={**os.environ, **env} if env else None)
            rc, out, err = obj.returncode, obj.stdout, obj.stderr
        stem = self.logs / f"command-{self.counter:04d}"
        stem.with_suffix(".stdout.txt").write_text(out or "")
        stem.with_suffix(".stderr.txt").write_text(err or "")
        stem.with_suffix(".json").write_text(json.dumps({"argv": argv, "returncode": rc}))
        if check and rc:
            raise RuntimeError(f"Native evaluator command failed ({rc}); see {stem.name}")
        return int(rc), out or "", err or ""

    def shell(self, script, timeout=1200, check=True, cwd=None, env=None, login=True):
        argv = ["docker", "exec", "-u", "0", "-w", cwd or self.workdir]
        for name in env or {}:
            argv.extend(["--env", name])
        return self.command(argv + [self.container, "bash", "-lc" if login else "-c", script],
            timeout=timeout, check=check, env=env)

    def put(self, host: Path, destination: str):
        self.command(["docker", "cp", str(host), self.container + ":" + destination], timeout=120)

    def read(self, path: str):
        return self.shell("cat -- " + shlex.quote(path), timeout=30)[1]


def _verify(package, config):
    for item in config["assets"]:
        actual = hashlib.sha256((package / item["path"]).read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise ValueError("Frozen acceptance asset changed: " + item["path"])


def evaluate(context: dict) -> dict:
    """Return binary task success or ToolSandbox's explicitly labelled similarity.

    Required: package_dir, run_dir, and container_id for file/code environments.
    Structured environments require business_rpc(request) or a live engine object.
    ``judge(messages, tools)`` is required by SWE-Together's agentic evaluator.
    """
    out = Path(context["run_dir"]) / "native_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    result = None
    try:
        package = Path(context["package_dir"])
        config = json.loads((package / "evaluation.json").read_text())
        _verify(package, config)
        source = json.loads((package / "source.json").read_text())
        revision = load_revision(package, config)
        if revision:
            if revision["benchmark"] != source["benchmark"]:
                raise ValueError("Acceptance revision benchmark mismatch")
            source["acceptance_revision"] = revision
        contract = source["evaluation_contract"]
        family = config["family"]
        if family in {"tau2", "toolsandbox"}:
            termination = native_termination(context.get("termination"))
            if not termination:
                raise ValueError("Native termination reason is required")
            if context.get("business_rpc"):
                value = context["business_rpc"]({"op": "native_evaluate", "source": source,
                    "termination": termination, "judge_config": context.get("judge_config")})
                result = value.get("result", value)
            else:
                from .structured import evaluate_live_engine
                result = evaluate_live_engine(context["engine"], source, termination, context.get("judge_config"))
        else:
            docker = Docker(context)
            remote = "/tmp/gander-native-" + uuid.uuid4().hex
            docker.shell("mkdir -p " + shlex.quote(remote), timeout=30)
            docker.put(package / "assets", remote + "/assets")
            if family == "swe_taskflow":
                result = _taskflow(docker, remote, source, package)
            elif family == "swe_bench_lite":
                result = _swe_lite(docker, remote, contract)
            elif family == "officebench":
                result = _office(docker, remote, context, source)
                if revision:
                    result = _revised_office(docker, remote, context, package, result)
            elif family == "multi_swe_bench":
                result = _multi(docker, remote, package)
            elif family == "swe_interact":
                result = _interact(docker, remote, contract, package, context)
            elif family == "swe_together":
                from .agentic import evaluate_together
                result = evaluate_together(docker, package, remote, source, context)
            else:
                raise ValueError("Unsupported benchmark: " + family)
        validate_task_result(result)
    except Exception as exc:
        original = result.get("original_native_result", result) if isinstance(result, dict) else None
        result = {"status": "evaluator_error", "task_success": None, "task_score": None, "native_score": None,
            "error": {"type": type(exc).__name__, "message": str(exc)}}
        if original is not None:
            result.update(original_native_result=original, native_score=original.get("native_score"),
                          error_phase="acceptance_revision_or_result_validation")
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    return result


def _taskflow(docker, remote, source, package):
    c = source["evaluation_contract"]
    # The candidate tree is already live. Preserve the original harness's last
    # before_repo_set_cmd (test-only checkout), not the preceding full reset.
    native = source["environment"]["native"]
    prepare = native["before_repo_set_cmd"].strip().splitlines()[-1]
    # The upstream SWE-bench Pro runner launches its entry script in a
    # non-login Bash. A login shell can replace the image's PATH (including
    # /usr/local/go/bin), preventing the original tests from starting.
    docker.shell(prepare, login=False)
    selected = ",".join(_list(c["selected_test_files_to_run"]))
    rc, stdout, stderr = docker.shell("bash " + shlex.quote(remote + "/assets/run_script.sh") +
        " " + shlex.quote(selected), check=False, login=False)
    mod = _module(package / "assets/parser.py", "gander_native_taskflow_" + uuid.uuid4().hex)
    rows = mod.parse_test_output(stdout, stderr)
    mapping = {r.name: getattr(r.status, "name", str(r.status)) for r in rows}
    required = set(_list(c["fail_to_pass"])) | set(_list(c["pass_to_pass"]))
    if not mapping:
        if _is_candidate_test_execution_failure(rc, stdout, stderr):
            return _result(0.0, {
                "test_status": {},
                "missing_or_failed": sorted(required),
                "parser_captured_no_tests": True,
                "candidate_execution_failure": True,
                "returncode": rc,
                "stdout_tail": (stdout or "")[-2000:],
                "stderr_tail": (stderr or "")[-2000:],
            })
        raise RuntimeError("Original test parser captured no tests")
    passed = {name for name, value in mapping.items() if value == "PASSED"}
    return _result(required <= passed, {"test_status": mapping, "missing_or_failed": sorted(required - passed)})


def _swe_lite(docker, remote, contract):
    rc, stdout, stderr = docker.shell("bash " + shlex.quote(remote + "/assets/eval.sh"), check=False)
    from .upstream.swe_lite import log_parsers
    parser = getattr(log_parsers, contract["log_parser"])
    mapping = parser(stdout + "\n" + stderr)
    required = set(_list(contract["FAIL_TO_PASS"])) | set(_list(contract["PASS_TO_PASS"]))
    if not mapping:
        if _is_candidate_test_execution_failure(rc, stdout, stderr):
            return _result(0.0, {
                "test_status": {},
                "missing_or_failed": sorted(required),
                "parser_captured_no_tests": True,
                "candidate_execution_failure": True,
                "returncode": rc,
                "stdout_tail": (stdout or "")[-2000:],
                "stderr_tail": (stderr or "")[-2000:],
            })
        raise RuntimeError("Original SWE-bench repository parser captured no tests")
    passed = {name for name, value in mapping.items() if value == "PASSED"}
    return _result(required <= passed, {"test_status": mapping, "missing_or_failed": sorted(required - passed)})


def _office(docker, remote, context, source):
    # OfficeBench's output_dir is the testbed containing data/ and emails/,
    # distinct from Docker WORKDIR (which is / in the frozen image).
    testbed = context.get("office_testbed", "/testbed")
    argv = ["python3", remote + "/assets/run_office.py", remote + "/assets/acceptance.json", testbed]
    _, stdout, _ = docker.shell(shlex.join(argv))
    records = [x.removeprefix("GANDER_NATIVE_JSON=") for x in stdout.splitlines()
        if x.startswith("GANDER_NATIVE_JSON=")]
    if len(records) != 1:
        raise RuntimeError("Missing original OfficeBench acceptance output")
    result = json.loads(records[0])
    return _result(result["passed"], result)


def _revised_office(docker, remote, context, package, original_result):
    """Run the declared amendment against real files, after original acceptance."""
    docker.put(package / "revised_acceptance.py", remote + "/revised_acceptance.py")
    docker.put(package / "acceptance_revision.json", remote + "/acceptance_revision.json")
    argv = ["python3", remote + "/revised_acceptance.py", "--testbed",
            context.get("office_testbed", "/testbed"), "--config", remote + "/acceptance_revision.json"]
    _, stdout, _ = docker.shell(shlex.join(argv))
    records = [line.removeprefix("GANDER_REVISED_JSON=") for line in stdout.splitlines()
               if line.startswith("GANDER_REVISED_JSON=")]
    if len(records) != 1:
        raise RuntimeError("Missing revised OfficeBench acceptance output")
    result = json.loads(records[0])
    result["original_native_result"] = original_result
    result["original_native_score"] = original_result.get("native_score")
    result["revised_score"] = result.get("revised_score", result.get("task_success"))
    result["task_score"] = result.get("task_success")
    result["score_metric"] = "binary_task_success"
    result["native_score"] = original_result.get("native_score")
    return result


def _multi(docker, remote, package):
    upstream = Path(__file__).parent / "upstream"
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    import multi_swe_bench.harness.repos  # registers original repository adapters
    from multi_swe_bench.harness.instance import Instance
    from multi_swe_bench.harness.image import Config
    from multi_swe_bench.harness.pull_request import PullRequest
    from multi_swe_bench.harness.report import Report
    from multi_swe_bench.harness.test_result import TestResult
    row = json.loads((package / "assets/upstream_record.json").read_text())
    data = {**row, "fix_patch": ""}
    pr = PullRequest.schema().load(data, unknown="exclude")
    instance = Instance.create(pr, Config(need_clone=False, global_env=None, clear_env=False))
    # These evaluator files were removed from the actor image deliberately.
    # Reinstall only native test files after the task has ended, never fix.patch.
    for file in instance.dependency().files():
        if file.name not in {"test.patch", "test-run.sh", "run.sh"}:
            continue
        local = docker.logs / file.name
        local.write_text(file.content)
        docker.put(local, "/home/" + file.name)
    rc, stdout, stderr = docker.shell(instance.test_patch_run(), check=False)
    predicted = instance.parse_log(stdout + "\n" + stderr)
    if predicted.all_count == 0:
        if _is_candidate_test_execution_failure(rc, stdout, stderr):
            return _result(0.0, {
                "parser_captured_no_tests": True,
                "candidate_execution_failure": True,
                "returncode": rc,
                "stdout_tail": (stdout or "")[-2000:],
                "stderr_tail": (stderr or "")[-2000:],
            })
        raise RuntimeError("Original Multi-SWE parser captured no tests")
    def baseline(name):
        value = dict(row[name])
        for key in ("passed_tests", "failed_tests", "skipped_tests"):
            value[key] = set(value[key])
        value.pop("_tests", None)
        return TestResult(**value)
    report = Report(org=pr.org, repo=pr.repo, number=pr.number,
        run_result=baseline("run_result"), test_patch_result=baseline("test_patch_result"),
        fix_patch_result=predicted)
    # Match gen_report.gen_eval_reports, not just Report.check (which only
    # establishes that *some* test was fixed without a new regression).
    missing = {name: sorted(set(row.get(name, {})) - set(getattr(report, name)))
        for name in ("p2p_tests", "f2p_tests", "s2p_tests", "n2p_tests")}
    details = json.loads(report.json())
    details["missing_required_groups"] = missing
    return _result(bool(report.valid) and not any(missing.values()), details)


def _interact(docker, remote, contract, package, context):
    entry = Path(contract["final_entrypoint"])
    tests = package / "assets" / entry.parent
    if not (tests / entry.name).exists():
        raise FileNotFoundError("Original final-step verifier is absent")
    docker.shell("mkdir -p /tests /logs/verifier")
    # docker cp directory semantics are explicit: copy content, not a nested tests/.
    docker.command(["docker", "cp", str(tests) + "/.", docker.container + ":/tests"])
    env = None
    if (tests / "evaluate_rubrics.py").exists():
        cfg = context.get("judge_config") or {}
        if not cfg.get("api_key") or not cfg.get("base_url"):
            raise ValueError("Original SWE-Interact rubric evaluator requires explicit judge transport")
        shim_dir = remote + "/judge_transport"
        docker.shell("mkdir -p " + shlex.quote(shim_dir))
        docker.put(Path(__file__).with_name("openai_shim.py"), shim_dir + "/openai.py")
        env = {"EVAL_API_KEY": cfg["api_key"], "EVAL_BASE_URL": cfg["base_url"],
            "EVAL_MODEL": cfg.get("model", "qwen3.8-max"), "PYTHONPATH": shim_dir,
            "GANDER_NATIVE_TRANSPORT": cfg.get("transport", "dashscope")}
    docker.shell("rm -f /logs/verifier/reward.txt /logs/verifier/reward.json /logs/verifier/rubrics_results.json", timeout=30)
    docker.shell("bash /tests/" + shlex.quote(entry.name), check=False, env=env)
    raw = docker.read("/logs/verifier/reward.txt").strip()
    score = float(raw)
    details = {"entrypoint": str(entry), "reward_raw": raw}
    rc, text, _ = docker.shell("cat /logs/verifier/reward.json", check=False, timeout=30)
    if rc == 0:
        details["native_reward_json"] = json.loads(text)
    # Copy verifier logs before the caller destroys the task container.
    docker.command(["docker", "cp", docker.container + ":/logs/verifier", str(docker.logs / "verifier")])
    rubric_result = docker.logs / "verifier/rubrics_results.json"
    if rubric_result.exists():
        rubric = json.loads(rubric_result.read_text())
        details["native_rubric_result"] = rubric
        if rubric.get("error") or rubric.get("evaluable_count", rubric.get("rubric_count", 0)) < rubric.get("rubric_count", 0):
            raise RuntimeError("Original rubric model call failed or returned ungradable output; original logs retained")
    return _result(score, details)


def native_termination(value):
    """Translate actual lifecycle outcomes; unknown reasons do not become success."""
    reason = value.get("reason") if isinstance(value, dict) else value
    mapping = {"user_reported_complete": "user_stop", "source_user_ended": "user_stop",
        "source_conversation_ended": "user_stop", "gander_tasks_terminal": "agent_stop",
        # A normal drained harness with no delegated task is still an agent
        # stop. Original acceptance, not delegation, determines task success.
        "no_task_created": "agent_stop",
        "tasks_terminal": "agent_stop", "simulator_failure": "infrastructure_error"}
    reason = mapping.get(reason, reason)
    valid = {"user_stop", "agent_stop", "max_steps", "timeout", "too_many_errors",
        "agent_error", "user_error", "infrastructure_error", "context_window_exceeded", "unexpected_error"}
    if reason not in valid:
        raise ValueError(f"No native termination mapping for {reason!r}")
    return reason

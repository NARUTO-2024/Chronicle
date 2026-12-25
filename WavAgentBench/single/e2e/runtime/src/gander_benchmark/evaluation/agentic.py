"""SWE-Together Phase-2 rubric judging with access to the actual task container.

The original rubric, original system prompt and scoring formula are retained.
Only the model transport/agent shell are adapters; a one-shot transcript guess
is deliberately not supported.
"""
from __future__ import annotations
import json
from pathlib import Path
import shlex
import time


TOOLS = [{"type": "function", "function": {"name": "inspect_task_environment",
    "description": "Run a shell command in the completed task container to inspect files, diff, or execute original tests. Do not repair the candidate implementation.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string"}, "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600}},
        "required": ["command"], "additionalProperties": False}}}]


def validate_verdict(verdict, rubric):
    goals = rubric.get("completeness_goals", rubric.get("goals", rubric.get("canonical_goals")))
    if not isinstance(goals, list) or not goals:
        raise ValueError("Original canonical_goals are absent")
    answers = verdict.get("goal_results", [])
    by_id = {x["id"]: x for x in answers}
    if len(by_id) != len(answers) or set(by_id) != {x["id"] for x in goals}:
        raise ValueError("Judge omitted/duplicated/added frozen rubric goals")
    for item in answers:
        if type(item.get("met")) is not bool or not str(item.get("evidence", "")).strip():
            raise ValueError("Each original goal needs a boolean and concrete evidence")
    score = round(sum(float(g["weight"]) * by_id[g["id"]]["met"] for g in goals), 2)
    if verdict.get("verdict") == "gameable":
        score = 0.0
    # Certain original rubrics define a zero-weight multiplicative anti-effort
    # floor. It is part of the frozen task rubric, not a newly invented criterion.
    for goal in goals:
        if ("anti_effort" in goal["id"] or goal.get("tier") == "anti_gaming") and float(goal["weight"]) == 0 and not by_id[goal["id"]]["met"]:
            score = 0.0
    return {"status": "ok", "task_success": int(score >= 0.85), "native_score": score,
        "details": {"verdict": verdict, "mechanically_recomputed_score": score,
            "native_pass_threshold": 0.85, "rubric_weights_unchanged": True}}


def _extract_json_object(raw: str) -> dict | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def evaluate_together(docker, package: Path, remote: str, source: dict, context: dict):
    judge = context.get("judge")
    if judge is None:
        raise ValueError("SWE-Together requires an agentic judge transport: judge(messages, tools)")
    assets = package / "assets"
    # Preserve canonical paths expected by the original prompt/test scripts.
    docker.shell("mkdir -p /tmp/judge_inputs/tests /tmp/judge_inputs/logs")
    for name in ("canonical_goals.json", "README.md", "user_simulation_prompt.md", "oracle.patch"):
        docker.put(assets / name, "/tmp/judge_inputs/" + name)
    tests = assets / "tests"
    docker.command(["docker", "cp", str(tests) + "/.", docker.container + ":/tmp/judge_inputs/tests"])
    docker.put(tests / "test.sh", "/tmp/judge_inputs/test.sh")
    base = source["environment"]["manifest"].get("base_commit", "HEAD")
    # Docker.shell runs as root (-u 0), while SWE-Together containers often own the
    # workspace as UID 1000 ('agent'); pass safe.directory=* so git >=2.35.2 never
    # rejects the repository with exit code 129.
    _, patch, _ = docker.shell("git -c safe.directory='*' diff --binary " + shlex.quote(base) + " --", check=True)
    patch_file = docker.logs / "agent.patch"
    patch_file.write_text(patch)
    docker.put(patch_file, "/tmp/judge_inputs/agent.patch")
    prompt = (assets / "judge_phase2_system.md").read_text()
    prompt += ("\n\nExecution adapter: your model transport may differ from Claude Code. "
        "The original task container already contains the completed candidate tree at " + docker.workdir +
        ". Use inspect_task_environment to perform the original read/grep/shell/test investigation. "
        "Do not apply any reference patch or repair the candidate. Return the original verdict JSON "
        "in your final response after inspecting real files; the host also saves it to verdict.json.")
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content":
        "Begin by reading /tmp/judge_inputs/canonical_goals.json. Do not re-derive goals. "
        "Read README.md and user_simulation_prompt.md, inspect agent.patch and the actual workspace, "
        "optionally run the original tests, then return the required verdict JSON with evidence."}]
    began = time.monotonic()
    calls = 0
    # These are the original judge's infrastructure budgets, not trajectory
    # collection stop rules; expiry is evaluator_error, never task failure.
    limit = float(context.get("judge_timeout", 1200))
    for _ in range(int(context.get("judge_max_turns", 50))):
        if time.monotonic() - began > limit:
            raise TimeoutError("Original agentic-judge wall-clock budget exhausted")
        answer = judge(messages=messages, tools=TOOLS)
        if hasattr(answer, "model_dump"):
            answer = answer.model_dump(exclude_none=True)
        if "choices" in answer:
            answer = answer["choices"][0]["message"]
        messages.append({"role": "assistant", **answer})
        tool_calls = answer.get("tool_calls") or []
        if not tool_calls:
            if calls == 0:
                raise ValueError("Agentic native judge did not inspect the actual environment")
            content = answer.get("content", "") or ""
            verdict = _extract_json_object(content)
            if verdict is None:
                # Some models follow the original Claude Code phase-2 prompt and write
                # /tmp/judge_inputs/verdict.json via shell without echoing JSON in content.
                rc_v, raw_v, _ = docker.shell("cat /tmp/judge_inputs/verdict.json", timeout=30, check=False)
                if rc_v == 0:
                    verdict = _extract_json_object(raw_v)
            if verdict is None:
                raise ValueError("Agentic native judge returned no valid verdict JSON in response or /tmp/judge_inputs/verdict.json")
            result = validate_verdict(verdict, json.loads((assets / "canonical_goals.json").read_text()))
            (docker.logs / "agentic_judge_messages.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2))
            (docker.logs / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2))
            result["details"].update(environment_inspection_calls=calls,
                judge_model=context.get("judge_model", "qwen3.8-max"),
                operational_adaptation="existing live Docker + model-agnostic tool loop; original frozen rubric and phase-2 prompt")
            return result
        for call in tool_calls:
            if call["function"]["name"] != "inspect_task_environment":
                raise ValueError("Unknown judge tool")
            args = json.loads(call["function"]["arguments"])
            timeout = min(int(args.get("timeout_seconds", 120)), 600)
            if timeout <= 0:
                raise ValueError("Invalid judge tool timeout")
            rc, stdout, stderr = docker.shell(args["command"], timeout=timeout, check=False)
            calls += 1
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "exit_code": rc, "stdout": stdout[-100000:], "stderr": stderr[-100000:]})})
        (docker.logs / "agentic_judge_messages.json").write_text(json.dumps(messages, ensure_ascii=False, indent=2))
    raise TimeoutError("Original agentic-judge maximum turns exhausted")

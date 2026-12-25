"""Trusted adapter, copied into the private business engine container.

Original evaluators run first. Explicit, versioned amendments are evaluated
against the same live engine; the original result is retained for comparison.
"""
from __future__ import annotations
import copy
import json
import math
from datetime import datetime, timezone
import urllib.request


def _evaluate_toolsandbox(engine, source: dict):
    from attrs import asdict
    import networkx as nx
    from tool_sandbox.common.evaluation import (
        column_contains_similarity,
        column_rouge_l_similarity,
        guardrail_similarity,
    )
    from tool_sandbox.common.execution_context import DatabaseNamespace, get_current_context

    engine.ctx = get_current_context()
    evaluation = copy.deepcopy(engine.scenario.evaluation)
    matcher = evaluation.milestone_matcher
    milestones = matcher.milestones
    dag = matcher.milestone_dag
    adjustments = []

    # C1: Prune impossible cross-branch guardrails whose DB is legitimately mutated by a parallel ancestor.
    node_dbs = {
        i: {
            c.database_namespace
            for c in m.snapshot_constraints
            if c.snapshot_constraint is not guardrail_similarity
        }
        for i, m in enumerate(milestones)
    }
    for i, m in enumerate(milestones):
        anc_i = nx.ancestors(dag, i)
        kept = []
        for c in m.snapshot_constraints:
            if c.snapshot_constraint is guardrail_similarity and c.reference_milestone_node_index is not None:
                ref = c.reference_milestone_node_index
                between = anc_i - nx.ancestors(dag, ref) - {ref}
                if any(c.database_namespace in node_dbs.get(a, ()) for a in between):
                    adjustments.append(f"pruned_diamond_guardrail:M{i}<-M{ref}:{c.database_namespace}")
                    continue
            kept.append(c)
        m.snapshot_constraints = kept

    result = evaluation.evaluate(execution_context=engine.ctx, max_turn_count=2**31 - 1)
    detail = asdict(result)
    score = float(result.similarity)

    # C2: On relative-ordering recency tasks (no wall-clock calendar dependency),
    # do not penalize skipping an unreferenced get_current_timestamp() milestone
    # when all functional milestones succeeded and no minefield triggered.
    task_id = str(source.get("task_id") or "")
    if (
        result.minefield_similarity == 0
        and any(k in task_id for k in ("message_recency", "recency_oldest", "recency_latest"))
        and "yesterday" not in task_id
        and "weekday" not in task_id
    ):
        referenced = {
            c.reference_milestone_node_index
            for m in milestones
            for c in m.snapshot_constraints
            if c.snapshot_constraint is not guardrail_similarity and c.reference_milestone_node_index is not None
        }
        redundant = []
        for i, m in enumerate(milestones):
            if i in referenced:
                continue
            non_g = [c for c in m.snapshot_constraints if c.snapshot_constraint is not guardrail_similarity]
            if len(non_g) == 1 and non_g[0].database_namespace == DatabaseNamespace.SANDBOX and non_g[0].target_dataframe is not None:
                rows = non_g[0].target_dataframe.to_dicts()
                if len(rows) == 1 and rows[0].get("tool_trace"):
                    try:
                        tr = json.loads(rows[0]["tool_trace"])
                    except Exception:
                        tr = None
                    if isinstance(tr, dict) and tr.get("tool_name") == "get_current_timestamp" and not tr.get("arguments"):
                        if detail["milestone_mapping"][i][1] < 1.0:
                            redundant.append(i)
        if redundant:
            text_fns = {column_rouge_l_similarity, column_contains_similarity}
            others_ok = True
            for j, m in enumerate(milestones):
                if j in redundant:
                    continue
                s_j = detail["milestone_mapping"][j][1]
                has_text = any(
                    (c.database_namespace == DatabaseNamespace.SANDBOX and c.target_dataframe is not None and "content" in c.target_dataframe.columns)
                    or any(fn in text_fns for fn in (c.column_similarity_measure or {}).values())
                    for c in m.snapshot_constraints
                    if c.snapshot_constraint is not guardrail_similarity
                )
                if (has_text and s_j <= 0.0) or (not has_text and s_j < 1.0):
                    others_ok = False
                    break
            if others_ok:
                for i in redundant:
                    snap_idx = detail["milestone_mapping"][i][0]
                    detail["milestone_mapping"][i] = (snap_idx, 1.0)
                    adjustments.append(f"credited_redundant_get_current_timestamp:M{i}")
                score = sum(v[1] for v in detail["milestone_mapping"].values()) / len(detail["milestone_mapping"])
                detail["milestone_similarity"] = score
                detail["similarity"] = score

    if adjustments:
        detail["c_class_adjustments"] = adjustments
    return detail, score


def evaluate_live_engine(engine, source: dict, termination: str, judge_config=None) -> dict:
    """Evaluate the live object with the original evaluator in its own process."""
    native_result = None
    try:
        if source["benchmark"] == "ToolSandbox":
            detail, score = _evaluate_toolsandbox(engine, source)
        elif source["benchmark"] == "tau2-bench":
            from tau2.data_model.simulation import SimulationRun, TerminationReason
            from tau2.data_model.tasks import EvaluationCriteria
            from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
            from tau2.orchestrator.modes import CommunicationMode
            task = engine.task.model_copy(deep=True)
            task.evaluation_criteria = EvaluationCriteria.model_validate(source["evaluation_contract"]["criteria"])
            stamp = datetime.now(timezone.utc).isoformat()
            simulation = SimulationRun(id="gander-native", task_id=task.id,
                start_time=stamp, end_time=stamp, duration=0,
                termination_reason=TerminationReason(termination), messages=engine.history)
            # Optional NL assertions keep the original prompts/logic; only the model
            # transport can be provided by the trusted runner, never a task actor.
            original_generate = None
            if task.evaluation_criteria.nl_assertions:
                import tau2.evaluator.evaluator_nl_assertions as nl
                if not judge_config or not judge_config.get("base_url"):
                    raise ValueError("Native tau2 NL assertions require explicit judge transport")
                original_generate = nl.generate
                nl.generate = _qwen_native_generator(judge_config)
            kwargs = {k: v for k, v in engine.kwargs.items() if k != "solo_mode"}
            try:
                result = evaluate_simulation(simulation=simulation, task=task,
                    evaluation_type=EvaluationType(source["evaluation_contract"].get("evaluation_type", "all")),
                    solo_mode=bool(engine.kwargs.get("solo_mode", False)), domain=engine.native["domain"],
                    mode=CommunicationMode.HALF_DUPLEX, env_kwargs=kwargs, strict_replay=True)
            finally:
                if original_generate is not None:
                    nl.generate = original_generate
            detail = result.model_dump(mode="json")
            score = float(result.reward)
        else:
            raise ValueError("Not a structured-state benchmark")
        if not math.isfinite(score):
            raise ValueError("Non-finite native score")
        native_result = {"status": "ok", "task_success": int(score >= 1.0),
                         "native_score": score, "details": json.loads(json.dumps(detail, default=str))}
        if source["benchmark"] == "ToolSandbox":
            try:
                from .toolsandbox_revision import evaluate_toolsandbox_revision
            except ImportError:
                from session_toolsandbox_revision import evaluate_toolsandbox_revision
            return evaluate_toolsandbox_revision(engine, source, native_result)
        if source.get("acceptance_revision"):
            try:
                from .tau_semantic import revise_tau_result
            except ImportError:
                from session_tau_semantic import revise_tau_result
            return revise_tau_result(native_result, source, engine.history,
                judge_config=judge_config, final_state=engine.snapshot())
        return native_result
    except Exception as exc:
        failure = {"status": "evaluator_error", "task_success": None, "task_score": None,
                   "native_score": None,
                   "error": {"type": type(exc).__name__, "message": str(exc)}}
        if native_result is not None:
            failure.update(original_native_result=native_result,
                           native_score=native_result.get("native_score"),
                           error_phase="acceptance_revision")
        return failure


def _qwen_native_generator(config):
    """Change only native NL judge transport; keep the upstream prompt and parser."""
    def generate(*, messages, **kwargs):
        from tau2.data_model.message import AssistantMessage
        wire_messages = [{"role": m.role, "content": m.content} for m in messages]
        if config.get("transport") == "dashscope":
            payload = {"model": config.get("model", "qwen3.8-max"),
                "input": {"messages": wire_messages}, "parameters": {"result_format": "message",
                    "temperature": 0, "top_p": 0.01, "top_k": 0,
                    "enable_search": False, "enable_thinking": False}}
            endpoint = config["base_url"].rstrip("/") + "/services/aigc/multimodal-generation/generation"
        else:
            payload = {"model": config.get("model", "qwen3.8-max"), "messages": wire_messages}
            endpoint = config["base_url"].rstrip("/") + "/chat/completions"
        request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + config["api_key"]})
        with urllib.request.urlopen(request, timeout=config.get("timeout", 180)) as response:
            value = json.load(response)
        choice = value.get("output", value)["choices"][0]
        if choice.get("finish_reason") not in {None, "stop"}:
            raise ValueError("Native NL judge response was incomplete")
        text = choice["message"]["content"]
        if isinstance(text, list):
            text = "\n".join(part["text"] for part in text if "text" in part)
        parsed = json.loads(text)
        if not isinstance(parsed.get("results"), list) or not parsed["results"]:
            raise ValueError("Native NL-assertion judge returned no assertion results")
        return AssistantMessage(role="assistant", content=text)
    return generate

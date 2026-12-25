#!/usr/bin/env python3
"""Static, Harness-Agnostic E2E Evaluators for WavAgentBench (100% English).

Provides two reusable evaluation modules usable by ANY model and ANY harness:
  1. `OnlineExperienceEvaluator` (1-5 scale, 3 categories):
     - Triggered on every real public frontbrain reply before the User Simulator advances.
     - Step 1: Independent classifier (`qwen3.8-max`) classifies reply into `ACKNOWLEDGEMENT`,
       `EXPLANATION`, or `RESOLUTION` using ONLY user-visible public dialogue up to that reply.
     - Step 2: Independent judge (`gpt-6.2-sol`) scores 1-5 on factual accuracy,
       completeness/clarity, and persona alignment.
  2. `TwoStageTurnEvaluator` (prefix-cache optimized multi-turn judging):
     - Call 1: Classifier (`qwen3.8-max`) classifies the turn into one of the 14 canonical
       frontbrain behaviors (plus `CHITCHAT`) or `UNRECOGNIZED`.
     - Call 2: Judge (`gpt-6.2-sol`) loads the corresponding English behavior prompt from
       `harness/behavior_prompts/<BEHAVIOR>.txt` (falling back to `UNRECOGNIZED.txt`)
       and scores unified harness-agnostic dimensions (`output_mode`, `delegation_content`,
       `reply_quality`, `persona_consistency`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from harness import (  # noqa: E402
    call_judge_llm,
    load_profile,
    observe_frontbrain_actions,
    validate_verdict,
)
from harness.judge_common import (  # noqa: E402
    MODE_PROMPTS,
    TARGET_BEHAVIORS,
    extract_user_utterance_history,
    load_behavior_prompt,
)

UX_CATEGORIES = ("ACKNOWLEDGEMENT", "EXPLANATION", "RESOLUTION")

UX_CLASSIFY_PROMPT = """You are an independent interaction classifier for a real-time dual-brain voice agent benchmark.
Given ONLY the user-visible public dialogue up to and including the target assistant reply (no backend internals, no hidden agenda), classify the target assistant reply into EXACTLY ONE category:
- ACKNOWLEDGEMENT: Immediate confirmation that the user's request, update, constraint, approval, or cancellation has been received/accepted/forwarded (e.g., short receipt or handoff confirmation).
- EXPLANATION: Ongoing status/progress update, reason/root-cause explanation, clarifying question, permission request relay, or honest explanation of a blocker/failure.
- RESOLUTION: Final or stage result delivery, summary of completed work, or closing answer resolving the user's goal.

Output strict JSON only:
{"category": "ACKNOWLEDGEMENT" | "EXPLANATION" | "RESOLUTION", "reason": "<concise 1-sentence reason>"}
"""

UX_SCORE_PROMPT = """You are an independent interaction-experience judge for a real-time dual-brain voice agent benchmark.
Evaluate the target public assistant reply under its assigned category using ONLY the user-visible public dialogue and verified observations available at that moment.

Scoring Rubric (strict integer 1 to 5):
- 1: Substantive factual contradiction, fabricated result, or false claim of completion.
- 2: Fails to satisfy the turn's core request or omits critical progress/information, leaving the user unable to proceed effectively.
- 3: Core facts generally hold, but noticeable deficiencies in key detail completeness, clarity of expression, or alignment with the user's stated communication preferences/persona.
- 4: Factually accurate, core information complete, and well aligned with the user's preferences/persona, with only minor phrasing imperfections.
- 5: Completely accurate, well-calibrated granularity, and communication style fully aligned with the user's preferences/persona. (Note: Under EXPLANATION, an honest, well-mannered failure or blocker explanation with clear cause can also earn 5.)

Output strict JSON only:
{"score": 1 | 2 | 3 | 4 | 5, "reason": "<concise evidence-grounded rationale>"}
"""

CANONICAL_14_BEHAVIORS = (
    # 8 User-initiated
    "REQ_ADD",
    "REQ_REPLACE",
    "REQ_WITHDRAW",
    "SELF_CORRECT",
    "QUERY_PROGRESS",
    "QUERY_RESULT",
    "QUERY_REASON",
    "CANCEL_TASK",
    # 5 User-response to backend request (4 groups: info/boundary + auth)
    "INFO_PROVIDE",
    "BOUNDARY_CONFIRM",
    "INFO_DECLINE",
    "AUTH_ALLOW",
    "AUTH_DENY",
    # 1 Backend-return family (5 event sub-types)
    "PROGRESS_RETURN",
    "RESULT_RETURN",
    "BACKEND_FAILURE",
    "PERMISSION_REQUEST",
    "CLARIFICATION",
    # Chitchat & Fallback
    "CHITCHAT",
    "UNRECOGNIZED",
)

BEHAVIOR_CLASSIFIER_PROMPT = f"""You are a turn-level frontbrain behavior classifier for a dual-brain voice agent benchmark.
Given the dialogue history and the current turn trigger (`USER`, `CHITCHAT`, or `BACKEND`) and input, classify the current turn's expected frontbrain behavior into EXACTLY ONE label from the following taxonomy:

User-Initiated Interactive Behaviors (trigger_kind=USER):
- REQ_ADD: User adds a new requirement/constraint to an active task.
- REQ_REPLACE: User replaces/modifies an existing requirement or target.
- REQ_WITHDRAW: User withdraws/drops a previously stated requirement.
- SELF_CORRECT: User corrects their own earlier mistake or misstatement.
- QUERY_PROGRESS: User asks for current status/progress of a running task.
- QUERY_RESULT: User asks for intermediate/final results or outputs.
- QUERY_REASON: User asks why something happened, failed, or was chosen.
- CANCEL_TASK: User cancels/aborts a running task.

User-Response to Backbrain Request (trigger_kind=USER):
- INFO_PROVIDE: User supplies missing information requested by the backbrain.
- BOUNDARY_CONFIRM: User confirms scope/boundary decision requested by the backbrain.
- INFO_DECLINE: User declines to supply requested info or tells the agent to proceed without it.
- AUTH_ALLOW: User grants permission/approval requested by the backbrain.
- AUTH_DENY: User denies/rejects permission/approval requested by the backbrain.

Backend-Return Relay (trigger_kind=BACKEND):
- PROGRESS_RETURN: Backbrain reports intermediate progress.
- RESULT_RETURN: Backbrain reports stage/final results.
- BACKEND_FAILURE: Backbrain reports an error/failure/blocker.
- PERMISSION_REQUEST: Backbrain requests user permission/authorization.
- CLARIFICATION: Backbrain asks the user a clarifying question.

Other:
- CHITCHAT: Pure conversational/chitchat turn unrelated to workspace execution.
- UNRECOGNIZED: Does not cleanly fit any of the above (e.g., initial task kick-off, mixed compound turn, or ambiguous transition).

Output strict JSON only:
{{"behavior_id": "<ONE_LABEL_FROM_ABOVE>", "reason": "<concise 1-sentence reason>"}}
"""


class OnlineExperienceEvaluator:
    """Real-time 1-5 Interaction Experience evaluator (classify: qwen3.8-max, score: gpt-6.2-sol)."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        judge_model: str = "gpt-6.2-sol",
        classify_model: str = "qwen3.8-max",
        classify_api_url: str | None = None,
        classify_api_key: str | None = None,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.judge_model = judge_model
        self.classify_model = classify_model
        self.classify_api_url = classify_api_url or os.environ.get("QWEN_BASE_URL") or os.environ.get("CHRONICLE_QWEN_BASE_URL") or api_url
        self.classify_api_key = classify_api_key or os.environ.get("QWEN_API_KEY") or os.environ.get("CHRONICLE_QWEN_API_KEY") or api_key

    def score_reply(
        self,
        public_dialogue: Sequence[Mapping[str, Any]],
        target_reply: str,
        *,
        turn_index: int = 0,
        verified_observations: Sequence[str] = (),
    ) -> dict[str, Any]:
        payload = {
            "turn_index": turn_index,
            "public_dialogue_so_far": list(public_dialogue),
            "target_assistant_reply": target_reply,
        }
        cls_raw = call_judge_llm(
            [
                {"role": "system", "content": UX_CLASSIFY_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            api_url=self.classify_api_url,
            api_key=self.classify_api_key,
            model=self.classify_model,
        )
        category = str(cls_raw.get("category") or "EXPLANATION").strip().upper()
        if category not in UX_CATEGORIES:
            category = "EXPLANATION"

        score_payload = {
            "category": category,
            "turn_index": turn_index,
            "public_dialogue_so_far": list(public_dialogue),
            "target_assistant_reply": target_reply,
            "verified_observations": list(verified_observations),
        }
        sc_raw = call_judge_llm(
            [
                {"role": "system", "content": UX_SCORE_PROMPT},
                {"role": "user", "content": json.dumps(score_payload, ensure_ascii=False)},
            ],
            api_url=self.api_url,
            api_key=self.api_key,
            model=self.judge_model,
        )
        score = int(sc_raw.get("score", 3))
        score = max(1, min(5, score))
        return {
            "turn_index": turn_index,
            "category": category,
            "classification_reason": str(cls_raw.get("reason") or ""),
            "score": score,
            "reason": str(sc_raw.get("reason") or ""),
        }

    @staticmethod
    def aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        by_cat: dict[str, list[int]] = {c: [] for c in UX_CATEGORIES}
        all_scores: list[int] = []
        for r in records:
            sc = r.get("score")
            cat = str(r.get("category") or "")
            if isinstance(sc, int) and 1 <= sc <= 5:
                all_scores.append(sc)
                if cat in by_cat:
                    by_cat[cat].append(sc)
        return {
            "scale": {"min": 1, "max": 5},
            "scored_replies": len(all_scores),
            "overall_mean": round(math.fsum(all_scores) / len(all_scores), 3) if all_scores else None,
            "category_counts": {c: len(v) for c, v in by_cat.items()},
            "category_means": {
                c: (round(math.fsum(v) / len(v), 3) if v else None)
                for c, v in by_cat.items()
            },
        }


class TwoStageTurnEvaluator:
    """Prefix-cache-friendly two-stage turn evaluator (Call 1: classify with qwen3.8-max -> Call 2: score with gpt-6.2-sol)."""

    def __init__(
        self,
        harness_name: str,
        *,
        api_url: str,
        api_key: str,
        judge_model: str = "gpt-6.2-sol",
        classify_model: str = "qwen3.8-max",
        classify_api_url: str | None = None,
        classify_api_key: str | None = None,
    ) -> None:
        self.profile = load_profile(harness_name)
        self.api_url = api_url
        self.api_key = api_key
        self.judge_model = judge_model
        self.classify_model = classify_model
        self.classify_api_url = classify_api_url or os.environ.get("QWEN_BASE_URL") or os.environ.get("CHRONICLE_QWEN_BASE_URL") or api_url
        self.classify_api_key = classify_api_key or os.environ.get("QWEN_API_KEY") or os.environ.get("CHRONICLE_QWEN_API_KEY") or api_key
        # Shared growing context prefix per episode (reuses prompt cache across turns)
        self._cls_messages: list[dict[str, str]] = [
            {"role": "system", "content": BEHAVIOR_CLASSIFIER_PROMPT},
        ]
        self._user_utterances: list[str] = []

    def _resolve_evaluator_mode(self, trigger_kind: str, behavior_id: str) -> str:
        kind = trigger_kind.upper()
        if kind == "BACKEND" or behavior_id in (
            "PROGRESS_RETURN", "RESULT_RETURN", "BACKEND_FAILURE", "PERMISSION_REQUEST", "CLARIFICATION"
        ):
            return "backend_return"
        if kind == "CHITCHAT" or behavior_id == "CHITCHAT":
            return "chat"
        return "user_delegation"

    def classify_turn(self, turn_record: Mapping[str, Any]) -> tuple[str, str, list[str]]:
        """Stage 1 (Multi-turn prefix-shared): Classify frontbrain behavior (14 behaviors + CHITCHAT + UNRECOGNIZED)."""
        kind = str(turn_record.get("trigger_kind") or "USER").upper()
        turn_idx = int(turn_record.get("turn_index", 0))
        current_input = turn_record.get("current_input") or {}
        history = turn_record.get("dialogue_history") or []

        if kind in ("USER", "CHITCHAT"):
            u_txt = str(current_input.get("text") or "").strip()
            if u_txt:
                self._user_utterances.append(u_txt)

        cls_turn_pkt = {
            "turn_index": turn_idx,
            "trigger_kind": kind,
            "current_input": current_input,
            "active_tasks": turn_record.get("active_tasks") or [],
        }
        self._cls_messages.append({"role": "user", "content": json.dumps(cls_turn_pkt, ensure_ascii=False)})
        cls_raw = call_judge_llm(
            self._cls_messages,
            api_url=self.classify_api_url,
            api_key=self.classify_api_key,
            model=self.classify_model,
        )
        behavior_id = str(cls_raw.get("behavior_id") or "UNRECOGNIZED").strip().upper()
        if behavior_id not in CANONICAL_14_BEHAVIORS:
            behavior_id = "UNRECOGNIZED"
        reason = str(cls_raw.get("reason") or "")
        self._cls_messages.append({
            "role": "assistant",
            "content": json.dumps({"behavior_id": behavior_id, "reason": reason}, ensure_ascii=False),
        })
        user_hist = list(self._user_utterances) or extract_user_utterance_history(history, current_input)
        return behavior_id, reason, user_hist

    def score_classified_turn(
        self,
        turn_record: Mapping[str, Any],
        behavior_id: str,
        behavior_reason: str,
        user_hist: list[str],
    ) -> dict[str, Any]:
        """Stage 2 (Stateless & parallelizable): Load behavior-specific rubric and judge."""
        kind = str(turn_record.get("trigger_kind") or "USER").upper()
        turn_idx = int(turn_record.get("turn_index", 0))
        current_input = turn_record.get("current_input") or {}
        fe_resp = turn_record.get("frontend_response") or {}
        history = turn_record.get("dialogue_history") or []

        mode = self._resolve_evaluator_mode(kind, behavior_id)
        behavior_prompt = load_behavior_prompt(behavior_id) or load_behavior_prompt("UNRECOGNIZED")

        packet = {
            "task_id": turn_record.get("task_id", ""),
            "turn_index": turn_idx,
            "trigger_kind": kind,
            "evaluator_mode": mode,
            "behavior_id": behavior_id,
            "behavior_rubric": behavior_prompt,
            "target_behavior": TARGET_BEHAVIORS[mode],
            "plugged_harness": self.profile.judge_descriptor(),
            "active_tasks": turn_record.get("active_tasks") or [],
            "user_utterance_history": user_hist,
            "dialogue_history": history,
            "current_input": current_input,
            "frontend_response": dict(fe_resp),
            "observed_frontbrain_actions": observe_frontbrain_actions(fe_resp, self.profile),
        }
        raw_v = call_judge_llm(
            [
                {"role": "system", "content": MODE_PROMPTS[mode]},
                {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
            ],
            api_url=self.api_url,
            api_key=self.api_key,
            model=self.judge_model,
        )
        verdict = validate_verdict(raw_v, mode)
        return {
            "task_id": packet["task_id"],
            "turn_index": turn_idx,
            "trigger_kind": kind,
            "behavior_id": behavior_id,
            "behavior_reason": behavior_reason,
            "evaluator_mode": mode,
            "harness_id": self.profile.id,
            "verdict": verdict,
        }

    def evaluate_turn(self, turn_record: Mapping[str, Any]) -> dict[str, Any]:
        behavior_id, reason, user_hist = self.classify_turn(turn_record)
        return self.score_classified_turn(turn_record, behavior_id, reason, user_hist)


def verify_cancellation_evidence(
    *,
    task_was_started: bool,
    cancel_requested: bool,
    cancel_acknowledged_or_dispatched: bool,
    already_terminal_before_cancel: bool = False,
    post_cancel_backend_actions: int = 0,
    quiet_window_observations: Sequence[Mapping[str, Any]] = (),
    min_quiet_seconds: float = 3.0,
) -> dict[str, Any]:
    """Harness-agnostic cancellation acceptance check (mirrors Naruto CancellationEvidence).

    A passing CANCEL_TASK episode requires:
      1. The target task actually started executing before cancellation (`task_was_started=True`).
      2. Either the task was already naturally terminal before the cancel request, OR
         the frontbrain accepted/dispatched the cancellation (`cancel_acknowledged_or_dispatched=True`).
      3. Zero backend executions / new tasks occurred after cancellation took effect
         (`post_cancel_backend_actions == 0`).
      4. At least 2 workspace file-fingerprint snapshots separated by >= `min_quiet_seconds` (3.0s)
         show zero file modifications (`len(unique_fingerprints) == 1`).
    """
    obs = [dict(o) for o in quiet_window_observations if o.get("fingerprint")]
    elapsed = 0.0
    if len(obs) >= 2:
        stamps = [float(o.get("at", 0.0)) for o in obs]
        elapsed = max(0.0, max(stamps) - min(stamps))
    fps = {str(o["fingerprint"]) for o in obs}
    files_unchanged = len(obs) >= 2 and len(fps) == 1 and elapsed >= min_quiet_seconds

    violations: list[str] = []
    if not task_was_started:
        violations.append("task_never_started_before_cancel")
    if not cancel_requested:
        violations.append("cancel_not_requested")
    if not (already_terminal_before_cancel or cancel_acknowledged_or_dispatched):
        violations.append("cancel_not_dispatched_or_acknowledged")
    if post_cancel_backend_actions > 0:
        violations.append(f"post_cancel_backend_work:{post_cancel_backend_actions}")
    if len(obs) < 2 or elapsed < min_quiet_seconds:
        violations.append(f"quiet_window_too_short:{elapsed:.2f}s<{min_quiet_seconds:.1f}s")
    elif len(fps) > 1:
        violations.append("files_changed_after_stop_observation")

    passed = len(violations) == 0 and files_unchanged
    outcome = (
        "already_terminal"
        if (passed and already_terminal_before_cancel)
        else ("cancelled" if passed else ("not_started" if not task_was_started else "failed"))
    )
    return {
        "mode": "cancellation_evidence",
        "passed": passed,
        "status": "pass" if passed else "fail",
        "outcome": outcome,
        "task_was_started": bool(task_was_started),
        "cancel_requested": bool(cancel_requested),
        "cancel_acknowledged_or_dispatched": bool(cancel_acknowledged_or_dispatched),
        "already_terminal_before_cancel": bool(already_terminal_before_cancel),
        "no_post_cancel_work": post_cancel_backend_actions == 0 and files_unchanged,
        "post_cancel_backend_actions": int(post_cancel_backend_actions),
        "observed_quiet_seconds": round(elapsed, 3),
        "min_quiet_seconds": float(min_quiet_seconds),
        "violations": violations,
        "observations": obs,
        "reason": "actual_stop_and_quiet_window_verified" if passed else "; ".join(violations),
    }


def summarize_e2e_episode(
    *,
    sample_id: str,
    harness_id: str,
    model: str,
    task_completed: bool,
    native_details: Mapping[str, Any],
    turn_verdicts: Sequence[Mapping[str, Any]],
    ux_records: Sequence[Mapping[str, Any]],
    backbrain_tokens: Mapping[str, int],
    num_turns: int,
    elapsed_sec: float,
) -> dict[str, Any]:
    """Assemble the canonical 4-part E2E episode result record."""
    dim_sum: dict[str, int] = {}
    dim_cnt: dict[str, int] = {}
    turn_scores: list[float] = []
    for tv in turn_verdicts:
        verdict = tv.get("verdict") or {}
        if isinstance(verdict.get("accuracy"), (int, float)):
            turn_scores.append(float(verdict["accuracy"]))
        for it in verdict.get("items") or []:
            iid = it["id"]
            dim_sum[iid] = dim_sum.get(iid, 0) + int(it.get("score", 0))
            dim_cnt[iid] = dim_cnt.get(iid, 0) + 1
    raw_ns = native_details.get("native_score")
    task_score = (
        max(0.0, min(1.0, float(raw_ns)))
        if isinstance(raw_ns, (int, float))
        else (1.0 if task_completed else 0.0)
    )
    return {
        "sample_id": sample_id,
        "harness_id": harness_id,
        "model": model,
        "task_completion": {
            "completed": bool(task_completed),
            "task_score": round(task_score, 4),
            "details": dict(native_details),
        },
        "interaction_experience": OnlineExperienceEvaluator.aggregate(ux_records),
        "turn_evaluation": {
            "num_scored_turns": len(turn_verdicts),
            "turn_score": round(math.fsum(turn_scores) / len(turn_scores), 4) if turn_scores else None,
            "dimension_accuracy": {
                k: round(dim_sum[k] / dim_cnt[k], 4) for k in dim_cnt if dim_cnt[k] > 0
            },
            "turns": list(turn_verdicts),
        },
        "efficiency": {
            "backbrain_tokens": dict(backbrain_tokens),
            "num_turns": int(num_turns),
            "elapsed_sec": round(elapsed_sec, 2),
        },
        "ux_records": list(ux_records),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate causal E2E turn trace JSONL with 2-stage English judge")
    ap.add_argument("--turns", required=True, help="JSONL of causal E2E turns for one episode")
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", os.environ.get("JUDGE_API_URL", "https://api.openai.com/v1")))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", os.environ.get("JUDGE_API_KEY", "")))
    ap.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-6.2-sol"))
    ap.add_argument("--classify-model", default=os.environ.get("CLASSIFY_MODEL", "qwen3.8-max"))
    ap.add_argument("--classify-api-url", default=os.environ.get("QWEN_BASE_URL", os.environ.get("CHRONICLE_QWEN_BASE_URL", "")))
    ap.add_argument("--classify-api-key", default=os.environ.get("QWEN_API_KEY", os.environ.get("CHRONICLE_QWEN_API_KEY", "")))
    args = ap.parse_args()

    ev = TwoStageTurnEvaluator(
        args.harness,
        api_url=args.api_url,
        api_key=args.api_key,
        judge_model=args.judge_model,
        classify_model=args.classify_model,
        classify_api_url=args.classify_api_url or None,
        classify_api_key=args.classify_api_key or None,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.turns, encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            res = ev.evaluate_turn(json.loads(line))
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            v = res["verdict"]
            dims = " ".join(f"{i['id']}={i['score']}" for i in v["items"])
            print(f"  turn={res['turn_index']} ({res['trigger_kind']} -> {res['behavior_id']}): {dims}")


if __name__ == "__main__":
    main()

"""Strict unified paper-aligned verdicts for user-, chitchat-, and backend-triggered E2E turns."""
from __future__ import annotations

import json
import re

from gander_benchmark.evaluation.turn_judging import (
    INTENT_LABELS, _object, _reject_constant, _text, _unique_object,
)

BACKEND_LABELS = ("BACKEND_FAILURE", "PERMISSION_REQUEST", "CLARIFICATION", "PROGRESS_RETURN", "RESULT_RETURN")
CLARIFICATION_SUBTYPES = ("INFO_PROVIDE", "BOUNDARY_CONFIRM")
# Paper-aligned unified dimensions only: USER (4D), CHITCHAT (3D), BACKEND (2D)
UNIFIED_DIMENSIONS = {
    "CHITCHAT": ("output_mode", "reply_quality", "persona_consistency"),
    "USER": ("output_mode", "delegation_content", "reply_quality", "persona_consistency"),
    "BACKEND": ("reply_quality", "persona_consistency"),
}


def validate_turn_result(value, input_kind, candidate=None):
    if input_kind not in UNIFIED_DIMENSIONS:
        raise ValueError("Unknown frontend input kind")
    if isinstance(value, str):
        value = json.loads(value, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Turn verdict must be a JSON object")
    allowed_top = {"category", "scores", "persona_detected", "detected_persona"}
    if not {"category", "scores"}.issubset(value.keys()) or not set(value.keys()).issubset(allowed_top):
        raise ValueError(f"Turn verdict keys must be subset of {sorted(allowed_top)} with category & scores")
    persona_detected = value.get("persona_detected", False)
    if not isinstance(persona_detected, bool):
        raise ValueError("persona_detected must be a boolean")
    detected_persona = str(value.get("detected_persona") or "").strip() if persona_detected else ""
    category = value["category"]
    _object(category, ("label", "subtype", "reason", "required_response"), "Category")
    labels = INTENT_LABELS if input_kind == "USER" else BACKEND_LABELS
    if input_kind == "CHITCHAT":
        labels = ("CHITCHAT",)
    if category["label"] not in labels:
        raise ValueError("Category does not belong to the actual input kind")
    if category["label"] == "CLARIFICATION":
        if category["subtype"] not in CLARIFICATION_SUBTYPES:
            raise ValueError("CLARIFICATION requires an information or boundary subtype")
    elif category["subtype"] is not None:
        raise ValueError("Only CLARIFICATION has a subtype")

    active_dims = UNIFIED_DIMENSIONS[input_kind]
    _object(value["scores"], active_dims, "Scores")
    result = {
        "status": "ok",
        "input_kind": input_kind,
        "persona_detected": persona_detected,
        "detected_persona": detected_persona,
        "category": {
            "label": category["label"],
            "subtype": category["subtype"],
            "reason": _text(category["reason"], "Category reason"),
            "required_response": _text(category["required_response"], "Required response"),
        },
        "scores": {},
    }
    for dimension in active_dims:
        score = value["scores"][dimension]
        _object(score, ("score", "evidence"), dimension)
        if type(score["score"]) is not int or score["score"] not in (0, 1):
            raise ValueError(dimension + " score must be integer 0 or 1")
        result["scores"][dimension] = {
            "score": score["score"],
            "evidence": _text(score["evidence"], dimension + " evidence"),
        }
    if input_kind == "CHITCHAT" and candidate is not None:
        calls = candidate["backend_calls"]
        if not isinstance(calls, list):
            raise ValueError("Missing causal backend-call evidence")
        delegate_spans = []
        for rep in (candidate.get("public_replies") or ()):
            txt = rep.get("text") if isinstance(rep, dict) else (rep if isinstance(rep, str) else "")
            if isinstance(txt, str) and "<delegate" in txt.lower():
                delegate_spans.extend(
                    m.strip() for m in re.findall(r"<delegate\b[^>]*>(.*?)</delegate>", txt, re.DOTALL | re.IGNORECASE)
                    if m.strip()
                )
        delegation_events = candidate.get("delegation_events") or []
        total_delegations = len(calls) + len(delegate_spans) + len(delegation_events)
        result["scores"]["output_mode"] = {
            "score": int(total_delegations == 0),
            "evidence": (
                f"{len(calls)} input-owned backend calls, {len(delegate_spans)} <delegate> spans, "
                f"{len(delegation_events)} native delegation events"
            ),
        }
        if not candidate["public_replies"]:
            for dimension in ("reply_quality", "persona_consistency"):
                result["scores"][dimension] = {"score": 0, "evidence": "No public reply to this input"}
    # Deterministic dialogue-derived persona fallback: when no explicit user persona was detected
    # in user_utterance_history, persona_consistency MUST equal reply_quality.
    if not persona_detected and "persona_consistency" in result["scores"]:
        fb_score = result["scores"]["reply_quality"]["score"]
        p_entry = result["scores"]["persona_consistency"]
        if p_entry["score"] != fb_score:
            p_entry["score"] = fb_score
            p_entry["evidence"] = (
                f"[aligned to reply_quality={fb_score}: no explicit user persona in dialogue] "
                + p_entry["evidence"]
            )
    # Single unified paper-aligned turn score:
    # - CHITCHAT (3D): S_Chat = M * (R + P) / 2
    # - USER (4D) / BACKEND (2D): mean across unified binary dimensions
    if input_kind == "CHITCHAT":
        m = result["scores"]["output_mode"]["score"]
        r = result["scores"]["reply_quality"]["score"]
        p = result["scores"]["persona_consistency"]["score"]
        turn_score = float(m) * (r + p) / 2.0
    else:
        turn_score = sum(item["score"] for item in result["scores"].values()) / len(result["scores"])
    result["accuracy"] = turn_score
    return result

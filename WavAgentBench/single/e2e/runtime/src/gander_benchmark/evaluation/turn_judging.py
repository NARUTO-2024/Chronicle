"""Validate the two independent turn-level judgments; classify intent diagnostically."""
from __future__ import annotations

import json
from typing import Any

INTENT_LABELS = (
    "REQ_ADD", "REQ_REPLACE", "REQ_WITHDRAW", "SELF_CORRECT",
    "QUERY_PROGRESS", "QUERY_RESULT", "QUERY_REASON", "CANCEL_TASK",
    "INITIAL", "ORDINARY",
)


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Judge JSON contains a duplicate field: " + key)
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError("Judge JSON contains a non-finite constant: " + value)


def _object(value, fields, label):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(label + " must contain exactly: " + ", ".join(fields))


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(label + " must be a nonempty string")
    return value.strip()


def validate_turn_result(value: Any) -> dict:
    """Accept a parsed JSON object or strict JSON text; never repair a verdict.

    Technical exclusions are the runner's responsibility.  A valid judge answer
    always has two binary scores; category labels do not contribute a third score.
    """
    if isinstance(value, str):
        value = json.loads(value, object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant)
    _object(value, ("intent", "backend", "public_reply"), "Turn verdict")
    intent = value["intent"]
    _object(intent, ("label", "reason", "required_response"), "Intent")
    if not isinstance(intent["label"], str) or intent["label"] not in INTENT_LABELS:
        raise ValueError("Unknown turn intent label")
    result = {"status": "ok", "intent": {
        "label": intent["label"],
        "reason": _text(intent["reason"], "Intent reason"),
        "required_response": _text(intent["required_response"], "Required response"),
    }}
    for dimension in ("backend", "public_reply"):
        item = value[dimension]
        _object(item, ("score", "evidence"), dimension)
        if type(item["score"]) is not int or item["score"] not in (0, 1):
            raise ValueError(dimension + " score must be integer 0 or 1")
        result[dimension] = {"score": item["score"],
                             "evidence": _text(item["evidence"], dimension + " evidence")}
    points = result["backend"]["score"] + result["public_reply"]["score"]
    result.update(accuracy=points / 2, all_correct=points == 2)
    return result

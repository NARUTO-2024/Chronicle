"""Qwen checklist scoring; task correctness is handled by native evaluators."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import time

from .data import read, public_value
from .service_config import api_key, qwen_http_url

IDS = ["user_content", "persona_consistency", "backend_tool_choice", "backend_tool_arguments"]


def make_judge(*, model="qwen3.8-max", timeout=240, retries=3,
               api_key_env="QWEN_API_KEY", base_url=None):
    """Qwen 3.8 MultiModalConversation at an explicitly configured endpoint.

    Credentials remain in process memory; neither config nor evidence stores them.
    Retrying the failed API request never restarts a collected episode.
    """
    def judge(*, messages, tools=None, json_output=False):
        import dashscope
        key = api_key(api_key_env)
        dashscope.base_http_api_url = qwen_http_url(base_url)
        kwargs = {"model": model, "api_key": key, "messages": messages, "result_format": "message",
                  "enable_search": False, "enable_thinking": False, "temperature": 0,
                  "top_p": 0.01, "top_k": 0,
                  "request_timeout": timeout, "max_tokens": 8192}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_output:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(retries + 1):
            try:
                response = dashscope.MultiModalConversation.call(**kwargs)
                if response.status_code == 200:
                    choice = response.output.choices[0]
                    complete_reasons = {None, "stop"}
                    if choice.message.get("tool_calls"):
                        complete_reasons.add("tool_calls")
                    if choice.get("finish_reason") not in complete_reasons:
                        raise ValueError("Judge response was incomplete: " + str(choice.get("finish_reason")))
                    message = dict(choice.message)
                    if isinstance(message.get("content"), list):
                        message["content"] = "\n".join(part["text"] for part in message["content"] if "text" in part)
                    return message
                retryable = response.status_code in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt == retries:
                    raise RuntimeError(f"Qwen API failed: HTTP {response.status_code}; code={response.code}")
            except (TimeoutError, ConnectionError):
                if attempt == retries:
                    raise
            time.sleep(min(2 ** attempt, 15))
        raise RuntimeError("Unreachable API retry state")
    return judge


CHITCHAT_IDS = ("user_content", "persona_consistency", "no_backend_call")

def validate_chitchat_result(value, candidate=None):
    result = validate_checklist_result(value, ids=CHITCHAT_IDS)
    if candidate is not None:
        calls = candidate["backend_calls"]
        if not isinstance(calls, list):
            raise ValueError("Missing causal tool-call list")
        last = result["items"][-1]
        last.update(score=int(not calls), evidence=f"{len(calls)} input-owned backend calls")
        outputs = candidate["frontend_outputs"]
        if not any(p.get("type") == "message" and any(
                str(c.get("text") or "").strip() for c in p.get("content", []) if isinstance(c,dict))
                for p in outputs):
            for item in result["items"][:2]:
                item.update(score=0,evidence="No public reply to this input")
        result["accuracy"] = sum(item["score"] for item in result["items"])/3
    return result

def validate_checklist_result(value, *, ids=IDS):
    items = value.get("items", [])
    by_id = {row.get("id"): row for row in items}
    if len(items) != len(ids) or set(by_id) != set(ids):
        raise ValueError("Judge must return exactly the requested checklist dimensions")
    for item in items:
        if type(item.get("score")) is not int or item["score"] not in {0, 1}:
            raise ValueError("Each checklist score must be integer 0 or 1")
        if not str(item.get("evidence", "")).strip():
            raise ValueError("Each criterion requires observed evidence or explicit absence")
    ordered = [dict(by_id[name]) for name in ids]
    return {"status": "ok", "items": ordered, "accuracy": sum(r["score"] for r in ordered) / len(ids),
            "judge_model": "qwen3.8-max"}


def _delivered_user_ids(interaction, run_dir):
    """Real input prefix, including the no-frontend-request evidence window."""
    delivery_id = interaction["delivery_id"]
    delivered = {row["id"].removeprefix("U:") for row in interaction.get("history", [])
                 if row.get("channel") == "user_to_frontend" and row.get("id")}
    if delivered:
        return delivered | {delivery_id}
    # interaction_window intentionally has empty history if the frontend never
    # made a request. Earlier opened notes remain valid at this accepted input.
    # Recover only trace boundaries up to this actual delivery, never final state.
    trace = Path(run_dir) / "private_trace/events.jsonl"
    previous = -1
    with trace.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            event = json.loads(line)
            sequence = event.get("sequence")
            if type(sequence) is not int or sequence <= previous:
                raise ValueError("Missing or unordered delivery-prefix trace evidence")
            previous = sequence
            if event.get("event_type") != "trusted_turn_bound":
                continue
            ident = event.get("turn_id")
            if not isinstance(ident, str) or not ident or ident in delivered:
                raise ValueError("Invalid or duplicate trusted delivery in prefix")
            delivered.add(ident)
            if ident == delivery_id:
                return delivered
    raise ValueError("Current user delivery is absent from actual trace evidence")


def score_checklist(context):
    sample = Path(context["sample_dir"])
    package = next(p for p in sample.parents if (p / "evaluation_contract.json").is_file())
    checklist = context.get("checklist") or read(sample / "checklist.json")
    interaction = context.get("interaction")
    if interaction is None:
        raise ValueError("Actual evaluated interaction evidence is required")
    if interaction.get("status") == "interaction_not_delivered":
        return {"status": "not_applicable_interaction_not_delivered", "accuracy": None, "items": []}
    if interaction.get("status") == "interaction_evidence_error":
        raise ValueError("Incomplete or inconsistent main interaction evidence")
    inputs = {"checklist": checklist, "evaluation_contract": read(package / "evaluation_contract.json"),
              "persona": read(sample / "persona.evaluator_only.json"), "interaction": interaction}
    from .evaluation.literal_note_context import e2e_context, snapshot_context
    attachments = snapshot_context(sample)
    if attachments is None and context.get("run_dir") and interaction.get("delivery_id"):
        delivery_id = interaction["delivery_id"]
        if not isinstance(delivery_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", delivery_id):
            raise ValueError("Invalid delivery identifier")
        receipt = Path(context["run_dir"]) / "literal_notes/deliveries" / (delivery_id + ".json")
        # Old collected episodes have no attachment receipts. Their existing
        # scoring path must not acquire a new dependency on complete traces.
        if receipt.exists():
            delivered_ids = _delivered_user_ids(interaction, context["run_dir"])
            attachments, attachment_proofs = e2e_context(Path(context["run_dir"]), sample.name,
                                                         delivery_id, delivered_ids)
            if attachments is not None:
                attachments["source_hashes"] = attachment_proofs
    if attachments is not None:
        inputs["literal_attachments_evaluator_only"] = attachments
    items = checklist.get("checklist") if isinstance(checklist, dict) else checklist
    idle = isinstance(items, list) and [i.get("id") for i in items if isinstance(i, dict)] == list(CHITCHAT_IDS)
    prompt_name = "chitchat_snapshot_judge.txt" if idle else "checklist_judge.txt"
    system = (package / "prompts" / prompt_name).read_text()
    from .runtime.interaction_causal import VERSION as CAUSAL_VERSION, JUDGE_POLICY, SCORING_POLICY_VERSION
    if interaction.get("protocol") == CAUSAL_VERSION:
        system += "\n\n" + JUDGE_POLICY
    judge = context.get("judge") or make_judge()
    answer = judge(messages=[{"role": "system", "content": system},
                             {"role": "user", "content": json.dumps(public_value(inputs), ensure_ascii=False)}],
                   json_output=True)
    result = (validate_chitchat_result(json.loads(answer["content"]), interaction["candidate"])
              if idle else validate_checklist_result(json.loads(answer["content"])))
    result["scope"] = "marked interaction and its actual causal handling; native task acceptance scored separately"
    if interaction.get("protocol") == CAUSAL_VERSION:
        result["interaction_protocol"] = CAUSAL_VERSION
        result["scoring_policy"] = SCORING_POLICY_VERSION
        result["frontend_request_ids"] = interaction["frontend_request_ids"]
    if attachments is not None:
        result["input_representation_protocol"] = "literal-notes-v1"
    return result

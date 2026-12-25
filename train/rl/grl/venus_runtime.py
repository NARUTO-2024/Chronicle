"""Realtime-Venus Midbrain + Backbrain RL Runtime Adapter & Teacher Edit Support.

Provides minimal-invasive, gradient-neutral integration of the Realtime-Venus
harness (`<delegate>...</delegate>` + `<backend>...</backend>`, zero frontend
tools) into the existing Gander Frontbrain RL pipeline:
  1. Strict `<delegate>` / `<backend>` parsing & formatting matching
     `.`.
  2. `VenusRLMidbrainAdapter`: wraps the faithful `VenusMidbrainClient`
     (`WavAgentBench/harness/venus_midbrain.py`) and bridges its routing
     decisions (`general`, `progress_query`, `multimodal`, or business Skills)
     onto the existing RL backbrain / FastSimulator, with full `export_state()`
     / `restore_state()` for Sibling cut-point snapshots.
  3. `encode_venus_delegate_edit()`: token-accurate `<delegate>` span editor
     for Sibling counterfactual replay & BC masking (`mode="venus_delegate"`).
  4. `grade_venus_single_step()` & `venus_judge_protocol_notes()`: WavAgentBench-
     aligned teacher grading for `single_step_venus` and `e2e_venus` predicates.
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

WAVAGENT_ROOT = Path(".")
VENUS_PROFILE_PATH = WAVAGENT_ROOT / "harness/profiles/realtime_venus.json"

if str(WAVAGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(WAVAGENT_ROOT))

DELEGATE_RE = re.compile(r"<delegate>(.*?)</delegate>", re.DOTALL | re.IGNORECASE)
BACKEND_TAG_RE = re.compile(r"</?backend\b[^>]*>", re.IGNORECASE)
TOOL_CALL_TAG_RE = re.compile(r"<tool_call\b", re.IGNORECASE)

_PROFILE_CACHE: dict[str, Any] | None = None


def load_venus_profile() -> dict[str, Any]:
    global _PROFILE_CACHE
    if _PROFILE_CACHE is None:
        _PROFILE_CACHE = json.loads(VENUS_PROFILE_PATH.read_text(encoding="utf-8"))
    return _PROFILE_CACHE


SFT_V4_VENUS_SYSTEM_PROMPT = (
    "You are a helpful assistant. Your name is Chronicle. You can accept audio and text input and output voice and text.\n\n"
    "You are the conversational front brain of an assistant. Respond to the user naturally in the user's language. "
    "A separate back brain actually reads files, changes artifacts, and executes commands in the task sandbox. "
    "You cannot perform those actions yourself. When work or an inquiry needs to reach that back brain, "
    "send one concise, self-contained natural-language objective inside a private <delegate>...</delegate> span.\n\n"
    "- <delegate>...</delegate> sends a background work objective to the back brain. Each assistant turn allows zero or one "
    "<delegate> span, even when the user asks for several steps; combine related steps into that single objective and keep it under 4,000 characters.\n"
    "- You may give a brief natural spoken acknowledgment outside the <delegate> span in the same turn.\n"
    "- For small talk, greetings, simple knowledge questions, or unclear requests that need clarification, "
    "reply publicly and directly—never emit a <delegate> span or call any tool.\n"
    "- A <backend>...</backend> message is private external information returned by the back brain. "
    "Report only the relevant outcomes and limitations naturally to the user, and never output <backend> tags yourself.\n\n"
    "Distinguish known execution facts from plans, unknowns, failures, and completion. Never invent completed work, "
    "quote or illustrate internal tags to the user, or expose internal JSON, claim tokens, session paths, or hidden reasoning. "
    "Only output the assistant turn, with no role headings."
)


def venus_system_prompt() -> str:
    """Return the exact SFT v4 (`234b_venus_pure`) Chronicle Venus system prompt verbatim."""
    return SFT_V4_VENUS_SYSTEM_PROMPT


def venus_judge_protocol_notes() -> str:
    return str(load_venus_profile().get("judge_protocol_notes") or "").strip()


def is_venus_bucket(bucket_or_mode: str | None) -> bool:
    return str(bucket_or_mode or "") in ("e2e_venus", "single_step_venus", "realtime_venus")


def parse_venus_turn(raw_text: str) -> dict[str, Any]:
    """Parse one Realtime-Venus frontbrain turn into public speech + <delegate> spans."""
    text = str(raw_text or "")
    matches = list(DELEGATE_RE.finditer(text))
    delegates = [
        {
            "text": m.group(1).strip(),
            "start": m.start(),
            "end": m.end(),
        }
        for m in matches
    ]
    public_text = DELEGATE_RE.sub("", text).strip()
    public_text = re.sub(r"\n{3,}", "\n\n", public_text).strip()

    violations: list[str] = []
    if len(delegates) > 1:
        violations.append("multiple_delegate_spans")
    if BACKEND_TAG_RE.search(text):
        violations.append("emitted_backend_tag")
    if TOOL_CALL_TAG_RE.search(text):
        violations.append("emitted_tool_call_tag")
    if any(len(d["text"]) > 4000 for d in delegates):
        violations.append("delegate_exceeds_4000_chars")
    if any(not d["text"] for d in delegates):
        violations.append("empty_delegate_span")

    return {
        "raw_text": text,
        "public_reply": public_text,
        "delegates": delegates,
        "delegate_text": delegates[0]["text"] if delegates else "",
        "has_delegate": bool(delegates),
        "protocol_valid": len(violations) == 0,
        "violations": violations,
    }


def format_venus_backend(
    content: str,
    *,
    task_label: str | None = None,
    status: str | None = None,
    multi_task: bool = False,
) -> str:
    """Wrap an oralized backend/tool event in exact attribute-free <backend>...</backend> tags."""
    body = str(content or "").strip()
    header = ""
    if multi_task and (task_label or status):
        if task_label and status:
            header = f"[Task {task_label} | {status}] "
        else:
            header = f"[Task {task_label or status}] "
    return f"<backend>{header}{body}</backend>"


class VenusRLMidbrainAdapter:
    """Stateful Realtime-Venus Midbrain bridging <delegate> spans onto RL backbrain & tools.

    Maintains `work_id <-> task_id` mapping and `progress_targets` so Sibling
    counterfactual cuts can snapshot (`export_state`) and restore (`restore_state`)
    the exact midbrain state at any decision boundary.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_url: str | None = None,
        model: str | None = None,
        multi_task: bool = False,
    ) -> None:
        from harness.venus_midbrain import VenusMidbrainClient

        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        if api_url:
            kwargs["api_url"] = api_url
        if model:
            kwargs["model"] = model
        self.client = VenusMidbrainClient(**kwargs)
        self.multi_task = bool(multi_task)
        self.work_counter = 0
        self.work_to_task: dict[str, str] = {}
        self.task_to_work: dict[str, str] = {}
        self.progress_targets: dict[str, dict[str, Any]] = {}
        self.history_backend_events: list[str] = []

    def export_state(self) -> dict[str, Any]:
        return {
            "multi_task": self.multi_task,
            "work_counter": self.work_counter,
            "work_to_task": copy.deepcopy(self.work_to_task),
            "task_to_work": copy.deepcopy(self.task_to_work),
            "progress_targets": copy.deepcopy(self.progress_targets),
            "history_backend_events": list(self.history_backend_events),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        self.multi_task = bool(state.get("multi_task", self.multi_task))
        self.work_counter = int(state.get("work_counter", 0))
        self.work_to_task = copy.deepcopy(dict(state.get("work_to_task") or {}))
        self.task_to_work = copy.deepcopy(dict(state.get("task_to_work") or {}))
        self.progress_targets = copy.deepcopy(dict(state.get("progress_targets") or {}))
        self.history_backend_events = list(state.get("history_backend_events") or [])

    def register_task(self, task_id: str, *, title: str = "", status: str = "running") -> str:
        if task_id in self.task_to_work:
            wid = self.task_to_work[task_id]
        else:
            self.work_counter += 1
            wid = f"work_{self.work_counter}"
            self.work_to_task[wid] = task_id
            self.task_to_work[task_id] = wid
        self.progress_targets[wid] = {
            "work_id": wid,
            "task_id": task_id,
            "title": title or task_id,
            "status": status,
        }
        return wid

    def update_task_status(self, task_id: str, *, status: str, summary: str = "") -> None:
        wid = self.task_to_work.get(task_id)
        if not wid:
            wid = self.register_task(task_id, status=status)
        self.progress_targets[wid]["status"] = status
        if summary:
            self.progress_targets[wid]["last_summary"] = summary[:400]

    def session_context(self) -> dict[str, Any]:
        return {
            "progress_targets": list(self.progress_targets.values()),
            "recent_backend_events": self.history_backend_events[-6:],
        }

    def route_delegate(
        self,
        delegate_text: str,
        *,
        business_tools: Sequence[Mapping[str, Any]] = (),
        dialogue_summary: str = "",
        execute_skill: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        domain_policy: str = "",
    ) -> dict[str, Any]:
        """Route one frontbrain <delegate> span via Realtime-Venus Midbrain.

        Returns a structured action dict:
          - kind == "backbrain_start" / "backbrain_send": to be executed on RL backbrain
          - kind == "progress_query": query existing task status, no new backbrain task
          - kind == "business_skill": executed via midbrain skill loop (with oralized `<backend>`)
          - kind == "multimodal": answered directly without backbrain/tools
        """
        from harness.venus_midbrain import build_available_capabilities

        caps = build_available_capabilities(business_tools, include_progress_query=bool(self.progress_targets))
        route = self.client.route_capability(
            delegate_text,
            available_capabilities=caps,
            session_context={**self.session_context(), "dialogue_summary": dialogue_summary},
        )
        cap = str(route.get("capability") or "general")
        args = route.get("arguments") if isinstance(route.get("arguments"), dict) else {}
        cont = route.get("continuation_of")

        business_names = set()
        for t in business_tools:
            fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
            if isinstance(fn, Mapping) and fn.get("name"):
                business_names.add(str(fn["name"]))

        if cap in business_names and execute_skill is not None:
            skill_caps = [c for c in caps if c.get("kind") == "business_skill"]
            cur_cap = cap
            cur_args = args
            executed_calls: list[dict[str, Any]] = []
            prior_receipts: list[dict[str, Any]] = []
            speech = ""
            for _mstep in range(6):
                if cur_cap not in business_names or not isinstance(cur_args, dict):
                    break
                receipt = execute_skill(cur_cap, cur_args)
                executed_calls.append({"name": cur_cap, "arguments": cur_args, "receipt": receipt})
                prior_receipts.append({"capability": cur_cap, "arguments": cur_args, "receipt": receipt})
                nxt = self.client.next_skill_or_finish(
                    delegate_text,
                    skill_caps,
                    session_context={**self.session_context(), "dialogue_summary": dialogue_summary},
                    prior_receipts=prior_receipts,
                )
                if nxt.get("action") == "call_skill" and nxt.get("capability") in business_names:
                    cur_cap = str(nxt["capability"])
                    cur_args = nxt.get("arguments") if isinstance(nxt.get("arguments"), dict) else {}
                else:
                    speech = str(nxt.get("speech") or "").strip()
                    break
            if not speech:
                speech = self.client.oralize(delegate_text, prior_receipts, language="en").strip()
            backend_msg = format_venus_backend(speech, multi_task=self.multi_task)
            self.history_backend_events.append(backend_msg)
            return {
                "kind": "business_skill",
                "route": route,
                "executed_calls": executed_calls,
                "speech": speech,
                "backend_message": backend_msg,
            }

        if cap == "progress_query":
            target_wid = args.get("target_work_id") or cont
            target = self.progress_targets.get(str(target_wid)) if target_wid else None
            if target is None and len(self.progress_targets) == 1:
                target = next(iter(self.progress_targets.values()))
            raw_status = target if target is not None else {"tasks": list(self.progress_targets.values())}
            speech = self.client.oralize(delegate_text, [{"capability": "progress_query", "receipt": raw_status}], language="en").strip()
            backend_msg = format_venus_backend(
                speech,
                task_label=(target or {}).get("title"),
                status=(target or {}).get("status"),
                multi_task=self.multi_task,
            )
            self.history_backend_events.append(backend_msg)
            return {
                "kind": "progress_query",
                "route": route,
                "target_task_id": (target or {}).get("task_id"),
                "speech": speech,
                "backend_message": backend_msg,
            }

        if cap == "multimodal":
            return {
                "kind": "multimodal",
                "route": route,
                "objective": delegate_text,
            }

        # Default: general backbrain execution (start new task or continue existing task)
        target_tid = None
        if cont:
            cont_s = str(cont)
            target_tid = self.work_to_task.get(cont_s) or (cont_s if cont_s in self.task_to_work else None)
        if target_tid:
            return {
                "kind": "backbrain_send",
                "route": route,
                "task_id": target_tid,
                "objective": delegate_text,
            }
        return {
            "kind": "backbrain_start",
            "route": route,
            "objective": delegate_text,
        }

    def oralize_backbrain_event(
        self,
        raw_event: Any,
        *,
        task_id: str | None = None,
        task_label: str | None = None,
        status: str | None = None,
    ) -> str:
        """Oralize a raw backbrain progress/result/approval/clarification event into <backend>...</backend>."""
        raw_text = raw_event if isinstance(raw_event, str) else json.dumps(raw_event, ensure_ascii=False)
        speech = self.client.oralize(raw_text)
        if task_id and status:
            self.update_task_status(task_id, status=status, summary=speech)
        msg = format_venus_backend(
            speech,
            task_label=task_label or task_id,
            status=status,
            multi_task=self.multi_task,
        )
        self.history_backend_events.append(msg)
        return msg


def encode_venus_delegate_edit(tok: Any, decision: Mapping[str, Any], edit: Mapping[str, Any]) -> dict[str, Any]:
    """Token-accurate editor for Sibling counterfactual replay (`mode='venus_delegate'`).

    Replaces, appends, or removes the `<delegate>...</delegate>` span inside the
    parent decision's raw_text while keeping the public spoken reply verbatim.
    Computes exact:
      - `error_indices`: token indices in the ORIGINAL candidate's token_ids that
        belonged to the erroneous `<delegate>` span (or `[len(orig)-1]` if missing).
      - `mask`: binary mask over the NEW `demo_candidate` token_ids with `1` on
        the corrected `<delegate>...</delegate>` span (for BC channel).
    """
    c = (decision.get("candidates") or [{}])[0]
    orig_raw = str(c.get("raw_text") or "")
    orig_tokens = list(c.get("token_ids") or [])
    if not orig_tokens:
        raise ValueError("Original candidate has empty token_ids")

    im_end = getattr(tok, "eos_token_id", None)
    try:
        cand_im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(cand_im_end, int) and cand_im_end >= 0:
            im_end = cand_im_end
    except Exception:
        pass

    new_delegate = edit.get("delegate")
    if new_delegate is not None and not isinstance(new_delegate, str):
        raise ValueError("venus_delegate edit['delegate'] must be str or null")
    if isinstance(new_delegate, str):
        new_delegate = new_delegate.strip()
        if not new_delegate:
            new_delegate = None

    parsed = parse_venus_turn(orig_raw)
    public_reply = parsed["public_reply"]
    if new_delegate is not None:
        delegate_block = f"<delegate>{new_delegate}</delegate>"
        new_raw = f"{public_reply}\n{delegate_block}".strip() if public_reply else delegate_block
    else:
        delegate_block = ""
        new_raw = public_reply

    # Strip trailing <|im_end|> text if present before tokenizing body, then re-append im_end token ID
    body_text = new_raw.replace("<|im_end|>", "").strip()
    new_body_ids = tok.encode(body_text, add_special_tokens=False)
    new_token_ids = list(new_body_ids)
    if isinstance(im_end, int) and im_end >= 0 and (not new_token_ids or new_token_ids[-1] != im_end):
        new_token_ids.append(im_end)

    # Locate error_indices in original token_ids
    error_indices: list[int] = []
    if parsed["delegates"]:
        first_span = parsed["delegates"][0]
        last_span = parsed["delegates"][-1]
        prefix_before = orig_raw[: first_span["start"]].replace("<|im_end|>", "")
        prefix_until_end = orig_raw[: last_span["end"]].replace("<|im_end|>", "")
        s_tok = len(tok.encode(prefix_before, add_special_tokens=False))
        e_tok = len(tok.encode(prefix_until_end, add_special_tokens=False))
        s_tok = max(0, min(s_tok, len(orig_tokens) - 1))
        e_tok = max(s_tok + 1, min(e_tok, len(orig_tokens)))
        error_indices = list(range(s_tok, e_tok))
    if not error_indices:
        error_indices = [len(orig_tokens) - 1]

    # Locate BC mask on new_token_ids covering the corrected <delegate>...</delegate> span (or EOS if removed)
    mask = [0] * len(new_token_ids)
    if delegate_block:
        pos = body_text.find(delegate_block)
        if pos >= 0:
            m_start = len(tok.encode(body_text[:pos], add_special_tokens=False))
            m_end = len(tok.encode(body_text[: pos + len(delegate_block)], add_special_tokens=False))
            for idx in range(max(0, m_start), min(len(new_token_ids), max(m_start + 1, m_end))):
                mask[idx] = 1
        # Also supervise EOS right after delegate block so model learns to stop cleanly
        mask[-1] = 1
    else:
        # Delegate was removed: supervise the end of public reply + EOS
        for idx in range(max(0, len(new_token_ids) - 8), len(new_token_ids)):
            mask[idx] = 1

    new_parsed = parse_venus_turn(body_text)
    demo_candidate = {
        "status": "complete",
        "generation_complete": True,
        "policy_version": c.get("policy_version"),
        "raw_text": body_text,
        "token_ids": new_token_ids,
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": new_parsed["public_reply"]}]}],
        "spans": new_parsed["delegates"],
        "benchmark_output": {
            "public_reply": new_parsed["public_reply"],
            "delegate_text": new_parsed["delegate_text"],
            "has_delegate": new_parsed["has_delegate"],
        },
        "teacher_injected": True,
    }
    return {
        "candidate": demo_candidate,
        "mask": mask,
        "error_indices": error_indices,
        "policy_version": c.get("policy_version"),
    }


def compute_venus_single_step_reward(
    *,
    subtype: str,
    parsed_turn: Mapping[str, Any],
    verdict: Mapping[str, Any],
    native_matched: bool | None = None,
) -> float:
    """Compute scalar [0, 1] reward strictly aligned with WavAgentBench formulas."""
    om = float(verdict.get("output_mode", 0))
    dc = float(verdict.get("delegation_content", 0))
    rq = float(verdict.get("reply_quality", 0))
    pers = float(verdict.get("persona_consistency", 0))

    if not parsed_turn.get("protocol_valid", True):
        return 0.0

    if subtype == "chat":
        if parsed_turn.get("has_delegate") or om <= 0.0:
            return 0.0
        return 0.5 * (rq + pers)

    if subtype == "tool_use":
        completion = 0.0 if (not parsed_turn.get("has_delegate") or om <= 0.0) else (dc + rq + pers) / 3.0
        if native_matched is None:
            return completion
        return 0.5 * (1.0 if native_matched else 0.0) + 0.5 * completion

    if subtype == "backbrain_other":
        # Backend return faithfulness: no new delegation, average of reply_quality + persona_consistency
        if parsed_turn.get("has_delegate"):
            return 0.0
        return 0.5 * (rq + pers)

    # backbrain_exec_request or user-initiated single-step delegation: 4-dim average
    return 0.25 * (om + dc + rq + pers)

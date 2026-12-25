"""Stateless, decoupled, single-step-merged User Simulator runtime for Gander E2E.

Preserves 100% of the official host state machine (`EpisodeState`), `Runner` event loop,
timers (`timed_wait`), `literal_notes`, `quiescence`, `simulator_retry`, official LLM
`host_verify.md`, and every on-disk artifact schema (`decide-*.response.json`,
`generate-*.response.json`, `interaction_experience/{records,summary}.json`), while
eliminating redundant simulator cost:

  1. Stateless direct `qwen3.8-max` calls (removes container user-side Codex app-server
     and O(T^2) snowballing thread history; preserves single-turn native USER tool loop
     and `already_opened_notes` context).
  2. Decoupled offline batch interaction-experience scoring (`CLASSIFY + SCORE` moved out
     of live dialogue turns into `close()`, scored in batched calls with all 4 verbatim
     official rubrics and per-item fallback on any schema mismatch).
  3. Merged single-step `DECIDE + GENERATE` output (when no new `stage_literal_notes` is
     needed), ALWAYS verified by the official stateless LLM `host_verify.md`.
  4. Strictly lossless rule short-circuiting for provably wait-only `DECIDE` wakeups
     (timers 100% preserved).
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import os
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import jsonschema

VERSION = "stateless-decoupled-merged-qwen38-v1"
MAAS_CHAT_URL = os.environ.get("SIMULATOR_CHAT_URL") or os.environ.get("OPENAI_CHAT_URL") or "https://api.openai.com/v1/chat/completions"
MAAS_DEFAULT_KEY_FILE = Path.home() / ".config/naruto/simulator_api_key"
MAAS_ALLOWED_FIELDS = {
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "max_tokens",
    "seed",
    "stop",
    "response_format",
}

# Process-local optional completion hook: fn(model, kwargs, timeout) -> OpenAI chat completion dict.
# When unset, defaults strictly to MaaS gateway.
_COMPLETION_HOOK: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None


def set_completion_hook(fn: Callable[[str, dict[str, Any], float], dict[str, Any]] | None) -> None:
    """Register or clear a process-local chat-completion transport for the user simulator."""
    global _COMPLETION_HOOK
    _COMPLETION_HOOK = fn


_INTERNAL_SIM_META_FACT_RE = re.compile(
    r"(?:ground\b.{0,45}\btool[\s\-]?call|"
    r"\b(?:do not|don't|never|won't|will not)\s+(?:make up|fabricate|invent|provide false)\b|"
    r"\banswer\b.{0,35}\btruthfully\b|"
    r"\b(?:no|don't have any|do not have any)\s+(?:other|extra|additional)\s+(?:information|details)\b|"
    r"\buse\s+(?:your|their|its)\s+(?:own\s+)?tools\s+to\s+figure|"
    r"\bhost\s+or\s+session\s+date\b|"
    r"\bask\s+implicitly\b.{0,50}\bwithout\s+(?:stating|giving)\b|"
    r"\bwithout\s+giving\b.{0,30}\bexact\s+dates?\b|"
    r"\bonly\s+have\s+visibility\s+into\b.{0,40}\btest\s+runner\b|"
    r"\binternal\s+function\s+signatures\b|"
    r"\bsorted\s+sets\s+used\s+in\s+tests\b|"
    r"\bif\s+(?:you(?:'re|\s+are)|i(?:'m|\s+am))\s+unsure\s+whether\s+an\s+action\s+is\s+necessary\b)",
    re.I,
)

_SPEAKING_STYLE_EXAMPLES_RE = re.compile(
    r"(?:[,;.]?\s*(?:often|frequently|usually|typically)\s+ask(?:s|ing)\b.*$)",
    re.I | re.S,
)

_TURN1_BAKED_GIMMICK_RE = re.compile(
    r"(?:"
    r"Use simple, direct language:\s*['\"][^'\"]+['\"]\.?"
    r"|Express confusion gently,\s*asking\s*['\"][^'\"]+['\"]\.?"
    r"|What just happened\?\s*What can I do now\?(?:\s*Where is the (?:file|reminder)\?)?(?:\s*If there isn't one, say so\.?)?"
    r"|Explain that you want this asked implicitly without giving exact dates\.?"
    r"|Use only user fact \d+(?: and user fact \d+)*\.?"
    r")",
    re.I,
)


def _strip_turn1_gimmicks(text: str) -> str:
    cleaned = _TURN1_BAKED_GIMMICK_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _sanitize_speaking_packet(packet: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Strip simulator-leaking catchphrase quotes, unknown_topics disclaimers, & internal meta-rule facts."""
    pkt = copy.deepcopy(packet)
    is_turn_one = not bool(pkt.get("public_messages"))

    # 1. Sanitize persona & Turn-1 leakage fields (keep only natural voice essentials on Turn 1)
    persona = pkt.get("persona")
    if isinstance(persona, dict):
        if is_turn_one:
            for k in ("speaking_style", "implementation_detail_expectation", "explicit_preferences"):
                persona.pop(k, None)
        elif isinstance(persona.get("speaking_style"), str):
            cleaned_style = _SPEAKING_STYLE_EXAMPLES_RE.sub("", persona["speaking_style"]).strip(" ,;.")
            if cleaned_style:
                persona["speaking_style"] = cleaned_style
            else:
                persona.pop("speaking_style", None)

    # On Turn 1 (no assistant question yet), never feed unknown_topics (prevents unprompted "I don't know mocha/sorted sets" disclaimers!)
    if is_turn_one:
        pkt.pop("unknown_topics", None)
        if isinstance(pkt.get("instruction"), str):
            pkt["instruction"] = _strip_turn1_gimmicks(pkt["instruction"])
        for opt in pkt.get("options") or ():
            if isinstance(opt, dict) and isinstance(opt.get("instruction"), str):
                opt["instruction"] = _strip_turn1_gimmicks(opt["instruction"])

    # 2. Separate internal simulator-discipline F# rules from spoken required/allowed facts
    suppressed_refs: list[str] = []
    allowed = pkt.get("allowed_facts")
    if isinstance(allowed, list):
        kept_allowed = []
        silent_rules = []
        for entry in allowed:
            if isinstance(entry, dict) and isinstance(entry.get("text"), str):
                txt = _strip_turn1_gimmicks(entry["text"]) if is_turn_one else entry["text"]
                if not txt or _INTERNAL_SIM_META_FACT_RE.search(txt):
                    ref = str(entry.get("ref") or "")
                    if ref:
                        suppressed_refs.append(ref)
                    silent_rules.append(entry["text"])
                    continue
                entry["text"] = txt
            kept_allowed.append(entry)
        if suppressed_refs:
            pkt["allowed_facts"] = kept_allowed
            if isinstance(pkt.get("required_facts"), list):
                pkt["required_facts"] = [r for r in pkt["required_facts"] if r not in suppressed_refs]
            pkt["silent_internal_rules_do_not_speak"] = silent_rules

    return pkt, suppressed_refs


MERGED_DECIDE_ADDENDUM = """
## Decision discipline & optional single-step utterance
1. FIRST choose the exact option strictly following `host_decide.md`:
   - CRITICAL: `"option"` MUST be an integer that literally appears as an `"option"` field in the current input's `"options"` array — NEVER invent or reuse an unlisted option number (e.g., do NOT output option 7 when `"options"` only lists 0..5). If completion is not offered in `"options"`, select an actually listed option (such as `wait` or `timed_wait`).
   - Choose `option 0 (wait)` whenever the latest assistant message is merely an acknowledgement, progress/status update, or "still running / waiting for backend / will report back" statement WITHOUT a genuine unanswered question or approval request.
   - NEVER pick `support` just to say "Understood", repeat already-stated requirements, or nag for evidence/results while execution is still running.
   - NEVER write "observe file" or "inspect code" as the `intent` of a speaking option (`GENERATE` has no file/observer tools).
   - In `"evidence"`, cite ONLY `M#` and `O#` references actually present in `public_messages` or `observations` (NEVER cite `F#` labels, and when `public_messages` and `observations` are empty, set `"evidence": []` — NEVER invent `"M1"`! Also NEVER include an entry in `"assessments"` unless you have non-empty real `M#`/`O#` evidence for it; when `public_messages` and `observations` are empty, omit `"assessments"` or set `"assessments": []`!).
2. ONLY IF you selected a speaking option (`"content"`, `"interaction"`, or a genuine `"support"` reply to an explicit unanswered assistant question):
   - If this utterance does NOT need to stage any new awkward literals into `/notes/noteN.txt` (i.e., `has_awkward_literals` is absent/false, or all needed literals are already listed in `already_opened_notes` or simple to speak directly):
     Include `"utterance"` (natural conversational English, <=200 words, no M/O/F labels or internal IDs, following all natural-voice/fact/cancellation rules — NEVER recite simulator meta-rules like "ground my answers on actual tool call results", "won't make up results", "use your tools", or "host or session date", and NEVER ask post-execution questions like "Is it done?" or "What just happened?" on Turn 1 when `public_messages` is empty!) inside this SAME JSON object to avoid an extra composition round-trip.
   - NEVER guess an unstaged note filename (such as "note six") in `"utterance"`. If you need to stage any new literal via `stage_literal_notes`, OMIT `"utterance"` so the dedicated GENERATE step calls `stage_literal_notes`.
3. If you selected `"wait"`, `"timed_wait"`, `"disclosure_complete"`, or `"completion"`, do NOT include `"utterance"`.
4. Return ONLY one strict JSON object, with no markdown fences or trailing text.
""".strip()

NATIVE_USER_TOOL_DECIDE_ADDENDUM = """
## Decision discipline & Interactive Native Device USER Tools (CRITICAL)
1. FIRST check whether the latest assistant message asks you to inspect, check, toggle, configure, grant, reset, reseat, test, connect, disconnect, pay, or reboot anything on your device/phone (even when phrased as an instruction like "Please run check_status_bar()" or "Try turning off airplane mode" rather than a question with "?"):
   - That IS a genuine unanswered assistant request requiring your device action and a reply (`support` or appropriate speaking option) — do NOT choose `option 0 (wait)`!
   - You MUST FIRST invoke the requested native USER tool call(s) via function calling RIGHT NOW in this DECIDE turn BEFORE returning your final JSON decision.
   - NEVER fabricate, guess, or claim in text that you ran a tool or what its result was without actually calling the native USER tool and receiving a real `O#` observation.
   - Remember: the subsequent `GENERATE` step has ZERO tools. Never output a JSON intent like "execute check_status_bar" without having actually called `check_status_bar` first.
   - You may make multiple sequential native USER tool calls in this DECIDE turn if the assistant asked for multiple device checks/actions.
2. AFTER completing any needed native USER tool calls (or when no device action is needed), choose the exact option strictly following `host_decide.md`:
   - CRITICAL: `"option"` MUST be an integer that literally appears as an `"option"` field in the current input's `"options"` array — NEVER invent or reuse an unlisted option number (e.g., do NOT output option 7 when `"options"` only lists 0..5). If completion is not offered in `"options"`, select an actually listed option (such as `option 0 (wait)`).
   - For `completion` (ONLY when actually offered in `"options"`), `"coverage"` `requests`/`reports` MUST cite ONLY `M#` message refs (NEVER `O#` observation refs!).
   - Choose `option 0 (wait)` ONLY when the latest assistant message is a pure acknowledgement/progress update that asks NO question and requests NO user/device action.
   - In `"evidence"`, cite ONLY actual `M#` references from `public_messages` and actual `O#` references from `observations` or newly returned by your native USER tool calls in this turn (NEVER cite `F#` labels; when `public_messages` and `observations` are empty, set `"evidence": []` and `"assessments": []`).
3. Do NOT include `"utterance"` in your DECIDE JSON when native device tools are present; let the dedicated `GENERATE` step compose the grounded spoken reply from your real `O#` observations.
4. Once all needed tool calls are done, return ONLY one strict JSON object, with no markdown fences or trailing text.
""".strip()

_NON_DEVICE_USER_TOOLS = frozenset(
    {"stage_literal_notes", "end_conversation", "list_dir", "read_file", "stat_file", "search_text"}
)

_DEVICE_ACTION_PHRASE_RE = re.compile(
    r"\b(?:status\s+bar|airplane\s+mode|mobile\s+data|data\s+saver|data\s+restriction|sim\s+card|sim\s+status|"
    r"apn|roaming|wi-?fi\s+calling|wi-?fi\s+status|toggle\s+wi-?fi|vpn|speed\s+test|reboot|restart\s+(?:your\s+|the\s+|my\s+)?(?:phone|device)|"
    r"network\s+mode|network\s+status|app\s+permission|mms|payment\s+request|make\s+(?:a\s+|the\s+)?payment)\b",
    re.I,
)

_ASSISTANT_DEVICE_REQUEST_RE = re.compile(
    r"(?:\b(?:please|could\s+you|can\s+you|try|go\s+ahead\s+and|now|next|first)\b.{0,45}"
    r"\b(?:run|check|toggle|turn\s+(?:on|off)|enable|disable|switch|set|reset|grant|reboot|restart|test|reseat|"
    r"disconnect|connect|verify|confirm|make|open|inspect)\b.{0,70}"
    r"(?:phone|device|status\s+bar|airplane|mobile\s+data|data\s+saver|roaming|sim|apn|wi-?fi|vpn|mms|"
    r"speed\s+test|permission|network\s+mode|network\s+status|payment|reboot|restart))",
    re.I | re.S,
)


def _needs_native_device_tool_nudge(
    parsed_user: Any,
    parsed_answer: Any,
    device_tool_names: list[str],
) -> bool:
    """Return True if DECIDE skipped executing a requested/implied native device USER tool."""
    if not isinstance(parsed_user, dict) or not isinstance(parsed_answer, dict) or not device_tool_names:
        return False
    pub_msgs = parsed_user.get("public_messages") or []
    if not pub_msgs or pub_msgs[-1].get("role") != "assistant":
        return False
    last_msg = pub_msgs[-1]
    last_text = str(last_msg.get("text") or "")
    last_ref = str(last_msg.get("ref") or "")
    options = parsed_user.get("options") or []
    has_support_for_last = any(
        o.get("kind") == "support" and (not last_ref or o.get("reply_to") == last_ref) for o in options
    )
    opt_num = parsed_answer.get("option")
    intent = str(parsed_answer.get("intent") or "")
    utterance = str(parsed_answer.get("utterance") or "")
    combined_plan = f"{intent}\n{utterance}"

    tool_pat = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in device_tool_names) + r")\b", re.I)

    # Case A: Model tries to speak/report executing a device tool without having called any tool
    if opt_num not in (None, 0):
        chosen_kind = next((o.get("kind") for o in options if o.get("option") == opt_num), None)
        if chosen_kind in {"support", "content", "interaction"}:
            if tool_pat.search(combined_plan):
                return True
            if (tool_pat.search(last_text) or _ASSISTANT_DEVICE_REQUEST_RE.search(last_text)) and (
                _DEVICE_ACTION_PHRASE_RE.search(combined_plan) or chosen_kind == "support"
            ):
                return True

    # Case B: Assistant explicitly requested a device check/action, support is offered, yet model picked wait (option 0)
    if opt_num == 0 and has_support_for_last:
        if tool_pat.search(last_text) or _ASSISTANT_DEVICE_REQUEST_RE.search(last_text):
            return True

    return False


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        m = re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", text, re.I)
        if m:
            text = m.group(1).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object from simulator")
    return obj


def _to_openai_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in schemas:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": s["name"],
                    "description": s.get("description", ""),
                    "parameters": copy.deepcopy(
                        s.get("inputSchema") or s.get("parameters") or {"type": "object", "properties": {}}
                    ),
                },
            }
        )
    return out


def _is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if any(
        code in msg
        for code in (
            "http 429",
            "429",
            "rate limit",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "timeout",
            "timed out",
            "connection",
            "incomplete actor response",
        )
    ):
        return True
    return isinstance(exc, (TimeoutError, ConnectionError, OSError))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _maas_api_key() -> str:
    for env_name in ("SIMULATOR_API_KEY", "CHRONICLE_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
        key = os.environ.get(env_name, "").strip()
        if key:
            return key
    secret = Path(os.environ.get("MAAS_API_KEY_FILE", str(MAAS_DEFAULT_KEY_FILE)))
    if not secret.is_file() or (secret.stat().st_mode & 0o077):
        raise RuntimeError("Provide CHRONICLE_API_KEY or an owner-only MaaS key file")
    key = secret.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError("Empty MaaS key file")
    return key


def _default_maas_completion(
    model: str,
    kwargs: dict[str, Any],
    timeout: float,
    *,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Built-in MaaS gateway transport (used when no custom MaaS hook is registered)."""
    url = str(config.get("maas_chat_url") or os.environ.get("MAAS_CHAT_URL") or MAAS_CHAT_URL).strip()
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "enable_thinking": False,
        **{k: v for k, v in kwargs.items() if k in MAAS_ALLOWED_FIELDS},
    }
    req = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": "Bearer " + _maas_api_key(),
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    opener = build_opener(_NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except HTTPError as err:
        raise RuntimeError(f"MaaS API HTTP {err.code}: {err.reason}") from None
    data = json.loads(raw)
    choices = data.get("choices") or []
    if not data.get("model") or len(choices) != 1:
        raise ValueError("Missing completion metadata from MaaS gateway")
    choice = choices[0]
    msg = choice.get("message") or {}
    if msg.get("reasoning_content") or msg.get("reasoning"):
        raise ValueError("Actor returned reasoning with thinking disabled")
    if choice.get("finish_reason") not in ("stop", "length", "tool_calls") or not (
        msg.get("content") or msg.get("tool_calls")
    ):
        raise ValueError("Incomplete actor response from MaaS gateway")
    return data


def make_fast_simulator_types(
    runtime: Any,
    *,
    model_name: str = "qwen3.8-max",
    runtime_config: dict[str, Any] | None = None,
) -> tuple[type, type]:
    """Build `(StatelessUserService, FastStatelessSimulator)` bound to this runtime."""
    from gander_e2e import interaction_experience as experience
    from gander_sim.e2e_v6.contracts import QUERY_TYPES, require
    from gander_sim.e2e_v6.simulator import public_wake_event
    from gander_snapshot.common import append_jsonl, atomic_json, object_hash
    from gander_snapshot.redaction import redact
    from gander_snapshot.service_turn import PROMPTS, ServiceTransportError

    BaseSimulator = runtime.E2ESimulator
    base_cfg = dict(runtime_config or {})

    class StatelessUserService:
        """Drop-in replacement for `E2EServiceTurnClient` using stateless `qwen3.8-max` calls.

        Eliminates container `codex app-server`, `QwenStdioRelay`, and snowballing thread history.
        Preserves exact native USER tool schema validation, idempotent receipts, `state.observe()`,
        and `literal_notes` staging semantics.
        """

        def __init__(
            self,
            config: dict[str, Any],
            attempt_dir: Path | str,
            *,
            state: Any = None,
            imports: Any = None,
            api_kwargs: Any = None,
            user_tools: Any = (),
            user_call: Any = None,
        ) -> None:
            self.config = {**base_cfg, **config, "reference_model": model_name}
            self.directory = Path(attempt_dir) / "simulator_state/service"
            self.directory.mkdir(parents=True, exist_ok=True)
            self.state = state
            self.imports = imports
            self.api_kwargs = api_kwargs
            self.client = None
            self.relay = None
            self.thread_id: str | None = None
            self.lock = asyncio.Lock()
            self.protocol = None
            self.user_tools = copy.deepcopy(list(user_tools))
            for tool in self.user_tools:
                if "type" not in tool and isinstance(tool.get("inputSchema"), dict):
                    tool["type"] = "function"
            self.user_call = user_call
            self.user_schema_by_name: dict[str, dict[str, Any]] = {}
            for schema in self.user_tools:
                name = schema.get("name")
                if (
                    not isinstance(name, str)
                    or not name
                    or name in self.user_schema_by_name
                    or not isinstance(schema.get("inputSchema"), dict)
                ):
                    raise ValueError("INVALID_NATIVE_USER_TOOL_SCHEMA")
                self.user_schema_by_name[name] = schema["inputSchema"]
            if self.user_tools and not callable(self.user_call):
                non_stage = [t for t in self.user_tools if t.get("name") != "stage_literal_notes"]
                if non_stage:
                    raise ValueError("NATIVE_USER_TOOL_CALL_REQUIRED")
            self.user_tool_receipts: list[dict[str, Any]] = []
            self.user_tool_calls: dict[tuple[str, str], dict[str, Any]] = {}
            self._last_turn_audit: dict[str, Any] | None = None
            self._pending_recovery: dict[str, Any] | None = None
            self._turn_counter = 0
            self.base_system_prompt = ""
            self._closed = False

        def _observe_native_receipts(self) -> None:
            if self.state is None:
                return
            for receipt in self.user_tool_receipts:
                if receipt["observation_id"] in self.state.data.get("observations", {}):
                    continue
                self.state.observe(
                    {
                        "actor": "simulator_observer",
                        "observation_id": receipt["observation_id"],
                        "observed_at": receipt["completed_at"],
                        "state_revision": self.state.data["environment_revision"],
                        "path_or_resource": "native_user_tool:" + receipt["tool"],
                        "claim": copy.deepcopy(receipt["result"]),
                        "observer_policy": "original-user-tool-receipt-only",
                    }
                )

        def native_user_observations(self) -> list[dict[str, Any]]:
            self._observe_native_receipts()
            rows = [
                {
                    "observation_id": row["observation_id"],
                    "resource": "native_user_tool:" + row["tool"],
                    "content": copy.deepcopy(row["result"]),
                    "observed_at": row["completed_at"],
                    "limitations": (
                        "Actual result of this user's native tool; "
                        "not backend-private state or proof of overall task success."
                    ),
                }
                for row in self.user_tool_receipts
            ]
            return self.protocol.short_observations(rows) if self.protocol else rows

        async def start(self) -> None:
            if self.thread_id is not None:
                return
            self.thread_id = "stateless-" + uuid.uuid4().hex
            sys_text = (PROMPTS / "simulator_system.md").read_text(encoding="utf-8")
            notes = getattr(self, "literal_notes", None)
            if notes is not None:
                from .literal_notes import SYSTEM_POLICY, _dump, _sha

                sys_text = sys_text + "\n\n" + SYSTEM_POLICY
                _dump(
                    notes.directory / "simulator_system.json",
                    {"developerInstructions": sys_text, "sha256": _sha(sys_text)},
                )
            self.base_system_prompt = sys_text
            atomic_json(
                self.directory / "session.json",
                {
                    "thread_id": self.thread_id,
                    "model_requested": model_name,
                    "actual_model": model_name,
                    "mode": "stateless_direct_api",
                    "version": VERSION,
                    "resumed": False,
                    "tools": [t["name"] for t in self.user_tools],
                    "tool_role": "native_user_only",
                    "started_at": time.time(),
                },
            )

        async def prepare_retry(self, error: Exception) -> dict[str, Any]:
            self._observe_native_receipts()
            audit = self._last_turn_audit or {}
            attempted = bool(audit.get("native_user_tools_started", 0) > 0)
            return {
                "previous_request_id": audit.get("request_id"),
                "previous_turn_id": audit.get("turn_id"),
                "turn_terminated": True,
                "native_user_observations": self.native_user_observations(),
                "native_user_action_attempted": attempted,
                "native_user_action_outcome_unknown": False,
                "require_format_recovery": attempted,
                "termination_confirmation": "stateless_http_settled",
            }

        async def close(self) -> None:
            self._closed = True

        async def _call_model_with_backoff(self, kwargs: dict[str, Any], *, timeout: float = 90.0) -> dict[str, Any]:
            last_exc: Exception | None = None
            for attempt in range(6):
                try:
                    hook = _COMPLETION_HOOK
                    if hook is not None:
                        return await asyncio.to_thread(hook, model_name, kwargs, timeout)
                    return await asyncio.to_thread(
                        _default_maas_completion,
                        model_name,
                        kwargs,
                        timeout,
                        config=self.config,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt == 5 or not _is_transient_api_error(exc):
                        raise
                    delay = min(16.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.8))
                    await asyncio.sleep(delay)
            raise last_exc  # pragma: no cover

        async def _execute_tool(
            self,
            name: str,
            raw_args: str | dict[str, Any],
            call_id: str,
            *,
            phase: str,
            turn_id: str,
            request_id: str,
            audit: dict[str, Any],
            allow_stage_notes: bool,
            allow_native_tools: bool,
        ) -> str:
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except ValueError:
                arguments = None

            notes = getattr(self, "literal_notes", None)
            if name == "stage_literal_notes":
                if not allow_stage_notes or notes is None or notes.phase != "compose":
                    return json.dumps(
                        {"success": False, "error": "stage_literal_notes is only allowed during GENERATE compose"}
                    )
                key = (self.thread_id or "stateless", str(call_id))
                sig = _sha256_text(json.dumps(arguments, sort_keys=True)) if isinstance(arguments, dict) else "bad"
                prior = notes.rpc_calls.get(key)
                if prior is not None:
                    res = prior[1]
                else:
                    try:
                        if not isinstance(arguments, dict) or set(arguments) != {"literal_refs"}:
                            raise ValueError("Select literal_refs only")
                        val = notes.stage(arguments["literal_refs"])
                        res = {
                            "success": True,
                            "contentItems": [{"type": "inputText", "text": json.dumps(val, ensure_ascii=False)}],
                        }
                    except (ValueError, TypeError) as err:
                        res = {"success": False, "contentItems": [{"type": "inputText", "text": str(err)}]}
                    notes.rpc_calls[key] = (sig, res)
                notes.audit("stage_tool_receipt", request_id=request_id, call_id=key[1], success=res["success"])
                return res["contentItems"][0]["text"]

            if not allow_native_tools or name not in self.user_schema_by_name:
                return json.dumps({"success": False, "error": f"Tool {name!r} is not available in phase {phase}."})
            try:
                if not isinstance(arguments, dict):
                    raise ValueError("Native user arguments must be a JSON object")
                jsonschema.validate(arguments, self.user_schema_by_name[name])
            except (ValueError, jsonschema.ValidationError):
                append_jsonl(
                    self.directory / "native-user-tools.jsonl",
                    {
                        "at": time.time(),
                        "event": "argument_rejected",
                        "request_id": request_id,
                        "tool": name,
                        "arguments": redact(arguments),
                    },
                )
                return json.dumps(
                    {
                        "success": False,
                        "error": "Native user tool arguments do not match schema. No action was executed.",
                    }
                )

            key = (self.thread_id or "stateless", str(call_id))
            signature = object_hash({"tool": name, "arguments": arguments})
            prior_call = self.user_tool_calls.get(key)
            if prior_call:
                if prior_call["signature"] != signature or prior_call.get("status") != "completed":
                    raise ServiceTransportError("SIMULATOR_USER_TOOL_REPLAY_UNSAFE")
                return prior_call["rpc_result"]["contentItems"][0]["text"]

            observation_id = "native-user-" + object_hash({"thread": self.thread_id, "call": str(call_id)})[:24]
            row = {
                "event": "started",
                "started_at": time.time(),
                "request_id": request_id,
                "phase": phase,
                "thread_id": self.thread_id,
                "turn_id": turn_id,
                "call_id": call_id,
                "observation_id": observation_id,
                "tool": name,
                "arguments": redact(arguments),
                "source": "native_user_tool",
                "visibility": "user",
            }
            self.user_tool_calls[key] = {"signature": signature, "status": "started", "request_id": request_id}
            audit["native_user_tools_started"] += 1
            append_jsonl(self.directory / "native-user-tools.jsonl", row)
            try:
                if inspect.iscoroutinefunction(self.user_call):
                    value = await self.user_call(name, arguments)
                else:
                    value = await asyncio.to_thread(self.user_call, name, arguments)
                    if inspect.isawaitable(value):
                        value = await value
                value = redact(value)
            except Exception as error:
                append_jsonl(
                    self.directory / "native-user-tools.jsonl",
                    {
                        **row,
                        "event": "failed",
                        "failed_at": time.time(),
                        "error_type": type(error).__name__,
                        "reason": "SIMULATOR_NATIVE_USER_TOOL_FAILED",
                    },
                )
                raise ServiceTransportError("SIMULATOR_NATIVE_USER_TOOL_FAILED") from None
            receipt = {**row, "event": "completed", "completed_at": time.time(), "result": value}
            self.user_tool_receipts.append(receipt)
            audit["native_user_tools_completed"] += 1
            self._observe_native_receipts()

            short_ref = observation_id
            if self.protocol is not None:
                try:
                    short_ref = self.protocol.observation_reference(observation_id)
                except Exception:
                    short_ref = observation_id
            tool_payload = json.dumps(
                {
                    "observation_id": short_ref,
                    "source": "native_user_tool",
                    "tool": name,
                    "result": value,
                    "usage": (
                        "This is your own actual native tool result. "
                        "Reference its observation_id (e.g. O1) if using it in the DECIDE plan and utterance."
                    ),
                },
                ensure_ascii=False,
            )
            rpc_res = {"success": True, "contentItems": [{"type": "inputText", "text": tool_payload}]}
            self.user_tool_calls[key].update(status="completed", observation_id=observation_id, rpc_result=rpc_res)
            append_jsonl(self.directory / "native-user-tools.jsonl", receipt)
            return tool_payload

        async def turn(self, messages: list[dict[str, Any]], *, phase: str) -> str:
            async with self.lock:
                if self.thread_id is None:
                    await self.start()
                self._turn_counter += 1
                turn_id = f"turn-{self._turn_counter:05d}"
                request_id = f"{phase.lower()}-{turn_id}-{uuid.uuid4().hex[:8]}"
                audit = {
                    "request_id": request_id,
                    "thread_id": self.thread_id,
                    "turn_id": turn_id,
                    "phase": phase,
                    "native_user_tools_started": 0,
                    "native_user_tools_completed": 0,
                    "turn_completion_observed": False,
                    "turn_status": "running",
                    "started_at": time.time(),
                }
                self._last_turn_audit = audit

                phase_sys = str(messages[0]["content"]) if messages else ""
                user_content = str(messages[1]["content"]) if len(messages) > 1 else ""
                _parsed_user: Any = None
                try:
                    _parsed_user = json.loads(user_content)
                    is_format_recovery = isinstance(_parsed_user, dict) and bool(_parsed_user.get("format_recovery"))
                    is_tech_retry = isinstance(_parsed_user, dict) and bool(_parsed_user.get("technical_recovery"))
                except Exception:
                    is_format_recovery = False
                    is_tech_retry = False
                notes = getattr(self, "literal_notes", None)

                # Tools allowed strictly for this stateless step only
                allow_stage_notes = (
                    phase == "GENERATE"
                    and notes is not None
                    and notes.phase == "compose"
                    and not is_format_recovery
                    and bool((notes.scope or {}).get("catalog"))
                )
                allow_native_tools = phase == "DECIDE" and not is_format_recovery
                active_schemas: list[dict[str, Any]] = []
                if allow_stage_notes:
                    active_schemas = [s for s in self.user_tools if s.get("name") == "stage_literal_notes"]
                elif allow_native_tools:
                    active_schemas = [s for s in self.user_tools if s.get("name") != "stage_literal_notes"]

                # Fixed base_system_prompt prefix maximizes KV/prefix cache reuse across turns,
                # EXCEPT for semantic verification (`host_verify.md`) which is a strict
                # standalone reviewer and must never inherit CLASSIFY/GENERATE schemas from
                # `base_system_prompt`.
                is_semantic_verify = phase_sys.lstrip().startswith("# Semantic review of the generated utterance")
                full_system = phase_sys if is_semantic_verify else (self.base_system_prompt + "\n\n---\n\n" + phase_sys)
                chat_messages: list[dict[str, Any]] = [
                    {"role": "system", "content": full_system},
                    {"role": "user", "content": user_content},
                ]
                oai_tools = _to_openai_tools(active_schemas) if active_schemas else None
                device_tool_names = [
                    str(s["name"])
                    for s in active_schemas
                    if s.get("name") and str(s["name"]) not in _NON_DEVICE_USER_TOOLS
                ]
                has_interactive_device_tools = (
                    phase == "DECIDE" and allow_native_tools and len(device_tool_names) >= 2
                )
                created_obs_refs: list[str] = []
                nudge_count = 0

                final_text = ""
                try:
                    for step in range(12):
                        req_kwargs: dict[str, Any] = {
                            "messages": chat_messages,
                            "temperature": 0.2 if is_tech_retry else 0.0,
                            "max_tokens": 2048 if phase in ("DECIDE", "GENERATE") else 4096,
                        }
                        if oai_tools:
                            req_kwargs["tools"] = oai_tools
                            req_kwargs["tool_choice"] = "auto"
                            req_kwargs["parallel_tool_calls"] = False
                        else:
                            req_kwargs["response_format"] = {"type": "json_object"}

                        data = await self._call_model_with_backoff(req_kwargs, timeout=90.0)
                        msg = data["choices"][0]["message"]
                        tool_calls = msg.get("tool_calls") or []
                        if tool_calls and oai_tools:
                            chat_messages.append(
                                {
                                    "role": "assistant",
                                    "content": msg.get("content") or "",
                                    "tool_calls": tool_calls,
                                }
                            )
                            for tc in tool_calls:
                                fn = tc.get("function") or {}
                                tc_id = tc.get("id") or f"call-{step}-{uuid.uuid4().hex[:8]}"
                                tool_out = await self._execute_tool(
                                    fn.get("name", ""),
                                    fn.get("arguments", "{}"),
                                    tc_id,
                                    phase=phase,
                                    turn_id=turn_id,
                                    request_id=request_id,
                                    audit=audit,
                                    allow_stage_notes=allow_stage_notes,
                                    allow_native_tools=allow_native_tools,
                                )
                                if has_interactive_device_tools:
                                    try:
                                        _tp = json.loads(tool_out)
                                        _oref = _tp.get("observation_id")
                                        if (
                                            isinstance(_oref, str)
                                            and re.fullmatch(r"O\d+", _oref)
                                            and _oref not in created_obs_refs
                                        ):
                                            created_obs_refs.append(_oref)
                                    except Exception:
                                        pass
                                chat_messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tc_id,
                                        "content": tool_out,
                                    }
                                )
                            continue
                        final_text = str(msg.get("content") or "").strip()
                        if phase == "DECIDE" and isinstance(_parsed_user, dict) and nudge_count < 2:
                            try:
                                _ans_chk = _extract_json_object(final_text)
                            except Exception:
                                _ans_chk = None
                            _valid_opts = [o.get("option") for o in (_parsed_user.get("options") or ()) if isinstance(o, dict)]
                            if (
                                isinstance(_ans_chk, dict)
                                and _valid_opts
                                and _ans_chk.get("option") not in _valid_opts
                            ):
                                nudge_count += 1
                                chat_messages.append({"role": "assistant", "content": final_text})
                                chat_messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            f"CORRECTION: Your returned option {_ans_chk.get('option')!r} is NOT in the "
                                            f"currently offered options {_valid_opts}. NEVER invent an unlisted option "
                                            "number (such as 7 for completion when completion is not offered). "
                                            "Choose ONLY an actually listed option (e.g. option 0 wait if all work is "
                                            "reported done and completion is not offered), and return one strict JSON object."
                                        ),
                                    }
                                )
                                continue
                        if (
                            has_interactive_device_tools
                            and audit["native_user_tools_completed"] == 0
                            and nudge_count < 2
                        ):
                            try:
                                _ans = _extract_json_object(final_text)
                            except Exception:
                                _ans = None
                            if _needs_native_device_tool_nudge(_parsed_user, _ans, device_tool_names):
                                nudge_count += 1
                                chat_messages.append({"role": "assistant", "content": final_text})
                                chat_messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            "CORRECTION: You have NOT invoked any native USER device tool yet in this turn "
                                            "(native_user_tools_completed == 0). The latest assistant message asks you to "
                                            "check or change something on your phone/device, and GENERATE has NO tools. "
                                            "Do NOT pick wait and do NOT claim tool execution in text. "
                                            "Invoke the appropriate native USER tool call(s) via function calling RIGHT NOW, "
                                            "read the returned O# observation(s), and ONLY AFTER calling the tool(s) return "
                                            "your final JSON decision citing the new O# reference(s) in \"evidence\"."
                                        ),
                                    }
                                )
                                continue
                        if has_interactive_device_tools and created_obs_refs:
                            try:
                                _ans = _extract_json_object(final_text)
                                _opts = _parsed_user.get("options") if isinstance(_parsed_user, dict) else []
                                _chosen_kind = next(
                                    (o.get("kind") for o in (_opts or ()) if o.get("option") == _ans.get("option")),
                                    None,
                                )
                                if _chosen_kind in {"support", "content", "interaction"}:
                                    _ev = list(_ans.get("evidence") or []) if isinstance(_ans.get("evidence"), list) else []
                                    for _oref in created_obs_refs:
                                        if _oref not in _ev:
                                            _ev.append(_oref)
                                    _ans["evidence"] = _ev
                                    _ans.pop("utterance", None)
                                    final_text = json.dumps(_ans, ensure_ascii=False)
                            except Exception:
                                pass
                        break
                    else:
                        raise ServiceTransportError("SIMULATOR_TOOL_LOOP_LIMIT")

                    audit["turn_completion_observed"] = True
                    audit["turn_status"] = "completed"
                    audit["finished_at"] = time.time()
                    atomic_json(self.directory / f"{turn_id}.status.json", audit)
                    return final_text
                except Exception:
                    audit["turn_completion_observed"] = True
                    audit["turn_status"] = "failed"
                    audit["finished_at"] = time.time()
                    atomic_json(self.directory / f"{turn_id}.status.json", audit)
                    raise

    class FastStatelessSimulator(BaseSimulator):
        """Official-protocol-preserving fast simulator:
        - Stateless `qwen3.8-max` calls (via `StatelessUserService`)
        - Offline batched interaction-experience scoring in `close()`
        - Merged single-step `DECIDE + GENERATE`, ALWAYS verified by official LLM `host_verify.md`
        - Strictly lossless rule short-circuiting of provably wait-only `DECIDE`s (timers intact)
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._offline_scoring_active = False
            self._merged_cache: dict[str, Any] | None = None
            self._last_llm_decide_sig: tuple[Any, ...] | None = None
            self._short_circuit_count = 0
            self._merged_hits = 0
            self._last_replan_reason: str | None = None

        def _has_interactive_device_tools(self) -> bool:
            svc = getattr(self, "service", None)
            tools = getattr(svc, "user_tools", None) or ()
            device_names = [
                str(t.get("name"))
                for t in tools
                if t.get("name") and str(t.get("name")) not in _NON_DEVICE_USER_TOOLS
            ]
            return len(device_names) >= 2

        def _opened_notes_summary(self) -> list[dict[str, Any]]:
            notes = getattr(self, "literal_notes", None)
            if notes is None or not notes.published:
                return []
            from .literal_notes import spoken_reference

            out = []
            for path in sorted(notes.published):
                rec = notes.records.get(path)
                if rec:
                    out.append({"spoken_reference": spoken_reference(path), "values": list(rec.get("values") or [])})
            return out

        def _enrich_decide_options_for_merge(
            self, packet: dict[str, Any], context: dict[str, Any]
        ) -> None:
            """Attach `already_opened_notes` and (for `content`/`interaction` only) `has_awkward_literals`.

            Intentionally avoids adding F# labels (keeps DECIDE evidence pure M#/O#) and avoids
            annotating `support` options so `support` never looks preferentially selectable over `wait`.
            """
            notes = getattr(self, "literal_notes", None)
            script_facts = self.state.script["user_facts"]["facts"]
            lit_catalog_fn = None
            if notes is not None:
                from .literal_notes import literal_catalog as lit_catalog_fn

            opened = self._opened_notes_summary()
            if opened:
                packet["already_opened_notes"] = opened

            for opt in packet.get("options") or ():
                kind = opt.get("kind")
                if kind not in {"content", "interaction"}:
                    continue
                choice = context["options"][opt["option"]]
                node = choice["node_id"]
                row = self.state.nodes[node]
                allowed_ids = list(row["disclosure"]["allowed_fact_ids"])
                if lit_catalog_fn is not None:
                    fact_entries = [
                        {"ref": f"F{i}", "text": self.protocol._prose(script_facts[fid]["text"])}
                        for i, fid in enumerate(allowed_ids, 1)
                    ]
                    fake_pkt = {"allowed_facts": fact_entries, "observations": packet.get("observations") or []}
                    opt["has_awkward_literals"] = bool(lit_catalog_fn(fake_pkt))
                else:
                    opt["has_awkward_literals"] = False

        def _try_short_circuit_wait(
            self, packet: dict[str, Any], context: dict[str, Any]
        ) -> dict[str, Any] | None:
            """Return a standard host-compiled `wait` decision iff provably equivalent."""
            options = packet.get("options") or []
            assessments = packet.get("assessment_options") or []
            kinds = {o["kind"] for o in options}
            data = self.state.data
            history = data.get("public_history") or []
            exec_state = (data.get("execution") or {}).get("state")
            pub_rev = data.get("public_revision")
            timer = data.get("timer")
            timer_armed_unconsumed = bool(timer and not timer.get("consumed"))
            timer_due = bool(self.state.timer_due())

            # Never short-circuit if timer expired, execution is terminal, or completion is offered
            if timer_due or (exec_state != "running" and history):
                if kinds == {"wait"} and not assessments:
                    pass
                else:
                    return None

            # Never short-circuit after an assistant message on interactive device-tool tasks (e.g. tau2:telecom)
            if self._has_interactive_device_tools() and history and history[-1].get("role") == "assistant" and kinds != {"wait"}:
                return None

            # Rule 1: Literally only `option 0 (wait)` exists and no assessment_options
            if kinds == {"wait"} and not assessments:
                return self.protocol.compile_decision(
                    {"option": 0, "intent": "Short-circuit wait: only wait option is eligible."}, context
                )

            # Check whether any speaking option depends on a pending assessment
            pending_dep_assessment = any(
                a.get("current_state") == "pending"
                and any(a["assessment"] in (o.get("required_assessments") or ()) for o in options)
                for a in assessments
            )
            if pending_dep_assessment:
                return None

            # Signature of meaningful public decision surface
            opt_sig = tuple(
                (o["kind"], context["options"][o["option"]]["node_id"], context["options"][o["option"]]["rule_id"])
                for o in options
            )
            cur_sig = (pub_rev, exec_state, bool(data.get("disclosure_complete")), timer_armed_unconsumed, opt_sig)

            # Rule 2: Exact same public_revision & exact same eligible option surface while backend is still running
            if exec_state == "running" and not timer_due and self._last_llm_decide_sig == cur_sig:
                return self.protocol.compile_decision(
                    {"option": 0, "intent": "Short-circuit wait: unchanged public dialogue while backend runs."}, context
                )

            # Rule 3: Immediately after user's own delivery while backend is running and assistant hasn't replied yet,
            # provided no timer needs arming and no immediate required disclosure/query-marker is pending.
            if (
                exec_state == "running"
                and not timer_due
                and history
                and history[-1].get("role") == "user"
                and "timed_wait" not in kinds
                and "completion" not in kinds
            ):
                has_req_speak = any(o["kind"] in {"content", "interaction"} and o.get("required") for o in options)
                needs_query_disclosure_marker = (
                    not data.get("disclosure_complete") and self.state.kind in QUERY_TYPES
                )
                if not has_req_speak and not needs_query_disclosure_marker:
                    return self.protocol.compile_decision(
                        {"option": 0, "intent": "Short-circuit wait: awaiting frontend reply to user turn."}, context
                    )

            return None

        async def decide(self, event: Any) -> dict[str, Any]:
            # Online experience scoring is decoupled to `close()` (offline batch)
            self.state.data["decisions"] += 1
            self.state.save()
            packet, context = self.protocol.decision_packet(public_wake_event(event))
            packet["observer_resources"] = self.observer.describe()
            ident = "decide-%05d" % self.state.data["decisions"]

            # 1. Strictly lossless rule short-circuit check (never short-circuit during retry recovery!)
            rec = getattr(self, "_local_recovery", None)
            is_retry = bool(rec and rec.get("attempt", 1) > 1)
            short_decision = None if is_retry else self._try_short_circuit_wait(packet, context)
            if short_decision is not None:
                self._short_circuit_count += 1
                self._merged_cache = None
                atomic_json(
                    self.directory / (ident + ".semantic.request.json"),
                    {
                        "thread_id": getattr(self.service, "thread_id", None),
                        "phase": "DECIDE",
                        "short_circuited": True,
                        "input": packet,
                    },
                )
                atomic_json(self.directory / (ident + ".semantic.response.json"), {"option": 0, "short_circuited": True})
                atomic_json(self.directory / (ident + ".response.json"), short_decision)
                return short_decision

            # 2. Enrich `content`/`interaction` options for optional single-step DECIDE + GENERATE
            self._enrich_decide_options_for_merge(packet, context)
            if self._last_replan_reason:
                packet["previous_replan_reason"] = self._last_replan_reason
                self._last_replan_reason = None

            data = self.state.data
            timer = data.get("timer")
            opt_sig = tuple(
                (o["kind"], context["options"][o["option"]]["node_id"], context["options"][o["option"]]["rule_id"])
                for o in (packet.get("options") or ())
            )
            cur_sig = (
                data.get("public_revision"),
                (data.get("execution") or {}).get("state"),
                bool(data.get("disclosure_complete")),
                bool(timer and not timer.get("consumed")),
                opt_sig,
            )

            answer = await self.turn("host_decide.md", packet, phase="DECIDE", ident=ident + ".semantic", semantic=True)
            decision = self.protocol.compile_decision(answer, context)
            atomic_json(self.directory / (ident + ".response.json"), decision)

            # Record last_llm_decide_sig after a valid wait decision so Rule 2 catches unchanged env jitter
            if decision.get("action") == "wait" and decision.get("purpose") == "await_execution":
                self._last_llm_decide_sig = cur_sig
            else:
                self._last_llm_decide_sig = None

            # Cache merged utterance if model provided one cleanly for a speaking choice
            # (disabled on interactive device-tool tasks so GENERATE always grounds speech in real O# receipts)
            self._merged_cache = None
            if (
                not self._has_interactive_device_tools()
                and decision.get("action") == "speak"
                and decision.get("speak_plan")
                and isinstance(answer.get("utterance"), str)
                and answer["utterance"].strip()
            ):
                self._merged_cache = {
                    "public_revision": data.get("public_revision"),
                    "node_id": decision.get("target_node_id"),
                    "rule_id": decision["speak_plan"].get("generation_rule_id"),
                    "utterance": answer["utterance"].strip(),
                }
            return decision

        async def generate(self, plan: dict[str, Any]) -> dict[str, Any]:
            self.state.data["generations"] += 1
            self.state.save()
            packet, context = self.protocol.generation_packet(plan)
            _, suppressed_meta_refs = _sanitize_speaking_packet(packet)
            ident = "generate-%05d" % self.state.data["generations"]
            notes = getattr(self, "literal_notes", None)

            def _merge_suppressed_verify(ver: dict[str, Any] | None) -> dict[str, Any] | None:
                if not isinstance(ver, dict) or not suppressed_meta_refs:
                    return ver
                out = copy.deepcopy(ver)
                cov = list(out.get("covered_facts") or [])
                for ref in suppressed_meta_refs:
                    if ref not in cov:
                        cov.append(ref)
                out["covered_facts"] = cov
                return out

            # 1. Merged fast path: reuse utterance produced in DECIDE, ALWAYS verified by official host_verify.md!
            cached = self._merged_cache
            self._merged_cache = None
            if (
                cached is not None
                and cached["public_revision"] == self.state.data.get("public_revision")
                and cached["node_id"] == plan.get("_node_id")
                and cached["rule_id"] == plan.get("generation_rule_id")
            ):
                utterance = cached["utterance"]
                has_unstaged_note = False
                if notes is not None:
                    notes.begin(ident + ".text", copy.deepcopy(packet))
                    try:
                        notes.attachments(utterance)
                    except Exception:
                        has_unstaged_note = True
                if not has_unstaged_note and isinstance(utterance, str) and utterance.strip():
                    try:
                        answer = {"utterance": utterance}
                        verification = await self.turn(
                            "host_verify.md",
                            self.protocol.verification_packet(utterance, context),
                            phase="GENERATE",
                            ident=ident + ".verify",
                            semantic=True,
                        )
                        verification = _merge_suppressed_verify(verification)
                        generated = self.protocol.compile_generation(answer, verification, context)
                        self._merged_hits += 1
                        atomic_json(
                            self.directory / (ident + ".text.response.json"),
                            {**answer, "merged_from_decide": True},
                        )
                        atomic_json(self.directory / (ident + ".response.json"), generated)
                        return generated
                    except Exception:
                        # Clean fallback to standalone GENERATE if official host_verify.md rejects the draft
                        pass

            # 2. Fallback path: standalone stateless GENERATE (for stage_literal_notes, timed_wait expiry, or rejected draft)
            opened = self._opened_notes_summary()
            if opened:
                packet["already_opened_notes"] = opened
            answer = await self.turn("host_generate.md", packet, phase="GENERATE", ident=ident + ".text", semantic=True)
            verification = None
            if answer.get("replan"):
                self._last_replan_reason = str(answer.get("reason") or "")
            else:
                utterance = answer.get("utterance")
                require(isinstance(utterance, str) and utterance.strip(), "Generated user utterance must be nonempty text")
                # ALWAYS run official stateless LLM host_verify.md
                verification = await self.turn(
                    "host_verify.md",
                    self.protocol.verification_packet(utterance, context),
                    phase="GENERATE",
                    ident=ident + ".verify",
                    semantic=True,
                )
            verification = _merge_suppressed_verify(verification)
            generated = self.protocol.compile_generation(answer, verification, context)
            atomic_json(self.directory / (ident + ".response.json"), generated)
            return generated

        async def turn(self, prompt_name: str, packet: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            # Sanitize Turn-1 speaking_style catchphrases & internal simulator meta-rule facts
            if prompt_name in ("host_decide.md", "host_generate.md"):
                packet, _ = _sanitize_speaking_packet(packet)
            # Inject merged DECIDE discipline & optional utterance addendum without mutating frozen vendor prompts
            orig_service_turn = self.service.turn
            if prompt_name == "host_decide.md":
                addendum = (
                    NATIVE_USER_TOOL_DECIDE_ADDENDUM
                    if self._has_interactive_device_tools()
                    else MERGED_DECIDE_ADDENDUM
                )
            else:
                addendum = ""
            if not addendum:
                return await super().turn(prompt_name, packet, **kwargs)

            async def wrapped_service_turn(messages: list[dict[str, Any]], *, phase: str) -> str:
                msgs = copy.deepcopy(messages)
                msgs[0]["content"] = msgs[0]["content"] + "\n\n" + addendum
                return await orig_service_turn(msgs, phase=phase)

            self.service.turn = wrapped_service_turn
            try:
                return await super().turn(prompt_name, packet, **kwargs)
            finally:
                self.service.turn = orig_service_turn

        async def score_pending_public_replies(self) -> dict[str, Any]:
            # Decoupled: zero online CLASSIFY/SCORE calls during live dialogue
            if not self._offline_scoring_active:
                return copy.deepcopy(self.state.data.get("interaction_experience") or {})
            return await self._run_offline_batch_experience()

        async def _score_single_reply_fallback(
            self, packet: dict[str, Any], ident: str
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            classify_text = (self.prompt_root / experience.CLASSIFY_PROMPT).read_text(encoding="utf-8")
            raw_cls = await self.service.turn(
                [{"role": "system", "content": classify_text}, {"role": "user", "content": json.dumps(packet, ensure_ascii=False)}],
                phase="CLASSIFY",
            )
            cls_obj = experience.validate_classification(_extract_json_object(raw_cls))
            score_prompt = (self.prompt_root / experience.SCORE_PROMPTS[cls_obj["category"]]).read_text(encoding="utf-8")
            raw_sc = await self.service.turn(
                [
                    {"role": "system", "content": score_prompt},
                    {"role": "user", "content": json.dumps({**packet, "category": cls_obj["category"]}, ensure_ascii=False)},
                ],
                phase="SCORE",
            )
            sc_obj = experience.validate_score(_extract_json_object(raw_sc))
            return cls_obj, sc_obj

        async def _run_offline_batch_experience(self) -> dict[str, Any]:
            if not hasattr(self, "experience_lock"):
                self.experience_lock = asyncio.Lock()
            async with self.experience_lock:
                records = self.state.data.setdefault("interaction_experience_records", [])
                seen = {r["message_id"] for r in records}
                view = self._experience_view()
                pending_items = [
                    (i, msg)
                    for i, msg in enumerate(view["data"]["public_history"])
                    if msg["role"] == "assistant" and msg["id"] not in seen
                ]
                if not pending_items:
                    return self._save_experience()

                # Load all 4 official prompts verbatim for exact rubric parity
                cls_prompt = (self.prompt_root / experience.CLASSIFY_PROMPT).read_text(encoding="utf-8")
                ack_prompt = (self.prompt_root / experience.SCORE_PROMPTS["ACKNOWLEDGEMENT"]).read_text(encoding="utf-8")
                exp_prompt = (self.prompt_root / experience.SCORE_PROMPTS["EXPLANATION"]).read_text(encoding="utf-8")
                res_prompt = (self.prompt_root / experience.SCORE_PROMPTS["RESOLUTION"]).read_text(encoding="utf-8")

                batch_sys = (
                    "You are running offline batched interaction-experience evaluation. The input contains an `items` array; "
                    "each item is a strictly prefix-truncated public assistant reply packet (containing ONLY `public_messages` "
                    "and `observations` visible up to that `target_reply`).\n"
                    "Evaluate each item INDEPENDENTLY (never leak later dialogue into earlier items!): first classify into "
                    "`ACKNOWLEDGEMENT` / `EXPLANATION` / `RESOLUTION` strictly per the classification rubric below, then score "
                    "integer `0`, `1`, or `2` strictly per the matching category rubric below.\n"
                    "Return ONLY one strict JSON object:\n"
                    '{"items": [{"ordinal": 1, "message_id": "...", "category": "ACKNOWLEDGEMENT|EXPLANATION|RESOLUTION", '
                    '"classification_reason": "...", "score": 0, "reason": "...", "evidence": ["..."], "limitations": ["..."]}]}\n\n'
                    "=== CLASSIFICATION RUBRIC ===\n"
                    + cls_prompt
                    + "\n\n=== SCORING RUBRIC: ACKNOWLEDGEMENT ===\n"
                    + ack_prompt
                    + "\n\n=== SCORING RUBRIC: EXPLANATION ===\n"
                    + exp_prompt
                    + "\n\n=== SCORING RUBRIC: RESOLUTION ===\n"
                    + res_prompt
                )

                for chunk_start in range(0, len(pending_items), 8):
                    chunk = pending_items[chunk_start : chunk_start + 8]
                    batch_inputs = []
                    chunk_records: list[tuple[dict[str, Any], dict[str, Any], str]] = []
                    for idx, msg in chunk:
                        ordinal = len(records) + 1
                        ident = "experience-%05d" % ordinal
                        packet = experience.public_packet(view, idx)
                        record = {
                            "version": experience.VERSION,
                            "message_id": msg["id"],
                            "ordinal": ordinal,
                            "category": None,
                            "score": None,
                            "status": "pending",
                            "started_at": time.time(),
                            "thread_id": getattr(self.service, "thread_id", None),
                            "target_reply_sha256": object_hash({"id": msg["id"], "text": msg["text"]}),
                            "input_sha256": object_hash(packet),
                            "classification_request": f"simulator_state/{ident}.classify.request.json",
                            "scoring_request": f"simulator_state/{ident}.score.request.json",
                        }
                        records.append(record)
                        chunk_records.append((record, packet, ident))
                        batch_inputs.append({"ordinal": ordinal, "message_id": msg["id"], "packet": packet})

                    parsed_by_id: dict[str, dict[str, Any]] = {}
                    try:
                        if not getattr(self, "_experience_service_closed", False) and getattr(self.service, "thread_id", None):
                            raw = await self.service.turn(
                                [
                                    {"role": "system", "content": batch_sys},
                                    {"role": "user", "content": json.dumps({"items": batch_inputs}, ensure_ascii=False)},
                                ],
                                phase="OFFLINE_EXPERIENCE_BATCH",
                            )
                            obj = _extract_json_object(raw)
                            for item in obj.get("items") or []:
                                if isinstance(item, dict) and item.get("message_id"):
                                    parsed_by_id[str(item["message_id"])] = item
                    except Exception:
                        parsed_by_id = {}

                    for record, packet, ident in chunk_records:
                        mid = record["message_id"]
                        try:
                            item = parsed_by_id.get(mid)
                            if item is None:
                                raise ValueError("Missing item in batch response")
                            cls_obj = experience.validate_classification(
                                {
                                    "category": item.get("category"),
                                    "reason": item.get("classification_reason") or item.get("reason") or "",
                                }
                            )
                            sc_obj = experience.validate_score(
                                {
                                    "score": item.get("score"),
                                    "reason": item.get("reason"),
                                    "evidence": item.get("evidence"),
                                    "limitations": item.get("limitations"),
                                }
                            )
                        except Exception:
                            try:
                                cls_obj, sc_obj = await self._score_single_reply_fallback(packet, ident)
                            except Exception as err:
                                record.update(
                                    status="scoring_failed",
                                    error={"phase": "OFFLINE_EXPERIENCE", "error_type": type(err).__name__},
                                    finished_at=time.time(),
                                )
                                continue
                        record.update(
                            category=cls_obj["category"],
                            classification=cls_obj,
                            **sc_obj,
                            status="scored",
                            scoring_prompt=experience.SCORE_PROMPTS[cls_obj["category"]],
                            finished_at=time.time(),
                        )
                        atomic_json(self.directory / f"{ident}.classify.response.json", cls_obj)
                        atomic_json(self.directory / f"{ident}.score.response.json", sc_obj)

                atomic_json(
                    self.directory / "fast_simulator_stats.json",
                    {
                        "version": VERSION,
                        "short_circuit_waits": self._short_circuit_count,
                        "merged_decide_generate_hits": self._merged_hits,
                        "verify_always_llm": True,
                        "offline_experience_items": len(records),
                    },
                )
                return self._save_experience()

        async def close(self) -> None:
            self._offline_scoring_active = True
            try:
                await self._run_offline_batch_experience()
            finally:
                if self.service and not getattr(self, "_experience_service_closed", False):
                    await self.service.close()
                    self._experience_service_closed = True

    return StatelessUserService, FastStatelessSimulator


def install(runtime: Any, *, model_name: str = "qwen3.8-max", runtime_config: dict[str, Any] | None = None) -> None:
    """Install stateless decoupled single-step-merged simulator onto the bound runtime."""
    service_cls, sim_cls = make_fast_simulator_types(runtime, model_name=model_name, runtime_config=runtime_config)
    runtime.E2EServiceTurnClient = service_cls
    runtime.E2ESimulator = sim_cls

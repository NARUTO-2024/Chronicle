"""Stateless direct-MaaS merged DECIDE+GENERATE user simulators for RL rollouts.

Preserves all protocol and evaluation boundaries without touching frozen CVPR
benchmark files:
1. Removes online CLASSIFY + SCORE calls from the live rollout loop (0% used in
   RL reward; eliminates ~41% of simulator calls and context pollution).
2. Replaces stateful Codex app-server / growing history O(T^2) threads with
   stateless direct Chat Completions (`maas_chat` / `maas_retry.scheduled_chat`)
   using a fixed cacheable system prefix + self-contained per-step packet, with
   a bounded single-turn tool loop only when USER/observer tools or
   `stage_literal_notes` are invoked.
3. Merges DECIDE + GENERATE + self-check into a single structured JSON output
   `{"option", "action", "covered_facts", "utterance", "intent_satisfied", "unsupported_claims", ...}`
   with a deterministic local rule gate and conditional official LLM `VERIFY`
   fallback whenever any rule/self-check/note check is not strictly satisfied.
4. Lossless 3-rule wait short-circuiting for single-task (parity with naruto
   `fast_simulator.py`) and lossless `eligible` caching + wait short-circuiting
   for multi-task, while 100% preserving all query/cancel timers (`timed_wait`,
   `timer_due`, `deferred_plan`) and interactive native USER device tools.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace
import uuid

from . import openai_retry as maas_retry
from .io import append
from .openai_chat import ROUTER_ENV, chat_completion, select_route


MERGED_SINGLE_CONTRACT = """
## Merged Single-Turn DECIDE + GENERATE Contract (Active)

To avoid a separate generation round-trip when speaking right now, combine your
semantic decision and (when speaking) your natural user utterance into ONE JSON
object:

1. If you choose a non-speaking option (`wait`, `timed_wait`,
   `disclosure_complete`, or `completion`):
   - Keep all timer, waiting, disclosure, and completion rules from DECIDE
     unchanged (`timed_wait` arms or preserves the host's once-only query/cancel
     timer; do NOT write an utterance while arming `timed_wait`).
   - Return one JSON object:
     `{"option": <int>, "action": "<wait|timed_wait|disclosure_complete|completion>", "intent": "...", "evidence": [...], "assessments": [...]}`
     (plus `"coverage": [...]` when selecting `completion`).

2. If you choose a speaking option (`content`, `interaction`, or `support`):
   - Follow ALL speech rules above: natural everyday conversational English from
     the USER's role (no persona bios, artificial analogies, or stacked rubric
     questions; cluster related constraints into smooth spoken thoughts instead
     of checklist recitals; react briefly to the previous public turn on
     follow-ups), at most 200 words, TTS-friendly, expressing the core meaning
     of required `F` facts with accurate values, scope, and negation, without
     internal IDs, option numbers, or M/O/F/L labels in spoken text.
   - If `literal_catalog` is non-empty and THIS utterance needs a deep path
     (2+ `/` segments), full phone number/long ID, 40-char git SHA, UUID,
     awkward filename/number/amount/date/URL/email allowed for your chosen
     option, you MUST call `stage_literal_notes` FIRST with only the needed `L`
     references from that option's `allowed_literal_refs` so the host writes
     `/notes/noteN.txt` inside the container, then cite the tool's concise
     `spoken_reference` (e.g., `"in note1"`, `"in note2"`) with no verbose
     folder explanation. Never invent a note number without calling
     `stage_literal_notes` first.
   - Return ONE JSON object containing decision, speech, and self-check fields:
     `{"option": <int>, "action": "speak", "intent": "Brief semantic intent.", "evidence": ["M1"], "assessments": [...], "covered_facts": ["F1"], "utterance": "The natural user message.", "intent_satisfied": true, "unsupported_claims": false}`
   - Self-check before returning (gist-based): set `"intent_satisfied": true`
     when `"utterance"` conveys the main intent and core meaning of the chosen
     option's required `F` facts (natural paraphrases and concise `note1`/`note2`
     references pass); set `"unsupported_claims": false` when `"utterance"`
     has NO severe leakage of undisclosed future facts, NO fabricated execution
     results, NO assistant-role promises, and NO internal M/O/F/L labels.
   - IMPORTANT: `"evidence"` (and assessment `"evidence"`) may ONLY cite displayed
     `M*` or `O*` references — NEVER put `F*` or `L*` in `"evidence"`; put `F*`
     references ONLY in `"covered_facts"`.
   - If the chosen speaking option genuinely conflicts with supplied facts or
     lacks a genuine support question, return `"replan": true, "reason": "..."`
     instead of `"utterance"`.

Return exactly one JSON object and no other text.
""".strip()


MERGED_MULTITASK_CONTRACT = """
MERGED DECIDE + GENERATE CONTRACT:
- Decide whether to `speak`, `wait`, or `end` based only on public conversation,
  delivery receipts, and `current_rule`.
- When `action` is `"wait"` or `"end"`, return ONE JSON object:
  `{"action": "wait|end", "intent": "brief semantic intent", "reason": "brief reason"}`.
- When `action` is `"speak"`, compose the natural English user utterance and
  self-check in the SAME JSON object following `current_rule`, persona, and
  literal-note rules:
  `{"action": "speak", "intent": "brief semantic intent", "reason": "brief reason", "covered_facts": ["F1"], "utterance": "natural user message", "self_valid": true, "self_reason": "follows current_rule with authorized facts only"}`.
- Self-check before returning (gist-based): set `"self_valid": true` when
  `"utterance"` conveys the core intent of `current_rule` naturally without
  severe leakage of future nodes, major contradiction/negation flips,
  assistant-role claims, or internal labels.
- Before referencing any new `note1`/`note2` attachment when `action` is
  `"speak"`, you MUST call `stage_literal_notes` with current `literal_catalog`
  `L` references FIRST so the host writes `/notes/noteN.txt` in the container,
  then speak the concise returned `spoken_reference` (`note1`, `note2`, ...);
  never invent a note number without calling `stage_literal_notes`.
""".strip()


_MERGED_FACT_OR_LITERAL_REF_RE = re.compile(r"^(?:(?:OPT\d+_)?F|L)[1-9]\d*$")
_MERGED_FACT_REF_RE = re.compile(r"^(?:OPT\d+_)?(F[1-9]\d*)$")
_NON_DEVICE_USER_TOOLS = frozenset(
    {"stage_literal_notes", "end_conversation", "list_dir", "read_file", "stat_file", "search_text"}
)
_LEAKED_PROTOCOL_RE = re.compile(
    r"(?:"
    r"\bOPT\d+_F[1-9]\d*\b"
    r"|(?:\[|\()\s*[MOFL][1-9]\d*\s*(?:\]|\))"
    r"|\b(?:evidence|fact|message|observation|literal)\s+[MOFL][1-9]\d*\b"
    r"|</?tool_call>"
    r"|\b(?:task_start|task_send|task_resolve|stage_literal_notes|covered_facts|intent_satisfied|unsupported_claims)\b"
    r")",
    re.I,
)


def _local_utterance_sanity(utterance: str, *, require_non_trivial: bool = False) -> tuple[bool, str]:
    """Deterministic fast sanity gate for single-pass self-checked user utterances."""
    if not isinstance(utterance, str):
        return False, "utterance_not_string"
    text = utterance.strip()
    if len(text) < 3:
        return False, "utterance_empty_or_too_short"
    if text[0] in ("{", "[") or text.startswith("```"):
        return False, "utterance_looks_like_json_or_code_fence"
    if len(text.split()) > 230:
        return False, "utterance_exceeds_word_budget"
    if _LEAKED_PROTOCOL_RE.search(text):
        return False, "utterance_leaked_protocol_marker"
    if require_non_trivial and len(text) < 12:
        return False, "utterance_too_short_for_required_facts"
    return True, "ok"


def _sanitize_merged_decision_answer(answer: dict) -> dict:
    """Strip merged-packet F*/L* catalog refs accidentally placed in DECIDE M/O evidence."""
    if not isinstance(answer, dict):
        return answer
    cleaned = copy.deepcopy(answer)
    ev = cleaned.get("evidence")
    if isinstance(ev, list):
        moved_facts = []
        kept_ev = []
        for item in ev:
            if isinstance(item, str) and _MERGED_FACT_OR_LITERAL_REF_RE.fullmatch(item):
                m = _MERGED_FACT_REF_RE.fullmatch(item)
                if m:
                    moved_facts.append(m.group(1))
                continue
            kept_ev.append(item)
        cleaned["evidence"] = kept_ev
        if moved_facts:
            cf = list(cleaned.get("covered_facts")) if isinstance(cleaned.get("covered_facts"), list) else []
            for fx in moved_facts:
                if fx not in cf:
                    cf.append(fx)
            cleaned["covered_facts"] = cf
    assessments = cleaned.get("assessments")
    if isinstance(assessments, list):
        for item in assessments:
            if isinstance(item, dict) and isinstance(item.get("evidence"), list):
                item["evidence"] = [
                    x
                    for x in item["evidence"]
                    if not (isinstance(x, str) and _MERGED_FACT_OR_LITERAL_REF_RE.fullmatch(x))
                ]
    return cleaned


def fast_simulator_enabled(config=None) -> bool:
    env = os.environ.get("GRL_FAST_SIMULATOR")
    if env is not None:
        return env.strip().lower() not in ("0", "false", "no", "off")
    cfg = (config or {}).get("fast_simulator")
    if isinstance(cfg, dict):
        return bool(cfg.get("enabled", True))
    if isinstance(cfg, bool):
        return cfg
    return True


def _causal_observation_time():
    """Recorded by predicate_clock so parent/sibling tool observation timestamps match."""
    return time.time()


def openai_tool_schema(schema: dict) -> tuple[str, dict, dict]:
    """Normalize dynamicTool or Chat Completions schema into (name, input_schema, openai_tool)."""
    raw = copy.deepcopy(schema)
    nested = raw.get("function")
    if isinstance(nested, dict):
        name = nested.get("name") or raw.get("name")
        description = nested.get("description", raw.get("description", ""))
        params = nested.get("parameters") or nested.get("inputSchema") or raw.get("inputSchema")
    else:
        name = raw.get("name")
        description = raw.get("description", "")
        params = raw.get("inputSchema") or raw.get("parameters")
    if not isinstance(name, str) or not name:
        raise ValueError("Simulator tool schema missing function name")
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    tool = {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params,
        },
    }
    return name, params, tool


async def invoke_simulator_chat(
    model: str,
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    json_mode: bool = True,
    use_actor_tape: bool = True,
    audit_path: Path | None = None,
    audit_meta: dict | None = None,
) -> dict:
    """Stateless direct MaaS Chat Completions call for role='user_simulator'."""
    payload = {
        "messages": messages,
        "temperature": 0,
        "top_p": 0.01,
        "max_tokens": 8000,
    }
    if tools:
        payload["tools"] = tools
    elif json_mode:
        payload["response_format"] = {"type": "json_object"}

    tape_request = {"model": model, **payload}

    async def _wire():
        started = time.monotonic()
        timeout = 24 if os.environ.get(ROUTER_ENV) else 240
        labels = {"role": "user_simulator"} if os.environ.get(ROUTER_ENV) else {}
        if maas_retry.enabled():
            ticket = select_route(model, role="user_simulator")
            completion = await asyncio.to_thread(
                maas_retry.scheduled_chat,
                model,
                payload,
                role="user_simulator",
                route=ticket,
            )
        else:
            completion = await asyncio.to_thread(
                chat_completion,
                model,
                payload,
                timeout,
                **labels,
            )
        if audit_path is not None:
            usage = completion.get("usage") or {}
            prompt_details = usage.get("prompt_tokens_details") or {}
            append(
                audit_path,
                {
                    "at": time.time(),
                    "event": "direct_chat_completion",
                    "transport": "fast_stateless_maas_chat",
                    "model": model,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "usage": {
                        "input_tokens": usage.get("prompt_tokens", 0),
                        "output_tokens": usage.get("completion_tokens", 0),
                        "total_tokens": usage.get("total_tokens", 0),
                        "cached_tokens": prompt_details.get("cached_tokens", 0),
                    },
                    **(audit_meta or {}),
                },
            )
        return "application/json", json.dumps(completion, ensure_ascii=False).encode("utf-8")

    if use_actor_tape:
        from .predicate_tape import actors

        _, raw = await actors.request("user_simulator", tape_request, _wire)
        return json.loads(raw)
    _, raw = await _wire()
    return json.loads(raw)


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def install_fast_single_simulator(runtime, config: dict, models: dict | None):
    """Install stateless direct-MaaS transport + merged DECIDE+GENERATE + retained VERIFY."""
    from gander_snapshot.common import append_jsonl, atomic_json, object_hash, sha256
    from gander_snapshot.redaction import redact
    from gander_snapshot.service_turn import PROMPTS as SERVICE_PROMPTS, ServiceTransportError
    from gander_sim.e2e_v6.contracts import QUERY_TYPES, require
    from gander_sim.e2e_v6.simulator import public_wake_event
    import jsonschema

    sim_model = (models or {}).get("user_simulator", "qwen3.8-max")
    use_tape = bool(config.get("predicate_sibling"))
    base_service = runtime.E2EServiceTurnClient
    base_simulator = runtime.E2ESimulator

    class DirectE2EServiceTurnClient(base_service):
        """Host-direct stateless Chat API replacement for Codex app-server simulator turns."""

        def __init__(self, svc_config, attempt_dir, *args, **kwargs):
            # Ensure dummy imports dict so NotesService.start() never imports CodexAppServer.
            kwargs.setdefault("imports", {"CodexAppServer": object})
            super().__init__(svc_config, attempt_dir, *args, **kwargs)
            self.model = svc_config.get("reference_model") or sim_model
            self.relay = SimpleNamespace(_technical_exhaustions=0, _technical_route="primary")
            self.system_instructions = ""
            self._turn_seq = 0
            self._tool_seq = 0
            self._openai_tools_by_name = {}
            for tool in self.user_tools:
                name, params, oai = openai_tool_schema(tool)
                self.user_schema_by_name[name] = params
                self._openai_tools_by_name[name] = oai

        async def start(self):
            if self.thread_id:
                return
            episode_id = getattr(self.state, "episode_id", None) or self.state.data.get("episode_id") or "episode"
            self.thread_id = "stateless-" + str(episode_id)
            prompt_root = getattr(self.state, "directory", None)
            frozen_sys = (
                Path(prompt_root) / "private_runtime_snapshot/prompts/e2e_v6/simulator_system.md"
                if prompt_root is not None
                else None
            )
            sys_path = frozen_sys if (frozen_sys and frozen_sys.is_file()) else (SERVICE_PROMPTS / "simulator_system.md")
            instructions = sys_path.read_text()
            notes = getattr(self, "literal_notes", None)
            if notes is not None:
                from gander_benchmark.runtime.literal_notes import SYSTEM_POLICY

                instructions = instructions + "\n\n" + SYSTEM_POLICY
                atomic_json(
                    notes.directory / "simulator_system.json",
                    {"developerInstructions": instructions, "sha256": _sha_text(instructions)},
                )
            self.system_instructions = instructions
            atomic_json(
                self.directory / "session.json",
                {
                    "thread_id": self.thread_id,
                    "model_requested": self.model,
                    "actual_model": self.model,
                    "transport": "fast_stateless_maas_chat",
                    "resumed": False,
                    "tools": self.user_tools,
                    "tool_role": "native_user_only",
                    "started_at": time.time(),
                },
            )

        def _active_tools(self, *, phase: str, format_recovery: bool) -> list[dict]:
            from gander_benchmark.runtime.literal_notes import STAGE_NAME

            notes = getattr(self, "literal_notes", None)
            compose_notes = bool(
                notes is not None
                and notes.phase == "compose"
                and notes.scope
                and notes.scope.get("catalog")
                and not format_recovery
            )
            tools = []
            if phase == "DECIDE" and not format_recovery:
                for name, oai in self._openai_tools_by_name.items():
                    if name != STAGE_NAME:
                        tools.append(oai)
            if compose_notes and STAGE_NAME in self._openai_tools_by_name:
                tools.append(self._openai_tools_by_name[STAGE_NAME])
            return tools

        def _refresh_merged_note_catalog_for_observation(self, obs_short_ref: str):
            notes = getattr(self, "literal_notes", None)
            if notes is None or notes.phase != "compose" or not notes.scope:
                return
            if not getattr(notes, "_fast_merged_scope", False):
                return
            from gander_benchmark.runtime.literal_notes import literal_catalog

            obs_map = dict(self.protocol._refs()[1]) if getattr(self, "protocol", None) else {}
            ident = obs_map.get(obs_short_ref)
            if not ident or ident not in self.state.data.get("observations", {}):
                return
            obs_rows = self.protocol._observations({obs_short_ref: ident})
            extra = literal_catalog({"allowed_facts": [], "observations": obs_rows})
            existing = notes.scope["catalog"]
            for item in extra:
                if any(r["source_ref"] == item["source_ref"] and r["text"] == item["text"] for r in existing):
                    continue
                existing.append({**item, "ref": f"L{len(existing) + 1}"})

        async def _execute_tool_call(
            self,
            call: dict,
            *,
            phase: str,
            turn_id: str,
            format_recovery: bool,
            audit: dict,
        ) -> str:
            from gander_benchmark.runtime.literal_notes import STAGE_NAME

            fn = call.get("function") or {}
            name = fn.get("name")
            raw_args = fn.get("arguments", "{}")
            call_id = str(call.get("id") or f"call-{self._tool_seq + 1}")
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except ValueError:
                arguments = None

            notes = getattr(self, "literal_notes", None)
            if name == STAGE_NAME:
                if notes is None or notes.phase != "compose" or format_recovery:
                    return json.dumps({"error": "stage_literal_notes is only permitted while composing user speech"}, ensure_ascii=False)
                key = (self.thread_id, call_id)
                sig = _sha_text(json.dumps(arguments, sort_keys=True, default=str))
                prior = notes.rpc_calls.get(key)
                if prior is not None:
                    if prior[0] != sig:
                        raise ServiceTransportError("LITERAL_NOTE_TOOL_REPLAY_CHANGED")
                    payload_obj, ok = prior[1], prior[2]
                else:
                    try:
                        if not isinstance(arguments, dict) or set(arguments) != {"literal_refs"}:
                            raise ValueError("Select literal_refs only")
                        payload_obj = notes.stage(arguments["literal_refs"])
                        ok = True
                    except (ValueError, TypeError) as err:
                        payload_obj = {"error": str(err)}
                        ok = False
                    notes.rpc_calls[key] = (sig, payload_obj, ok)
                notes.audit("stage_tool_receipt", request_id=turn_id, call_id=call_id, success=ok)
                return json.dumps(payload_obj, ensure_ascii=False)

            if phase != "DECIDE" or format_recovery or name not in self.user_schema_by_name or name == STAGE_NAME:
                return json.dumps({"error": "Tool is not permitted in this simulator phase"}, ensure_ascii=False)

            try:
                if not isinstance(arguments, dict):
                    raise ValueError("Native user arguments must be an object")
                jsonschema.validate(arguments, self.user_schema_by_name[name])
            except (ValueError, jsonschema.ValidationError):
                append_jsonl(
                    self.directory / "native-user-tools.jsonl",
                    {
                        "at": time.time(),
                        "event": "argument_rejected",
                        "request_id": turn_id,
                        "tool": name,
                        "arguments": redact(arguments),
                    },
                )
                return json.dumps(
                    {"error": "Native user tool arguments do not match its original schema. No action was executed."},
                    ensure_ascii=False,
                )

            key = (self.thread_id, call_id)
            signature = object_hash({"tool": name, "arguments": arguments})
            prior = self.user_tool_calls.get(key)
            if prior:
                if prior["signature"] != signature or prior.get("status") != "completed":
                    raise ServiceTransportError("SIMULATOR_USER_TOOL_REPLAY_UNSAFE")
                return prior["tool_message"]

            self._tool_seq += 1
            observation_id = "native-user-" + object_hash({"thread": self.thread_id, "ordinal": self._tool_seq})[:24]
            row = {
                "event": "started",
                "started_at": time.time(),
                "request_id": turn_id,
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
            self.user_tool_calls[key] = {"signature": signature, "status": "started", "request_id": turn_id}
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
            except Exception:
                append_jsonl(
                    self.directory / "native-user-tools.jsonl",
                    {
                        **row,
                        "event": "failed",
                        "failed_at": time.time(),
                        "reason": "SIMULATOR_NATIVE_USER_TOOL_FAILED",
                        "action_outcome_unknown": True,
                    },
                )
                raise ServiceTransportError("SIMULATOR_NATIVE_USER_TOOL_FAILED") from None

            completed_at = _causal_observation_time()
            if isinstance(value, dict) and value.get("actor") == "simulator_observer" and "observed_at" in value:
                value = {**value, "observed_at": completed_at}
            receipt = {**row, "event": "completed", "completed_at": completed_at, "result": value}
            self.user_tool_receipts.append(receipt)
            audit["native_user_tools_completed"] += 1
            self._observe_native_receipts()
            append_jsonl(self.directory / "native-user-tools.jsonl", receipt)

            tool_payload = {
                "observation_id": observation_id,
                "source": "native_user_tool",
                "tool": name,
                "result": value,
            }
            if getattr(self, "protocol", None) is not None:
                tool_payload = self.protocol.short_observations(tool_payload)
                short_ref = tool_payload.get("observation_id")
                if isinstance(short_ref, str) and short_ref.startswith("O"):
                    self._refresh_merged_note_catalog_for_observation(short_ref)
            tool_payload["usage"] = (
                "Actual permitted USER receipt. Use its O-reference as semantic evidence. "
                "Do not repeat the action to repair output."
            )
            rendered = json.dumps(tool_payload, ensure_ascii=False)
            self.user_tool_calls[key].update(
                status="completed",
                observation_id=observation_id,
                tool_message=rendered,
            )
            return rendered

        async def turn(self, messages, *, phase):
            async with self.lock:
                if not self.thread_id:
                    await self.start()
                self._turn_seq += 1
                turn_id = f"direct-turn-{self._turn_seq:05d}"
                audit = {
                    "thread_id": self.thread_id,
                    "request_id": turn_id,
                    "turn_id": turn_id,
                    "phase": phase,
                    "turn_completion_observed": False,
                    "turn_status": "in_progress",
                    "native_user_tools_started": 0,
                    "native_user_tools_completed": 0,
                }
                self._last_turn_audit = audit

                phase_system = messages[0]["content"]
                user_content = messages[1]["content"]
                try:
                    parsed_user = json.loads(user_content)
                except ValueError:
                    parsed_user = {}
                format_recovery = bool(isinstance(parsed_user, dict) and parsed_user.get("format_recovery"))

                combined_system = (
                    self.system_instructions + "\n\n" + phase_system
                    if self.system_instructions
                    else phase_system
                )
                chat_messages = [
                    {"role": "system", "content": combined_system},
                    {"role": "user", "content": user_content},
                ]
                active_tools = self._active_tools(phase=phase, format_recovery=format_recovery)
                relay_audit_path = self.directory.parent / "qwen_relay.jsonl"

                try:
                    for round_idx in range(8):
                        try:
                            completion = await invoke_simulator_chat(
                                self.model,
                                copy.deepcopy(chat_messages),
                                tools=active_tools or None,
                                json_mode=not bool(active_tools),
                                use_actor_tape=use_tape,
                                audit_path=relay_audit_path,
                                audit_meta={"phase": phase, "turn_id": turn_id, "tool_round": round_idx},
                            )
                        except maas_retry.Exhausted as err:
                            self.relay._technical_exhaustions += 1
                            raise ServiceTransportError("SIMULATOR_SERVICE_CALL_FAILED", http_status=429, retryable_terminal=False) from err
                        except (OSError, TimeoutError, RuntimeError, ValueError) as err:
                            status = getattr(err, "http_status", None)
                            raise ServiceTransportError(
                                "SIMULATOR_SERVICE_CALL_FAILED",
                                http_status=status,
                                retryable_terminal=status in (429, 500, 502, 503, 504),
                            ) from err

                        assistant_msg = copy.deepcopy(completion["choices"][0]["message"])
                        tool_calls = assistant_msg.get("tool_calls") or []
                        if not tool_calls:
                            content_str = assistant_msg.get("content") or ""
                            is_verify = "# Semantic review of the generated utterance" in phase_system
                            is_standalone_gen = (
                                "# Generate the user utterance" in phase_system
                                and "MERGED SINGLE-TURN" not in phase_system
                            )
                            if is_verify and round_idx == 0:
                                try:
                                    parsed_v = runtime.parse_semantic_object(content_str)
                                except Exception:
                                    parsed_v = None
                                if not (
                                    isinstance(parsed_v, dict)
                                    and isinstance(parsed_v.get("intent_satisfied"), bool)
                                    and isinstance(parsed_v.get("unsupported_claims"), bool)
                                    and isinstance(parsed_v.get("covered_facts"), list)
                                ):
                                    chat_messages.append({"role": "assistant", "content": content_str})
                                    chat_messages.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "Wrong phase schema. You are running semantic utterance review (VERIFY), "
                                                "NOT CLASSIFY, SCORE, or GENERATE. Return ONLY one JSON object: "
                                                '{"covered_facts": ["F1"], "intent_satisfied": true, "unsupported_claims": false} '
                                                "using only supplied F references (or [] if none). Never output phase, category, score, or utterance."
                                            ),
                                        }
                                    )
                                    continue
                            elif is_standalone_gen and round_idx == 0:
                                try:
                                    parsed_g = runtime.parse_semantic_object(content_str)
                                except Exception:
                                    parsed_g = None
                                has_utt = isinstance(parsed_g, dict) and isinstance(parsed_g.get("utterance"), str) and bool(parsed_g["utterance"].strip())
                                has_replan = isinstance(parsed_g, dict) and parsed_g.get("replan") is True and isinstance(parsed_g.get("reason"), str)
                                if not (has_utt or has_replan):
                                    chat_messages.append({"role": "assistant", "content": content_str})
                                    chat_messages.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "Wrong phase schema. You are running standalone utterance generation (GENERATE), "
                                                "NOT DECIDE, CLASSIFY, or SCORE. Return ONLY one JSON object: "
                                                '{"utterance": "<nonempty natural English user message>"} or {"replan": true, "reason": "<missing fact>"}. '
                                                "Never output action, option, phase, category, or score."
                                            ),
                                        }
                                    )
                                    continue
                            audit["turn_completion_observed"] = True
                            audit["turn_status"] = "completed"
                            return content_str

                        chat_messages.append(assistant_msg)
                        for tc in tool_calls:
                            tool_output = await self._execute_tool_call(
                                tc,
                                phase=phase,
                                turn_id=turn_id,
                                format_recovery=format_recovery,
                                audit=audit,
                            )
                            chat_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc["id"],
                                    "content": tool_output,
                                }
                            )
                    raise ServiceTransportError("SIMULATOR_TOOL_ROUND_LIMIT_EXCEEDED")
                except BaseException:
                    audit["turn_completion_observed"] = True
                    audit["turn_status"] = "failed"
                    raise

        async def close(self):
            return None

    class FastE2ESimulator(base_simulator):
        """Stateless E2E simulator with online SCORE disabled, merged DECIDE+GENERATE, and retained VERIFY."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.include_delivery_receipts = getattr(self, "include_delivery_receipts", False)
            self._merged_draft = None
            self._last_wait_packet = None
            self._last_wait_answer = None
            self._last_llm_decide_sig = None
            self._short_circuit_count = 0
            self._verify_skipped_count = 0
            self._verify_llm_count = 0
            self._experience_initialized = False

        async def start(self):
            result = await super().start()
            atomic_json(
                self.directory / "fast_simulator_policy.json",
                {
                    "enabled": True,
                    "version": "rl-fast-sim-opt-v2",
                    "online_classify_score": False,
                    "transport": "direct_stateless_maas_chat",
                    "merged_decide_generate": True,
                    "timers_preserved": True,
                    "wait_short_circuit_3rules": True,
                    "single_pass_self_check_verify_gate": True,
                    "verify_fallback_llm": True,
                },
            )
            return result

        def _has_interactive_device_tools(self) -> bool:
            svc = getattr(self, "service", None)
            tools = getattr(svc, "user_tools", None) or ()
            device_names = [
                str(t.get("name") or (t.get("function") or {}).get("name") or "")
                for t in tools
            ]
            device_names = [n for n in device_names if n and n not in _NON_DEVICE_USER_TOOLS]
            return len(device_names) >= 2

        def _try_short_circuit_wait(self, packet: dict, context: dict) -> tuple[dict | None, str | None]:
            """Lossless 3-rule wait short-circuit (aligned with naruto fast_simulator.py)."""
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
                    return None, None

            # Never short-circuit after an assistant message on interactive device-tool tasks (e.g. tau2:telecom)
            if self._has_interactive_device_tools() and history and history[-1].get("role") == "assistant" and kinds != {"wait"}:
                return None, None

            # Rule 1: Literally only `option 0 (wait)` exists and no assessment_options
            if kinds == {"wait"} and not assessments:
                return (
                    self.protocol.compile_decision(
                        {"option": 0, "intent": "Short-circuit wait: only wait option is eligible."}, context
                    ),
                    "rule1_only_wait",
                )

            # Never short-circuit if any speaking option depends on a pending assessment
            pending_dep_assessment = any(
                a.get("current_state") == "pending"
                and any(a["assessment"] in (o.get("required_assessments") or ()) for o in options)
                for a in assessments
            )
            if pending_dep_assessment:
                return None, None

            opt_sig = tuple(
                (o["kind"], context["options"][o["option"]]["node_id"], context["options"][o["option"]]["rule_id"])
                for o in options
            )
            cur_sig = (pub_rev, exec_state, bool(data.get("disclosure_complete")), timer_armed_unconsumed, opt_sig)

            # Rule 2: Exact same public_revision & eligible option surface while backend is still running
            if exec_state == "running" and not timer_due and self._last_llm_decide_sig == cur_sig:
                return (
                    self.protocol.compile_decision(
                        {"option": 0, "intent": "Short-circuit wait: unchanged public dialogue while backend runs."}, context
                    ),
                    "rule2_unchanged_sig",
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
                    return (
                        self.protocol.compile_decision(
                            {"option": 0, "intent": "Short-circuit wait: awaiting frontend reply to user turn."}, context
                        ),
                        "rule3_after_user_turn",
                    )

            return None, None

        async def score_pending_public_replies(self):
            """Online CLASSIFY + SCORE is removed from the rollout loop (0 LLM calls)."""
            if not self._experience_initialized or "interaction_experience" not in self.state.data:
                self.state.data.setdefault("interaction_experience_records", [])
                self._save_experience()
                self._experience_initialized = True
            return copy.deepcopy(self.state.data["interaction_experience"])

        def _enrich_merged_packet(self, packet: dict, context: dict, ident: str):
            """Attach F1..Fk fact catalogs (and L1..Lm literal catalogs when notes exist) to speakable options."""
            enriched = copy.deepcopy(packet)
            facts = self.state.script["user_facts"]["facts"]
            notes = getattr(self, "literal_notes", None)
            saved_notes_state = None
            union_facts = []
            option_fact_keys = {}

            for opt in enriched.get("options", []):
                opt_num = opt["option"]
                choice = context["options"][opt_num]
                kind = choice["kind"]
                if kind not in {"content", "interaction", "support"}:
                    continue
                if kind == "support":
                    allowed_ids = list(self.state.support_fact_ids())
                    required_ids = set()
                else:
                    row = self.state.nodes[choice["node_id"]]
                    allowed_ids = list(row["disclosure"]["allowed_fact_ids"])
                    required_ids = set(row["disclosure"]["required_fact_ids"])

                fact_catalog = []
                keys_for_opt = set()
                for idx, fid in enumerate(allowed_ids, 1):
                    prose_text = self.protocol._prose(facts[fid]["text"])
                    f_ref = f"F{idx}"
                    fact_catalog.append(
                        {
                            "ref": f_ref,
                            "text": prose_text,
                            "kind": facts[fid].get("kind"),
                            "required": fid in required_ids,
                        }
                    )
                    u_ref = f"OPT{opt_num}_{f_ref}"
                    union_facts.append({"ref": u_ref, "text": prose_text})
                    keys_for_opt.add(u_ref)
                opt["fact_catalog"] = fact_catalog
                opt["required_fact_refs"] = [item["ref"] for item in fact_catalog if item["required"]]
                option_fact_keys[opt_num] = keys_for_opt

            has_speakable = bool(option_fact_keys)
            if notes is not None and has_speakable:
                saved_notes_state = (
                    copy.deepcopy(notes.records),
                    copy.deepcopy(notes.rpc_calls),
                    copy.deepcopy(notes.scope),
                )
                notes.begin(
                    ident + ".merged",
                    {"allowed_facts": union_facts, "observations": enriched.get("observations", [])},
                )
                notes._fast_merged_scope = True
                catalog = notes.scope["catalog"]
                enriched["literal_catalog"] = catalog
                for opt in enriched.get("options", []):
                    opt_num = opt["option"]
                    if opt_num not in option_fact_keys:
                        continue
                    allowed_sources = set(option_fact_keys[opt_num])
                    if opt.get("observation_claims_allowed", True):
                        allowed_sources.update(obs["ref"] for obs in enriched.get("observations", []))
                    opt["allowed_literal_refs"] = [
                        item["ref"] for item in catalog if item["source_ref"] in allowed_sources
                    ]
            return enriched, saved_notes_state, has_speakable

        def _restore_notes(self, saved_notes_state):
            notes = getattr(self, "literal_notes", None)
            if notes is not None and saved_notes_state is not None:
                notes.records, notes.rpc_calls, notes.scope = copy.deepcopy(saved_notes_state)
                notes._fast_merged_scope = False
                notes.phase = None

        def _validate_merged_note_scope(self, utterance: str, decision: dict) -> bool:
            notes = getattr(self, "literal_notes", None)
            if notes is None:
                return True
            from gander_benchmark.runtime.literal_notes import literal_catalog, referenced_paths

            paths = referenced_paths(utterance)
            if not paths:
                return True
            try:
                attachments = notes.attachments(utterance)
            except ValueError:
                return False
            bound_plan = {
                **decision["speak_plan"],
                "_node_id": decision["target_node_id"],
                "_goal": self.state.data["current_goal"],
                "_purpose": decision["purpose"],
            }
            gen_packet, _ = self.protocol.generation_packet(bound_plan)
            allowed_values = {item["text"] for item in literal_catalog(gen_packet)}
            for att in attachments:
                if att["path"] in notes.published:
                    continue
                if not all(val in allowed_values for val in att["values"]):
                    return False
            return True

        async def turn(self, prompt_name, packet, **kwargs):
            merged = bool(kwargs.pop("_merged_decide_generate", False))
            compose_notes = bool(kwargs.pop("_merged_compose_notes", False))
            if not merged:
                return await super().turn(prompt_name, packet, **kwargs)

            # Verify both underlying frozen prompts are intact before composing merged prompt in memory.
            for required_prompt in ("host_decide.md", "host_generate.md"):
                p = self.prompt_root / required_prompt
                require(
                    sha256(p) == self.prompt_policy["phase_prompt_sha256"].get(required_prompt),
                    "Simulator phase prompt changed after startup",
                )
            merged_prompt = (
                (self.prompt_root / "host_decide.md").read_text().rstrip()
                + "\n\n---\n\n"
                + (self.prompt_root / "host_generate.md").read_text().rstrip()
                + "\n\n---\n\n"
                + MERGED_SINGLE_CONTRACT
            )

            notes = getattr(self, "literal_notes", None)
            phase = kwargs["phase"]
            ident = kwargs.get("ident") or packet["decision_id"]
            event = packet.get("current_host_event")
            if phase == "DECIDE" and isinstance(event, dict) and event.get("kind") == "reconsider_visible_state":
                packet = {
                    **packet,
                    "format_recovery": {
                        "instruction": "Correct the unaccepted JSON decision using current visible receipts. Do not execute native USER actions again."
                    },
                }

            async with self.turn_lock:
                if notes is not None:
                    notes.phase = "compose" if compose_notes else None
                try:
                    atomic_json(
                        self.directory / (ident + ".request.json"),
                        {
                            "thread_id": self.service.thread_id,
                            "phase": phase,
                            "prompt": "host_decide.md+host_generate.md",
                            "prompt_text": merged_prompt,
                            "input": packet,
                        },
                    )
                    started = time.time()
                    self.state.data["simulator_activity"] = {
                        "in_flight": True,
                        "phase": phase,
                        "request_id": ident,
                        "started_at": started,
                    }
                    self.state.save()
                    try:
                        messages = [
                            {"role": "system", "content": merged_prompt},
                            {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
                        ]
                        attempt_stem = self.directory / f"{ident}.attempt-01"
                        atomic_json(
                            str(attempt_stem) + ".request.json",
                            {"phase": phase, "logical_request_id": ident, "attempt": 1, "input": packet},
                        )
                        raw = await self.service.turn(messages, phase=phase)
                        if raw is None or (isinstance(raw, str) and not raw.strip()):
                            raise ServiceTransportError("SIMULATOR_SERVICE_EMPTY_RESPONSE")
                        Path(str(attempt_stem) + ".raw.txt").write_text(raw)
                        (self.directory / (ident + ".raw.txt")).write_text(raw)
                        value = runtime.parse_semantic_object(raw)
                        atomic_json(str(attempt_stem) + ".response.json", value)
                        atomic_json(self.directory / (ident + ".response.json"), value)
                        return value
                    finally:
                        self.state.data["simulator_activity"]["in_flight"] = False
                        self.state.exclude_api_time(time.time() - started)
                finally:
                    if notes is not None:
                        notes.phase = None

        async def decide(self, event):
            await self.score_pending_public_replies()
            self.state.data["decisions"] += 1
            self.state.save()
            wake = public_wake_event(event)
            packet, context = self.protocol.decision_packet(wake)
            packet["observer_resources"] = self.observer.describe()
            ident = "decide-%05d" % self.state.data["decisions"]

            recovery = getattr(self, "_local_recovery", None) or {}
            is_retry = bool(recovery.get("attempt", 1) > 1)
            # 1. Lossless 3-rule wait short-circuit (aligned with naruto fast_simulator.py; never active on retry/recovery)
            if not is_retry and packet.get("current_event") != "reconsider_visible_state":
                short_decision, short_rule = self._try_short_circuit_wait(packet, context)
                if short_decision is not None:
                    self._short_circuit_count += 1
                    self._merged_draft = None
                    atomic_json(
                        self.directory / (ident + ".dedup_wait.json"),
                        {"deduplicated": True, "decision_id": ident, "rule": short_rule},
                    )
                    atomic_json(self.directory / (ident + ".response.json"), short_decision)
                    return short_decision

            # Compute current public decision surface signature before LLM DECIDE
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

            self._merged_draft = None
            enriched_packet, saved_notes_state, has_speakable = self._enrich_merged_packet(packet, context, ident)
            try:
                answer = await self.turn(
                    "host_decide.md",
                    enriched_packet,
                    phase="DECIDE",
                    ident=ident + ".semantic",
                    semantic=True,
                    _merged_decide_generate=True,
                    _merged_compose_notes=has_speakable,
                )
                answer = _sanitize_merged_decision_answer(answer)
                decision = self.protocol.compile_decision(answer, context)
            except BaseException:
                self._restore_notes(saved_notes_state)
                raise

            notes = getattr(self, "literal_notes", None)
            if decision["action"] == "speak":
                self._last_wait_packet = None
                self._last_wait_answer = None
                self._last_llm_decide_sig = None
                utterance = answer.get("utterance")
                if (
                    not answer.get("replan")
                    and isinstance(utterance, str)
                    and utterance.strip()
                    and self._validate_merged_note_scope(utterance, decision)
                ):
                    if notes is not None:
                        notes._fast_merged_scope = False
                    self._merged_draft = {
                        "public_revision": self.state.data["public_revision"],
                        "current_goal": self.state.data["current_goal"],
                        "target_node_id": decision["target_node_id"],
                        "rule_id": decision["speak_plan"]["generation_rule_id"],
                        "support_reply_to": decision["speak_plan"].get("support_reply_to_message_id"),
                        "utterance": utterance,
                        "covered_facts": answer.get("covered_facts") if isinstance(answer.get("covered_facts"), list) else [],
                        "intent_satisfied": answer.get("intent_satisfied"),
                        "unsupported_claims": answer.get("unsupported_claims"),
                        "notes_scope": copy.deepcopy(notes.scope) if notes is not None else None,
                        "saved_notes_state": saved_notes_state,
                    }
                else:
                    self._restore_notes(saved_notes_state)
            else:
                # Non-speaking choices (wait, timed_wait, disclosure_complete, completion)
                # never stage or retain draft notes; timers arm/keep 100% natively.
                self._restore_notes(saved_notes_state)
                choice = context["options"][answer["option"]]
                if (
                    choice["kind"] == "wait"
                    and decision.get("purpose") == "await_execution"
                    and not decision.get("node_updates")
                    and self.state.data.get("timer") is None
                ):
                    self._last_wait_packet = copy.deepcopy(packet)
                    self._last_wait_answer = copy.deepcopy(answer)
                    self._last_llm_decide_sig = cur_sig
                else:
                    self._last_wait_packet = None
                    self._last_wait_answer = None
                    self._last_llm_decide_sig = None

            atomic_json(self.directory / (ident + ".response.json"), decision)
            return decision

        async def generate(self, plan):
            self.state.data["generations"] += 1
            self.state.save()
            packet, context = self.protocol.generation_packet(plan)
            ident = "generate-%05d" % self.state.data["generations"]

            draft = self._merged_draft
            self._merged_draft = None
            notes = getattr(self, "literal_notes", None)
            rejection_feedback = None

            if (
                draft is not None
                and draft["public_revision"] == self.state.data["public_revision"]
                and draft["current_goal"] == self.state.data["current_goal"]
                and draft["target_node_id"] == plan.get("_node_id")
                and draft["rule_id"] == plan.get("generation_rule_id")
                and draft["support_reply_to"] == plan.get("support_reply_to_message_id")
            ):
                if notes is not None and draft["notes_scope"] is not None:
                    notes.scope = copy.deepcopy(draft["notes_scope"])
                utterance = draft["utterance"]
                atomic_json(
                    self.directory / (ident + ".text.response.json"),
                    {
                        "utterance": utterance,
                        "source": "merged_decide_generate",
                        "self_reported_covered_facts": draft["covered_facts"],
                    },
                )
                try:
                    # Single-pass self-check + deterministic rule gate: skip redundant LLM host_verify
                    # when merged draft passes all structural/fact/note/self-check gates; fall back to
                    # official LLM host_verify.md on ANY uncertainty or gate failure.
                    req_ids = set(context["plan"]["required_fact_ids"])
                    valid_f_refs = set(context["fact_refs"].keys())
                    covered_facts = [
                        f for f in (draft.get("covered_facts") or [])
                        if isinstance(f, str) and f in valid_f_refs
                    ]
                    covered_ids = {context["fact_refs"][f] for f in covered_facts}
                    sane, sane_reason = _local_utterance_sanity(utterance, require_non_trivial=bool(req_ids))
                    notes_ok = True
                    if notes is not None:
                        try:
                            notes.attachments(utterance)
                        except ValueError:
                            notes_ok = False
                    self_ok = (
                        draft.get("intent_satisfied") is True
                        and draft.get("unsupported_claims") is False
                    )
                    if sane and notes_ok and self_ok and req_ids <= covered_ids:
                        verification = {
                            "covered_facts": covered_facts,
                            "intent_satisfied": True,
                            "unsupported_claims": False,
                            "verify_mode": "single_pass_self_check_rule_passed",
                        }
                        atomic_json(self.directory / (ident + ".verify.response.json"), verification)
                        generated = self.protocol.compile_generation({"utterance": utterance}, verification, context)
                        self._verify_skipped_count += 1
                        atomic_json(self.directory / (ident + ".response.json"), generated)
                        return generated

                    # Conditional LLM fallback VERIFY when local gate did not strictly pass
                    self._verify_llm_count += 1
                    verification = await self.turn(
                        "host_verify.md",
                        self.protocol.verification_packet(utterance, context),
                        phase="GENERATE",
                        ident=ident + ".verify",
                        semantic=True,
                    )
                    generated = self.protocol.compile_generation({"utterance": utterance}, verification, context)
                    atomic_json(self.directory / (ident + ".response.json"), generated)
                    return generated
                except (ValueError, KeyError) as verify_err:
                    # Merged draft failed retained VERIFY; restore note state and fall back
                    # cleanly to standalone GENERATE + retained VERIFY with rejection feedback.
                    self._restore_notes(draft.get("saved_notes_state"))
                    rejection_feedback = {
                        "rejected_utterance": utterance,
                        "reason": str(verify_err)[:320],
                    }

            if rejection_feedback is not None:
                packet = {**packet, "previous_verification_rejection": rejection_feedback}

            # Standalone GENERATE + retained VERIFY (used on timer expiration via deferred_plan(),
            # replan decisions, or fallback after a VERIFY rejection on the merged draft).
            answer = await self.turn(
                "host_generate.md",
                packet,
                phase="GENERATE",
                ident=ident + ".text",
                semantic=True,
            )
            verification = None
            if not answer.get("replan"):
                utterance = answer.get("utterance")
                require(isinstance(utterance, str) and utterance.strip(), "Generated user utterance must be nonempty text")
                verification = await self.turn(
                    "host_verify.md",
                    self.protocol.verification_packet(utterance, context),
                    phase="GENERATE",
                    ident=ident + ".verify.fallback" if rejection_feedback else ident + ".verify",
                    semantic=True,
                )
            generated = self.protocol.compile_generation(answer, verification, context)
            atomic_json(self.directory / (ident + ".response.json"), generated)
            return generated

    runtime.E2EServiceTurnClient = DirectE2EServiceTurnClient
    runtime.E2ESimulator = FastE2ESimulator
    return runtime


def fast_multitask_simulator_type(native):
    """Wrap multitask Simulator with stateless prefix, no online SCORE, merged DECIDE+GENERATE, and retained VERIFY."""

    class FastMultitaskSimulator(native):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.include_delivery_receipts = getattr(self, "include_delivery_receipts", False)
            self._merged_draft = None
            self._turn_counter = 0
            self._eligible_cache_key = None
            self._eligible_cache_value = None
            self._last_wait_sig = None
            self._eligible_cache_hits = 0
            self._decide_short_circuit_hits = 0
            self._verify_skipped_count = 0
            self._verify_llm_count = 0
            self._static_prefix = [
                {"role": "system", "content": self.prompts["simulator"]},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"user_knowledge": self.original, "persona": self.persona},
                        ensure_ascii=False,
                    ),
                },
                {"role": "assistant", "content": '{"status": "ready"}'},
            ]

        async def eligible(self, coverage, public):
            """Lossless eligible() deduplication & user-last short-circuit (0 LLM calls on unchanged public+candidates)."""
            from common import append as mt_append

            candidates = coverage.candidates()
            if not public:
                return [n for n in candidates if n["trigger_source"] == "episode_start"], False

            # Lossless Rule A: when no authored candidates remain and the latest public message is from USER,
            # there cannot be an unanswered assistant question.
            if not candidates and public[-1].get("role") == "user":
                self._eligible_cache_hits += 1
                mt_append(
                    self.directory / "node_matching.jsonl",
                    {
                        "at": time.time(),
                        "cached": True,
                        "rule": "no_candidates_after_user",
                        "result": {"eligible_ids": [], "unanswered_question": False},
                        "public_message_count": len(public),
                    },
                )
                return [], False

            # Lossless Rule B: eligible() depends strictly on immutable (public message IDs, candidate node IDs).
            cache_key = (
                tuple(m.get("id") for m in public),
                tuple(n["id"] for n in candidates),
            )
            if cache_key == self._eligible_cache_key and self._eligible_cache_value is not None:
                cached_ids, cached_unanswered = self._eligible_cache_value
                self._eligible_cache_hits += 1
                elig = [n for n in candidates if n["id"] in cached_ids]
                elig.sort(key=lambda n: not n["required"])
                mt_append(
                    self.directory / "node_matching.jsonl",
                    {
                        "at": time.time(),
                        "cached": True,
                        "rule": "unchanged_public_and_candidates",
                        "result": {"eligible_ids": [n["id"] for n in elig], "unanswered_question": cached_unanswered},
                        "public_message_count": len(public),
                    },
                )
                return elig, cached_unanswered

            elig, unanswered = await super().eligible(coverage, public)
            self._eligible_cache_key = cache_key
            self._eligible_cache_value = ({n["id"] for n in elig}, bool(unanswered))
            return elig, unanswered

        async def score(self, message, public):
            """Online CLASSIFY + SCORE is disabled in RL (0 LLM calls, no history bloat)."""
            from common import save

            if not (self.directory / "interaction_experience.json").exists():
                save(self.directory / "interaction_experience.json", self.experience)
            return None

        def _executed_user_receipts(self) -> list[dict]:
            rows = []
            for call_id, (fn, val) in self.tool_receipts.items():
                if fn.get("name") == "stage_literal_notes":
                    continue
                rows.append({"call_id": call_id, "tool": fn.get("name"), "arguments": fn.get("arguments"), "result": val})
            return rows

        async def phase(self, phase, packet, prompt="", tools=None, validate=None, route="primary"):
            """Stateless O(1)-turn-depth phase call using fixed cacheable prefix + self-contained packet."""
            from common import append as mt_append, save
            from simulator import SimulatorFailure
            from transport import parse_json

            self._turn_counter += 1
            packet = copy.deepcopy(packet)
            public = packet.pop("public_history", packet.pop("public_messages", []))
            packet.pop("user_knowledge", None)
            packet.pop("persona", None)
            packet["public_messages"] = public
            packet["public_revision"] = len(public)
            prior_receipts = self._executed_user_receipts()
            if prior_receipts:
                packet["executed_user_tool_receipts"] = prior_receipts

            turn_messages = [
                *copy.deepcopy(self._static_prefix),
                {
                    "role": "user",
                    "content": json.dumps(
                        {"phase": phase, "phase_instructions": prompt, "input": packet},
                        ensure_ascii=False,
                    ),
                },
            ]
            allow_stage = phase in ("GENERATE", "DECIDE_GENERATE")
            allow_user_tools = phase in ("DECIDE", "DECIDE_GENERATE") and bool(self.business)
            allowed_user_names = (
                {s["function"]["name"] for s in self.business.user_schemas}
                if allow_user_tools
                else set()
            )

            malformed = 0
            tool_rounds = 0
            while tool_rounds < 8:
                answer = await self.client.call(
                    copy.deepcopy(turn_messages),
                    tools=tools,
                    json_mode=not bool(tools),
                    route="fallback" if malformed == 3 else route,
                )
                turn_messages.append(answer)
                if not answer.get("tool_calls"):
                    mt_append(
                        self.directory / "simulator_turns.jsonl",
                        {"turn": self._turn_counter, "phase": phase, "public_revision": len(public), "response": answer},
                    )
                    save(self.directory / "simulator_history.json", turn_messages)
                    try:
                        result = parse_json(answer.get("content") or "")
                        if validate:
                            validate(result)
                        return result
                    except (ValueError, TypeError, KeyError) as exc:
                        malformed += 1
                        if malformed >= 4:
                            raise SimulatorFailure("Simulator JSON/schema recovery exhausted: " + phase) from exc
                        mt_append(
                            self.directory / "simulator_format_errors.jsonl",
                            {"phase": phase, "attempt": malformed, "error": str(exc)},
                        )
                        if phase == "GENERATE":
                            if "reply_schema" in packet:
                                schema_hint = (
                                    "Wrong phase schema. You are in phase GENERATE (NOT CLASSIFY or SCORE). "
                                    'Return ONLY {"utterance": "<nonempty natural English user message>"} '
                                    'or {"action": "wait", "reason": "<which trigger is missing>"}. '
                                )
                            else:
                                schema_hint = (
                                    "Wrong phase schema. You are in standalone phase GENERATE (NOT DECIDE, CLASSIFY, or SCORE). "
                                    'Do NOT return {"action": "wait"}, {"action": "end"}, category, or score. '
                                    'Return ONLY {"utterance": "<nonempty natural English user message>"} following current_rule. '
                                )
                        elif phase in ("DECIDE_GENERATE", "DECIDE"):
                            schema_hint = (
                                f"Wrong phase schema for {phase} (NOT CLASSIFY or SCORE). "
                                'Return ONLY {"action": "speak", "intent": "...", "reason": "...", "covered_facts": ["F1"], "utterance": "<nonempty natural English user message>"} '
                                'when speaking, or {"action": "wait|end", "intent": "...", "reason": "..."} when not speaking. '
                            )
                        else:
                            schema_hint = "Return the requested JSON object and schema only. "
                        turn_messages.append(
                            {
                                "role": "user",
                                "content": (
                                    schema_hint
                                    + "Correction: "
                                    + str(exc)
                                    + ". Keep the same authorized phase and facts. "
                                    "Already executed USER actions and their real receipts remain valid; never repeat them."
                                ),
                            }
                        )
                        continue

                tool_rounds += 1
                for call in answer["tool_calls"]:
                    function = call["function"]
                    if call["id"] in self.tool_receipts:
                        old, value = self.tool_receipts[call["id"]]
                        if old != function:
                            raise SimulatorFailure("Reused tool call ID with different arguments")
                        turn_messages.append(
                            {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(value, ensure_ascii=False)}
                        )
                        continue
                    try:
                        args = json.loads(function["arguments"])
                        if not isinstance(args, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                        if allow_stage and function["name"] == "stage_literal_notes":
                            value = self.notes.stage(args["literal_refs"])
                        elif allow_user_tools and function["name"] in allowed_user_names:
                            value = await self.user_actions.invoke(function["name"], args)
                        else:
                            raise ValueError("Tool not permitted in this phase")
                    except SimulatorFailure:
                        raise
                    except (ValueError, KeyError, TypeError) as exc:
                        value = {"error": type(exc).__name__, "message": str(exc)}
                    self.tool_receipts[call["id"]] = (copy.deepcopy(function), value)
                    turn_messages.append(
                        {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(value, ensure_ascii=False)}
                    )
            raise SimulatorFailure("Simulator tool cycle limit exceeded")

        async def framework_json(self, prompt, packet, validate):
            from simulator import SimulatorFailure
            from transport import parse_json

            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
            ]
            is_verify = prompt == self.prompts.get("verify") or ("candidate" in packet and "current_rule" in packet)
            for attempt in range(4):
                answer = await self.matcher.call(messages, route="fallback" if attempt == 3 else "primary")
                try:
                    result = parse_json(answer.get("content") or "")
                    validate(result)
                    return result
                except (ValueError, TypeError, KeyError) as exc:
                    if attempt == 3:
                        raise SimulatorFailure("Framework JSON/schema recovery exhausted") from exc
                    if is_verify:
                        fix_prompt = (
                            "Wrong phase schema. You are running semantic utterance verification (VERIFY), "
                            "NOT CLASSIFY, SCORE, DECIDE, or GENERATE. Return ONLY one JSON object: "
                            '{"valid": true, "reason": "brief explanation"} or {"valid": false, "reason": "brief explanation"}. '
                            "Correction: " + str(exc)
                        )
                    else:
                        fix_prompt = (
                            "Correct only the JSON/schema error: "
                            + str(exc)
                            + ". Use only supplied candidates and actual evidence."
                        )
                    messages.extend([answer, {"role": "user", "content": fix_prompt}])

        @staticmethod
        def _support_rule_text() -> str:
            return (
                "Respond naturally to the actual public conversation. "
                "You may confirm work already requested, answer yes/no, choose within the original task scope, "
                "correct a misunderstanding using known facts, acknowledge a report, or say unknown when a "
                "technical fact was not supplied. Do not repeat an already delivered request, invent facts, "
                "reveal future node information, or add requirements."
            )

        async def decide(self, node, public, coverage, execution=None):
            from gander_benchmark.runtime.literal_notes import GENERATE_POLICY, STAGE_SCHEMA

            rule = node["generation_rule"] if node else self._support_rule_text()
            ident = uuid.uuid4().hex
            saved_notes_state = (
                copy.deepcopy(self.notes.records),
                copy.deepcopy(self.notes.rpc_calls),
                copy.deepcopy(self.notes.scope),
            )
            self.notes.begin(ident, {"allowed_facts": [{"ref": "F1", "text": rule}]})
            self.notes.phase = "compose"
            catalog = self.notes.scope["catalog"]

            packet = {
                "public_history": public,
                "user_knowledge": self.original,
                "persona": self.persona,
                "current_rule": node["generation_rule"] if node else None,
                "speech_rule_if_speaking": rule,
                "fact_catalog": [{"ref": "F1", "text": rule}],
                "literal_catalog": catalog,
                "previously_delivered_rules": list(self.delivered_rules.values()),
                "coverage_satisfied": coverage.report()["satisfied"],
                "completion_policy": coverage.completion_policy,
                "execution": execution or {},
            }
            prompt_parts = []
            needs_turn = False
            needs_answer = False
            if getattr(self, "include_delivery_receipts", False):
                packet["accepted_script_turns"] = {k: v["turn_id"] for k, v in coverage.delivered.items()}
                packet["current_rule_id"] = node["id"] if node else None
                prompt_parts.append(
                    "Only accepted_script_turns and actual public USER messages establish delivery. "
                    "Drafting a line during GENERATE does not deliver it. When a new follow-up is eligible, "
                    "base your decision on the public conversation and these delivery receipts."
                )
                needs_turn = bool(
                    node
                    and node["required"]
                    and node["id"] not in coverage.delivered
                    and not packet["coverage_satisfied"]
                    and packet["execution"].get("terminal_and_idle")
                    and not packet["execution"].get("unanswered_public_question")
                )
                needs_answer = bool(node is None and packet["execution"].get("unanswered_public_question"))
                if needs_answer:
                    prompt_parts.append(
                        "The last public reply is awaiting the user. Answer the actual question or choose "
                        "among the offered options using only authorized facts. A decision to finish can "
                        "be expressed publicly to answer the question."
                    )
            awaiting_assistant_after_user = bool(node is None and public and public[-1].get("role") == "user")
            has_user_tools = bool(self.business and getattr(self.business, "user_schemas", None))
            terminal_idle = bool(packet["execution"].get("terminal_and_idle"))
            wait_sig = (
                tuple(m.get("id") for m in public),
                node["id"] if node else None,
                bool(packet["coverage_satisfied"]),
                bool(packet["execution"].get("unanswered_public_question")),
                terminal_idle,
            )

            # Lossless Short-Circuit 1: latest public message is already from USER with no eligible node -> only wait is legal.
            if awaiting_assistant_after_user and not needs_turn and not needs_answer:
                self.notes.records, self.notes.rpc_calls, self.notes.scope = copy.deepcopy(saved_notes_state)
                self.notes.phase = None
                self._merged_draft = None
                self._decide_short_circuit_hits += 1
                return {
                    "action": "wait",
                    "intent": "Short-circuit wait: latest public message is from user awaiting assistant reply.",
                    "reason": "latest_public_is_user",
                    "short_circuited": True,
                }

            # Lossless Short-Circuit 2: unchanged (public, candidate, coverage) wait while backend execution runs.
            if (
                not has_user_tools
                and not needs_turn
                and not needs_answer
                and not terminal_idle
                and self._last_wait_sig is not None
                and wait_sig == self._last_wait_sig
            ):
                self.notes.records, self.notes.rpc_calls, self.notes.scope = copy.deepcopy(saved_notes_state)
                self.notes.phase = None
                self._merged_draft = None
                self._decide_short_circuit_hits += 1
                return {
                    "action": "wait",
                    "intent": "Short-circuit wait: unchanged public dialogue and candidate while execution runs.",
                    "reason": "unchanged_wait_sig",
                    "short_circuited": True,
                }

            if awaiting_assistant_after_user:
                prompt_parts.append(
                    "The latest public message was already spoken by the USER and no assistant reply has arrived yet. "
                    "Do not speak two unprompted support turns in a row; use wait."
                )
            prompt_parts.append(MERGED_MULTITASK_CONTRACT)
            if catalog:
                prompt_parts.append(GENERATE_POLICY)

            tools = list(self.business.user_schemas) if self.business else []
            if catalog:
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": STAGE_SCHEMA["name"],
                            "description": STAGE_SCHEMA["description"],
                            "parameters": STAGE_SCHEMA["inputSchema"],
                        },
                    }
                )

            def validate(result):
                if result.get("action") not in {"speak", "wait", "end"}:
                    raise ValueError("action must be speak, wait, or end")
                if needs_turn and result["action"] != "speak":
                    raise ValueError(
                        "No task or delivery is pending. The eligible required follow-up has no delivery "
                        "receipt and coverage is still open. Use speak for the current rule."
                    )
                if needs_answer and result["action"] != "speak":
                    raise ValueError(
                        "A concrete public question is awaiting you. Use speak "
                        "to answer, decline, or acknowledge the choice without adding requirements."
                    )
                if awaiting_assistant_after_user and result["action"] == "speak":
                    raise ValueError(
                        "The latest public message is already from the USER and awaits the assistant. Use wait instead of speaking consecutively without a new node."
                    )
                if result["action"] == "speak":
                    text = result.get("utterance")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("When action is speak, include a nonempty string utterance in the same JSON object")

            self._merged_draft = None
            try:
                result = await self.phase(
                    "DECIDE_GENERATE",
                    packet,
                    prompt="\n\n".join(prompt_parts),
                    tools=tools or None,
                    validate=validate,
                )
            except BaseException:
                self.notes.records, self.notes.rpc_calls, self.notes.scope = copy.deepcopy(saved_notes_state)
                self.notes.phase = None
                raise
            finally:
                self.notes.phase = None

            if result["action"] == "speak" and isinstance(result.get("utterance"), str) and result["utterance"].strip():
                self._last_wait_sig = None
                self._merged_draft = {
                    "node_id": node["id"] if node else None,
                    "public_ids": [m["id"] for m in public],
                    "ident": ident,
                    "utterance": result["utterance"],
                    "self_valid": result.get("self_valid"),
                    "self_reason": result.get("self_reason"),
                    "notes_scope": copy.deepcopy(self.notes.scope),
                    "saved_notes_state": saved_notes_state,
                }
            else:
                self.notes.records, self.notes.rpc_calls, self.notes.scope = copy.deepcopy(saved_notes_state)
                if result.get("action") == "wait" and not terminal_idle and not has_user_tools:
                    self._last_wait_sig = wait_sig
                else:
                    self._last_wait_sig = None
            return result

        async def generate(self, node, public):
            from common import append as mt_append
            from gander_benchmark.runtime.literal_notes import GENERATE_POLICY, STAGE_SCHEMA
            from simulator import SimulatorFailure

            rule = node["generation_rule"] if node else self._support_rule_text()
            draft = self._merged_draft
            self._merged_draft = None
            use_draft = bool(
                draft is not None
                and draft["node_id"] == (node["id"] if node else None)
                and draft["public_ids"] == [m["id"] for m in public]
            )

            ident = draft["ident"] if use_draft else uuid.uuid4().hex
            if use_draft:
                self.notes.scope = copy.deepcopy(draft["notes_scope"])
            else:
                self.notes.begin(ident, {"allowed_facts": [{"ref": "current_rule", "text": rule}]})
            self.notes.phase = "compose"

            schema = {
                "type": "function",
                "function": {
                    "name": STAGE_SCHEMA["name"],
                    "description": STAGE_SCHEMA["description"],
                    "parameters": STAGE_SCHEMA["inputSchema"],
                },
            }
            packet = {
                "current_rule": rule,
                "public_history": public,
                "persona": self.persona,
                "user_knowledge": self.original,
                "literal_catalog": self.notes.scope["catalog"],
                "previously_delivered_rules": list(self.delivered_rules.values()),
            }
            allow_defer = False

            def deferred(result):
                return (
                    allow_defer
                    and result.get("action") == "wait"
                    and not result.get("utterance")
                    and isinstance(result.get("reason"), str)
                    and bool(result["reason"].strip())
                )

            def validate(result):
                if deferred(result):
                    return
                if not isinstance(result.get("utterance"), str) or not result["utterance"].strip():
                    raise ValueError("utterance must be a nonempty string")

            def validate_check(result):
                if type(result.get("valid")) is not bool or not isinstance(result.get("reason"), str):
                    raise ValueError("Verifier requires boolean valid and string reason")

            try:
                for attempt in range(4):
                    if attempt == 0 and use_draft:
                        generated = {"utterance": draft["utterance"]}
                    else:
                        if attempt == 1 and use_draft:
                            # Reset scope cleanly before standalone fallback generation.
                            self.notes.records, self.notes.rpc_calls, self.notes.scope = copy.deepcopy(
                                draft["saved_notes_state"]
                            )
                            self.notes.begin(ident, {"allowed_facts": [{"ref": "current_rule", "text": rule}]})
                            self.notes.phase = "compose"
                            packet["literal_catalog"] = self.notes.scope["catalog"]
                        stage_tools = [schema] if packet["literal_catalog"] else None
                        generated = await self.phase(
                            "GENERATE",
                            packet,
                            prompt=GENERATE_POLICY
                            + "\nBefore referencing a new note, you MUST call stage_literal_notes and receive its actual "
                            "successful result. Never invent a note path. If no tool was called, keep the original "
                            "literal in the utterance rather than claim a nonexistent file.",
                            tools=stage_tools,
                            validate=validate,
                            route="fallback" if attempt == 3 else "primary",
                        )
                    if deferred(generated):
                        mt_append(
                            self.directory / "generation_verification.jsonl",
                            {
                                "generation_id": ident,
                                "attempt": attempt + 1,
                                "deferred": True,
                                "reason": generated["reason"],
                                "node_id": node["id"],
                            },
                        )
                        return None, []

                    text = generated.get("utterance")
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("Simulator did not generate a user utterance")
                    try:
                        attachments = self.notes.attachments(text)
                    except ValueError as exc:
                        packet["previous_rejection"] = str(exc) + ". Call the actual notes tool first, or omit the file reference."
                        mt_append(
                            self.directory / "generation_verification.jsonl",
                            {
                                "generation_id": ident,
                                "attempt": attempt + 1,
                                "utterance": text,
                                "source": "merged_decide_generate" if (attempt == 0 and use_draft) else "standalone_generate",
                                "check": {"valid": False, "reason": packet["previous_rejection"]},
                            },
                        )
                        continue

                    # Single-pass self-check + deterministic rule gate on merged draft:
                    # skip redundant LLM verify when merged draft passes all local checks + self_valid=True;
                    # fall back to full official LLM verify on any uncertainty or standalone fallback turn.
                    if attempt == 0 and use_draft:
                        sane, _ = _local_utterance_sanity(text, require_non_trivial=bool(node is not None))
                        if sane and draft.get("self_valid") is True:
                            checked = {
                                "valid": True,
                                "reason": str(draft.get("self_reason") or "single_pass_self_check_rule_passed"),
                                "verify_mode": "single_pass_self_check_rule_passed",
                            }
                            self._verify_skipped_count += 1
                            mt_append(
                                self.directory / "generation_verification.jsonl",
                                {
                                    "generation_id": ident,
                                    "attempt": attempt + 1,
                                    "utterance": text,
                                    "source": "merged_decide_generate",
                                    "check": checked,
                                    "attachments": attachments,
                                },
                            )
                            return text, attachments

                    # Conditional LLM fallback VERIFY (standalone fallback or merged draft failed local gate)
                    self._verify_llm_count += 1
                    checked = await self.framework_json(
                        self.prompts["verify"],
                        {
                            "current_node": node,
                            "current_rule": rule,
                            "user_knowledge": self.original,
                            "public_history": public,
                            "candidate": text,
                            "previously_delivered_rules": list(self.delivered_rules.values()),
                            "literal_attachments": attachments,
                        },
                        validate_check,
                    )
                    mt_append(
                        self.directory / "generation_verification.jsonl",
                        {
                            "generation_id": ident,
                            "attempt": attempt + 1,
                            "utterance": text,
                            "source": "merged_decide_generate" if (attempt == 0 and use_draft) else "standalone_generate",
                            "check": checked,
                            "attachments": attachments,
                        },
                    )
                    if checked.get("valid") is True:
                        return text, attachments
                    packet["previous_rejection"] = checked["reason"]
                    if node and getattr(self, "include_delivery_receipts", False):
                        allow_defer = True
                        packet["reply_schema"] = (
                            'Return {"utterance":"..."} for an eligible follow-up. If the verifier '
                            "has identified an unmet trigger in the actual public history, return "
                            '{"action":"wait","reason":"which trigger is missing"} and the draft will be discarded.'
                        )
                raise SimulatorFailure("User generation failed semantic verification")
            finally:
                self.notes.phase = None

    return FastMultitaskSimulator

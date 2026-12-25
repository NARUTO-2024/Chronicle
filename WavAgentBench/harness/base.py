"""Pluggable static harness profiles and sample embedding utilities for WavAgentBench."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
DEFAULT_TOOL_PLACEHOLDER = "{{DYNAMIC_TOOLS_JSON_SCHEMA}}"
LEGACY_CN_TOOL_PLACEHOLDER = "{{RUNTIME_DYNAMIC_TOOL_SCHEMAS}}"

DEFAULT_BUSINESS_TOOL_GUIDANCE = (
    "In addition to your background coordination interface, direct business functions are "
    "registered for this turn. When the user's request can be fulfilled directly by these "
    "business functions, call them directly rather than delegating to the background worker; "
    "when the user asks a simple question answerable directly from conversation context or "
    "general knowledge, answer directly without calling any tool."
)

REALTIME_XML_DELEGATE_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "delegate",
    "description": (
        "Delegate a task, user update, or business-tool request to the backbrain. "
        "Equivalent to emitting a <delegate>...</delegate> span in text mode."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "Natural-language delegation objective, parameters, and constraints for the backbrain.",
            }
        },
        "required": ["content"],
    },
}


def normalize_tool_schema(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize an OpenAI function-tool or flat tool schema to {name, description, parameters}."""
    inner = raw["function"] if raw.get("type") == "function" and isinstance(raw.get("function"), Mapping) else raw
    return {
        "name": str(inner["name"]).strip(),
        "description": str(inner.get("description") or ""),
        "parameters": copy.deepcopy(dict(inner.get("parameters") or {"type": "object", "properties": {}})),
    }


def format_tools_json_block(tools: Sequence[Mapping[str, Any]]) -> str:
    if not tools:
        return "[]"
    lines = []
    for t in tools:
        norm = normalize_tool_schema(t)
        lines.append(json.dumps({"type": "function", "function": norm}, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines)


def format_active_tasks(
    active_tasks: Sequence[Mapping[str, Any]],
    *,
    empty_text: str = "No active background tasks.",
    item_template: str = "- [{task_ref}] {title}: {status}",
) -> str:
    if not active_tasks:
        return empty_text
    lines = []
    for idx, t in enumerate(active_tasks, 1):
        lines.append(
            item_template.format(
                task_ref=t["task_ref"],
                slot_index=t.get("slot_index", idx),
                title=t["title"],
                status=t["status"],
            )
        )
    return "\n".join(lines)


def format_question_body(event: Mapping[str, Any]) -> str:
    body = str(event.get("body") or "").strip()
    step = event.get("question_step")
    header = f"[Question {step}] " if step else ""
    opts = event.get("options") or []
    if not opts:
        return header + body
    lines = []
    for opt in opts:
        label = str(opt["label"]).strip()
        desc = str(opt.get("description") or "").strip()
        lines.append(f"- {label}: {desc}" if desc else f"- {label}")
    return f"{header}{body}\nOptions:\n" + "\n".join(lines)


@dataclass(frozen=True)
class HarnessProfile:
    id: str
    protocol: str
    backend_injection_paradigm: str
    frontbrain_work_prompt: str = ""
    coordination_harness_prompt: str = ""
    harness_tools: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    backend_injection_options: dict[str, Any] = field(default_factory=dict)
    turn_execution_mode: str = "single_shot"
    multi_task_mode: str = "multi_slot_addressed"
    payload_binding_mode: str = "explicit_argument_forwarding"
    business_tool_placement: str = "frontend"  # "frontend" | "backbrain" | "none"
    tool_injection_anchor: str = ""
    tool_schema_placeholder: str = DEFAULT_TOOL_PLACEHOLDER
    tool_injection_order: str = "harness_then_business"
    include_task_slate: bool = False
    task_slate_heading: str = "Active background tasks:"
    task_slate_empty_text: str = "No active background tasks."
    task_slate_item_template: str = "- [{task_ref}] {title}: {status}"
    judge_protocol_notes: str = ""

    @property
    def combined_base_prompt(self) -> str:
        work = self.frontbrain_work_prompt.strip()
        coord = self.coordination_harness_prompt.strip()
        return f"{work}\n\n{coord}" if (work and coord) else (work or coord)

    @property
    def harness_tool_names(self) -> frozenset[str]:
        return frozenset(t["name"] for t in self.harness_tools)

    def judge_descriptor(self) -> dict[str, Any]:
        prompt_preview = self.combined_base_prompt
        for ph in (self.tool_schema_placeholder, DEFAULT_TOOL_PLACEHOLDER, LEGACY_CN_TOOL_PLACEHOLDER):
            if ph:
                prompt_preview = prompt_preview.replace(ph, "{{DYNAMIC_TOOLS_JSON_SCHEMA}}")
        return {
            "harness_id": self.id,
            "protocol": self.protocol,
            "backend_injection_paradigm": self.backend_injection_paradigm,
            "turn_execution_mode": self.turn_execution_mode,
            "multi_task_mode": self.multi_task_mode,
            "payload_binding_mode": self.payload_binding_mode,
            "business_tool_placement": self.business_tool_placement,
            "supports_frontend_business_tools": self.business_tool_placement == "frontend",
            "frontbrain_prompt": prompt_preview,
            "coordination_harness_tools": list(self.harness_tools),
            "judge_protocol_notes": self.judge_protocol_notes,
        }


@dataclass(frozen=True)
class AssembledPrompt:
    harness_id: str
    system_prompt: str
    all_tools: list[dict[str, Any]]
    harness_tools: list[dict[str, Any]]
    business_tools: list[dict[str, Any]]
    backbrain_business_tools: list[dict[str, Any]]
    backbrain_domain_policy: str
    business_tool_placement: str

    def openai_tools(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": copy.deepcopy(t)} for t in self.all_tools]


def list_profiles(profiles_dir: Path | None = None) -> list[str]:
    pdir = profiles_dir or PROFILES_DIR
    return sorted(p.stem for p in pdir.glob("*.json"))


def load_profile(name_or_path: str | Path, profiles_dir: Path | None = None) -> HarnessProfile:
    p = Path(name_or_path)
    if not p.is_file():
        p = (profiles_dir or PROFILES_DIR) / f"{name_or_path}.json"
    if not p.is_file():
        raise FileNotFoundError(f"Harness profile not found: {name_or_path!r}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    tools = tuple(normalize_tool_schema(t) for t in (raw.get("harness_tools") or []))
    return HarnessProfile(
        id=str(raw["id"]),
        protocol=str(raw.get("protocol", "function_calls")),
        backend_injection_paradigm=str(raw["backend_injection_paradigm"]),
        frontbrain_work_prompt=str(raw.get("frontbrain_work_prompt", "")),
        coordination_harness_prompt=str(raw.get("coordination_harness_prompt", "")),
        harness_tools=tools,
        backend_injection_options=dict(raw.get("backend_injection_options") or {}),
        turn_execution_mode=str(raw.get("turn_execution_mode", "single_shot")),
        multi_task_mode=str(raw.get("multi_task_mode", "multi_slot_addressed")),
        payload_binding_mode=str(raw.get("payload_binding_mode", "explicit_argument_forwarding")),
        business_tool_placement=str(raw.get("business_tool_placement", "frontend")),
        tool_injection_anchor=str(raw.get("tool_injection_anchor", "")),
        tool_schema_placeholder=str(raw.get("tool_schema_placeholder", DEFAULT_TOOL_PLACEHOLDER)),
        tool_injection_order=str(raw.get("tool_injection_order", "harness_then_business")),
        include_task_slate=bool(raw.get("include_task_slate", False)),
        task_slate_heading=str(raw.get("task_slate_heading", "Active background tasks:")),
        task_slate_empty_text=str(raw.get("task_slate_empty_text", "No active background tasks.")),
        task_slate_item_template=str(raw.get("task_slate_item_template", "- [{task_ref}] {title}: {status}")),
        judge_protocol_notes=str(raw.get("judge_protocol_notes", "")),
    )


def assemble_prompt(
    harness: HarnessProfile,
    *,
    active_tasks: Sequence[Mapping[str, Any]] = (),
    business_tools: Sequence[Mapping[str, Any]] = (),
    domain_policy: str = "",
) -> AssembledPrompt:
    h_tools = [copy.deepcopy(t) for t in harness.harness_tools]
    b_tools = [normalize_tool_schema(t) for t in business_tools]

    if harness.business_tool_placement == "backbrain":
        fe_tools, be_tools = [], b_tools
    elif harness.business_tool_placement == "none":
        fe_tools, be_tools = [], []
    else:
        fe_tools, be_tools = b_tools, []

    all_tools = (
        [*fe_tools, *h_tools]
        if harness.tool_injection_order == "business_then_harness"
        else [*h_tools, *fe_tools]
    )

    extras: list[str] = []
    if fe_tools:
        extras.append(DEFAULT_BUSINESS_TOOL_GUIDANCE)
    clean_policy = domain_policy.strip()
    if harness.business_tool_placement == "backbrain":
        be_policy = clean_policy
    elif harness.business_tool_placement == "none":
        be_policy = ""
    else:
        be_policy = ""
        if clean_policy:
            extras.append(clean_policy)

    if harness.include_task_slate:
        slate = format_active_tasks(
            active_tasks,
            empty_text=harness.task_slate_empty_text,
            item_template=harness.task_slate_item_template,
        )
        heading = harness.task_slate_heading.strip()
        extras.append(f"{heading}\n{slate}" if heading else slate)

    prompt = harness.combined_base_prompt
    if extras:
        block = "\n\n".join(extras)
        if harness.tool_injection_anchor and harness.tool_injection_anchor in prompt:
            head, sep, tail = prompt.partition(harness.tool_injection_anchor)
            prompt = f"{head.rstrip()}\n\n{block}\n\n{sep}{tail}"
        else:
            prompt = f"{prompt.rstrip()}\n\n{block}".strip()

    tools_block = format_tools_json_block(all_tools)
    for ph in (harness.tool_schema_placeholder, DEFAULT_TOOL_PLACEHOLDER, LEGACY_CN_TOOL_PLACEHOLDER):
        if ph and ph in prompt:
            prompt = prompt.replace(ph, tools_block)

    return AssembledPrompt(
        harness_id=harness.id,
        system_prompt=prompt,
        all_tools=all_tools,
        harness_tools=h_tools,
        business_tools=fe_tools,
        backbrain_business_tools=be_tools,
        backbrain_domain_policy=be_policy,
        business_tool_placement=harness.business_tool_placement,
    )


def render_backend_event(
    event: Mapping[str, Any],
    harness: HarnessProfile,
    *,
    index: int = 0,
    multi_task: bool = False,
) -> list[dict[str, Any]]:
    """Render one canonical backend event into wire message(s) for `harness`."""
    p = harness.backend_injection_paradigm
    opts = harness.backend_injection_options
    kind = event["event_kind"]
    status_map = {
        "progress": "in_progress",
        "question": "awaiting_user_input",
        "result": "completed",
        "error": "failed",
    }
    body = format_question_body(event) if kind == "question" else str(event.get("body") or "").strip()

    if p == "async_tool_response":
        prefix_map = {
            "progress": str(opts.get("progress_prefix", "progress")),
            "question": str(opts.get("progress_prefix", "progress")),
            "result": str(opts.get("done_prefix", "result done")),
            "error": str(opts.get("failed_prefix", "result failed")),
        }
        if opts.get("include_task_header") or (multi_task and opts.get("include_task_header_on_multi_task", True)):
            body = f"[Task {event['task_ref']}: {event['task_title']}]\n{body}"
        return [{
            "role": "tool",
            "tool_call_id": f"async_{event['task_ref'].lower()}_{index}",
            "content": f"{prefix_map[kind]}\n{body}",
        }]

    if p == "xml_or_special_tag":
        tag = str(opts.get("tag_name", "backend"))
        if multi_task and opts.get("include_task_header_on_multi_task", True):
            body = f"[Task {event['task_ref']}: {event['task_title']} | {status_map[kind]}]\n{body}"
        return [{
            "role": str(opts.get("chat_role", "user")),
            "content": f"<{tag}>\n{body}\n</{tag}>",
        }]

    # developer_event_message (Gander / GPT-Live / standard control plane)
    style = str(opts.get("envelope_style", "neutral_backend_update"))
    if style == "gander_worker_delivery":
        topic_map = {"progress": "milestone", "question": "interaction", "result": "final", "error": "final"}
        topic = topic_map[kind]
        env: dict[str, Any] = {
            "type": "worker_delivery",
            "task_name": event["task_title"],
            "topic": topic,
            "content": body,
        }
        if topic == "final":
            env["status"] = "failed" if kind == "error" else "completed"
        elif topic == "interaction":
            env["interaction"] = {"kind": "choice", "choices": [str(o["label"]) for o in (event.get("options") or [])]}
    else:
        env = {
            "event_type": "backend_update",
            "task_ref": event["task_ref"],
            "task_title": event["task_title"],
            "kind": kind,
            "status": status_map[kind],
            "message": body,
        }
    return [{
        "role": str(opts.get("chat_role", "developer")),
        "content": json.dumps(env, ensure_ascii=False),
    }]


def load_sample(sample_dir: str | Path) -> dict[str, Any]:
    """Load a WavAgentBench sample folder (`history.json`, `tools.json`, optional `checklist.json`)."""
    sdir = Path(sample_dir).resolve()
    history = json.loads((sdir / "history.json").read_text(encoding="utf-8"))
    tools_data = json.loads((sdir / "tools.json").read_text(encoding="utf-8")) if (sdir / "tools.json").is_file() else {}
    checklist = json.loads((sdir / "checklist.json").read_text(encoding="utf-8")) if (sdir / "checklist.json").is_file() else {}
    return {
        "sample_id": history.get("sample_id") or sdir.name,
        "sample_dir": sdir,
        "track": history.get("track", ""),
        "split": history.get("split", ""),
        "active_tasks": history.get("active_tasks") or [],
        "history": history.get("history") or [],
        "current_input": history.get("current_input") or {},
        "business_tools": tools_data.get("business_tools") or [],
        "domain_policy": str(tools_data.get("domain_policy") or ""),
        "checklist": checklist,
        "metadata": history.get("metadata") or {},
    }


def _resolve_local_audio(sample_dir: Path, audio_rel: str | None) -> str | None:
    if not audio_rel:
        return None
    p = (sample_dir / audio_rel).resolve()
    return str(p) if p.is_file() else None


def embed_sample_chat(sample_dir: str | Path, harness: HarnessProfile) -> dict[str, Any]:
    """Static Chat-Completions embedding for text or multimodal models."""
    sample = load_sample(sample_dir)
    sdir: Path = sample["sample_dir"]
    asm = assemble_prompt(
        harness,
        active_tasks=sample["active_tasks"],
        business_tools=sample["business_tools"],
        domain_policy=sample["domain_policy"],
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": asm.system_prompt}]
    audio_map: dict[int, str] = {}
    multi = len(sample["active_tasks"]) >= 2 or sample["track"].startswith("multi")
    b_idx = 0

    for ev in sample["history"]:
        t = ev["type"]
        if t == "user":
            idx = len(messages)
            messages.append({"role": "user", "content": ev["text"]})
            wav = _resolve_local_audio(sdir, ev.get("audio"))
            if wav:
                audio_map[idx] = wav
        elif t == "assistant":
            messages.append({"role": "assistant", "content": ev["text"]})
        elif t == "backend":
            b_idx += 1
            messages.extend(render_backend_event(ev, harness, index=b_idx, multi_task=multi))

    cur = sample["current_input"]
    if cur.get("trigger_type") == "user":
        ev = cur["event"]
        idx = len(messages)
        messages.append({"role": "user", "content": ev["text"]})
        wav = _resolve_local_audio(sdir, ev.get("audio"))
        if wav:
            audio_map[idx] = wav
    elif cur.get("trigger_type") == "backend":
        for ev in cur.get("events") or []:
            b_idx += 1
            messages.extend(render_backend_event(ev, harness, index=b_idx, multi_task=multi))

    return {
        "sample_id": sample["sample_id"],
        "harness_id": harness.id,
        "business_tool_placement": harness.business_tool_placement,
        "messages": messages,
        "tools": asm.openai_tools(),
        "audio_by_message_index": audio_map,
        "backbrain_business_tools": asm.backbrain_business_tools,
        "backbrain_domain_policy": asm.backbrain_domain_policy,
    }


def embed_sample_realtime(
    sample_dir: str | Path,
    harness: HarnessProfile,
    *,
    wrap_xml_delegate_as_tool: bool = True,
) -> dict[str, Any]:
    """Static Realtime WebSocket embedding (GPT-Realtime / Qwen-Omni-Realtime / Gemini Live)."""
    chat_pay = embed_sample_chat(sample_dir, harness)
    instructions = chat_pay["messages"][0]["content"]
    rt_tools = [
        {
            "type": "function",
            "name": t["function"]["name"],
            "description": t["function"].get("description", ""),
            "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}),
        }
        for t in chat_pay["tools"]
    ]
    if wrap_xml_delegate_as_tool and harness.backend_injection_paradigm == "xml_or_special_tag" and not harness.harness_tools:
        rt_tools = [dict(REALTIME_XML_DELEGATE_TOOL), *rt_tools]

    audio_map = chat_pay["audio_by_message_index"]
    items: list[dict[str, Any]] = []
    for idx, msg in enumerate(chat_pay["messages"][1:], start=1):
        role = msg["role"]
        if role == "user":
            if idx in audio_map:
                items.append({"type": "message", "role": "user", "content": [{"type": "input_audio", "wav_path": audio_map[idx], "transcript": msg["content"]}]})
            else:
                items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": msg["content"]}]})
        elif role == "assistant":
            items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": msg["content"]}]})
        else:
            items.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": str(msg["content"])}]})

    return {
        "sample_id": chat_pay["sample_id"],
        "harness_id": harness.id,
        "instructions": instructions,
        "tools": rt_tools,
        "conversation_items": items,
        "backbrain_business_tools": chat_pay["backbrain_business_tools"],
        "backbrain_domain_policy": chat_pay["backbrain_domain_policy"],
    }


def embed_sample_gpt_live(sample_dir: str | Path, harness: HarnessProfile, *, model: str = "gpt-live-1") -> dict[str, Any]:
    """Static GPT-Live Native Live WebSocket embedding (`delegation: {'type': 'client'}`)."""
    sample = load_sample(sample_dir)
    sdir: Path = sample["sample_dir"]
    asm = assemble_prompt(
        harness,
        active_tasks=sample["active_tasks"],
        business_tools=sample["business_tools"],
        domain_policy=sample["domain_policy"],
    )
    multi = len(sample["active_tasks"]) >= 2 or sample["track"].startswith("multi")
    hist_lines: list[str] = []
    b_idx = 0
    for ev in sample["history"]:
        t = ev["type"]
        if t == "user":
            hist_lines.append(f"User: {ev['text']}")
        elif t == "assistant":
            hist_lines.append(f"Assistant: {ev['text']}")
        elif t == "backend":
            b_idx += 1
            for rec in render_backend_event(ev, harness, index=b_idx, multi_task=multi):
                hist_lines.append(f"Backend Update: {rec['content']}")

    cur = sample["current_input"]
    cur_wav = None
    cur_text = ""
    cur_backend: list[str] = []
    if cur.get("trigger_type") == "user":
        cur_text = str(cur["event"].get("text") or "")
        cur_wav = _resolve_local_audio(sdir, cur["event"].get("audio"))
    elif cur.get("trigger_type") == "backend":
        for ev in cur.get("events") or []:
            b_idx += 1
            for rec in render_backend_event(ev, harness, index=b_idx, multi_task=multi):
                cur_backend.append(str(rec["content"]))

    sections = [s for s in [asm.system_prompt.strip()] if s]
    if hist_lines:
        sections.append("Conversation History So Far:\n" + "\n".join(hist_lines))
    if cur_backend:
        sections.append("New Backend Client Update Just Received:\n" + "\n".join(cur_backend))

    return {
        "sample_id": sample["sample_id"],
        "harness_id": harness.id,
        "trigger_type": cur.get("trigger_type", "user"),
        "session_start": {
            "type": "session.start",
            "session": {
                "model": model,
                "instructions": "\n\n".join(sections),
                "delegation": {"type": "client"},
            },
        },
        "current_audio_wav": cur_wav,
        "current_transcript": cur_text,
        "current_backend_texts": cur_backend,
    }

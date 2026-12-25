"""Token-Efficient V1 Full Agentic User Simulator for WavAgentBench E2E.

Unifies the paper's Section 4 Agentic User Simulator (`fast_simulator.py` + `literal_notes.py`
+ restricted read-only container observer + conditional node state machine + colloquial spoken
prompt + deterministic/bounded verification) into a clean, stateless, token-efficient adapter
that plugs directly into `E2ESandbox` and all WavAgentBench E2E runners.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shlex
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Literal catalog extraction (aligned with runtime/literal_notes.py)
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://[^\s'\"<>)\]]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_SHA_RE = re.compile(r"\b[0-9a-f]{40}\b")
_DEEP_PATH_RE = re.compile(r"(?:(?:/[\w.@+-]+){2,}|(?:[\w.-]+/){2,}[\w.+-]+)")
_MONEY_RE = re.compile(r"\$\d[\d,]*(?:\.\d{1,2})?\b")
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z| UTC)?)?\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+\d{1,3}[- ]?)?\(?\d{3}\)?[- .]\d{3}[- .]\d{4}(?!\d)")
_FILENAME_RE = re.compile(r"\b[\w-]+\.(?:py|js|ts|tsx|jsx|json|yaml|yml|toml|md|txt|csv|xlsx|docx|pdf|sh|c|cpp|h|go|rs|java|sql|cfg|ini|env)\b")

_BLOCKED_OBS_PATTERNS = (
    "native_acceptance",
    "test_patch",
    "gold_patch",
    "rules.json",
    "script.json",
    "persona.evaluator_only",
    "/etc/shadow",
)

_LEAK_RE = re.compile(r"\b(?:n_initial|n_cancel|n_clarify|n_modify|n_query|f_[a-z0-9_]+|r_[a-z0-9_]+|PERS-[a-z0-9]+)\b")
_RAW_NOTE_PATH_RE = re.compile(r"/notes/note\d+\.txt", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Compact, Colloquial Spoken System Prompt (anti-script-reading, token-lean)
# ---------------------------------------------------------------------------
AGENTIC_USER_SIM_SYSTEM_PROMPT = """You are a real human talking aloud to a voice assistant while working together on a task.

STYLE (CRITICAL — NEVER SOUND LIKE A SCRIPT):
- Speak in natural, casual spoken English (1–3 short sentences, ~12–55 words total). Use everyday contractions ("I'm", "can't", "let's", "that's") and natural human reactions ("Got it", "Wait, actually...", "Quick check—", "Sounds good").
- NEVER read bullet points, numbered lists, markdown, code blocks, or robotic paraphrases of the goal.
- NEVER recite long file paths, commit SHAs, URLs, emails, UUIDs, or exact multi-digit numbers aloud—stage them with `stage_literal_notes` and say "in note1" / "check note2" naturally.
- NEVER mention internal IDs, agenda/node names, or that you are a simulator.

AGENTIC TOOLS (use ONLY when genuinely helpful; skip on simple turns to stay fast):
1. `observe_environment`: Read-only peek into the live workspace (e.g., check if a file exists, inspect `git status` or `ls`, or check an artifact before commenting/verifying). Strictly read-only.
2. `stage_literal_notes`: Stage exact literals from `literal_catalog` (by `L1`, `L2`, ...) into `/notes/noteN.txt` inside the live container BEFORE speaking, then refer to the returned `spoken_reference` (e.g. "in note1") in speech. Never invent L IDs or put whole instructions in notes.

STATE RULES:
- Advance ONLY the currently eligible `candidate_nodes` using `allowed_facts`. Never disclose `forbidden_facts` or future locked requirements.
- If the assistant asked you a direct question, answer it directly from `allowed_facts` (or say you're not sure if unknown—never fabricate).
- Output STRICT JSON only (no markdown fences):
{"action": "speak"|"wait"|"end", "node_id": "<active node id or ''>", "utterance": "<what you say aloud>", "trigger_kind": "USER"|"CHITCHAT", "covered_node": true|false, "done": true|false}"""

AGENTIC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "observe_environment",
            "description": "Read-only inspection of the live task container workspace (ls, read_file, git_status, git_diff_stat, find_files). Strictly read-only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["ls", "read_file", "git_status", "git_diff_stat", "find_files"],
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative or absolute workspace path (optional for git_status/git_diff_stat).",
                    },
                },
                "required": ["kind"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stage_literal_notes",
            "description": "Write exact allowed literals from literal_catalog (L1, L2, ...) into /notes/noteN.txt inside the live container and return spoken_reference (e.g. 'note1').",
            "parameters": {
                "type": "object",
                "properties": {
                    "literal_refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 16,
                    }
                },
                "required": ["literal_refs"],
            },
        },
    },
]


def _extract_literals(texts: Sequence[str]) -> list[tuple[str, str]]:
    """Deterministically extract awkward-to-speak exact literals from allowed fact texts."""
    seen: set[str] = set()
    items: list[tuple[str, str]] = []
    extractors = (
        ("url", _URL_RE),
        ("email", _EMAIL_RE),
        ("uuid", _UUID_RE),
        ("sha", _SHA_RE),
        ("path", _DEEP_PATH_RE),
        ("money", _MONEY_RE),
        ("datetime", _DATE_RE),
        ("phone", _PHONE_RE),
        ("filename", _FILENAME_RE),
    )
    for txt in texts:
        if not txt:
            continue
        for kind, pat in extractors:
            for m in pat.finditer(txt):
                val = m.group(0).strip(".,;:'\"()[]{}")
                if not val or val in seen or len(val) < 4:
                    continue
                # Skip tiny repo-only pairs like a/b unless 2+ slashes
                if kind == "path" and val.count("/") < 2:
                    continue
                seen.add(val)
                items.append((kind, val))
                if len(items) >= 24:
                    return items
    return items


def _compact_persona(persona: Any) -> str:
    if isinstance(persona, str):
        return persona[:220]
    if not isinstance(persona, Mapping):
        return "Busy, direct, conversational user."
    parts = []
    for k in ("title", "spoken_style", "communication_style", "tone", "reporting_preference", "background"):
        v = persona.get(k)
        if v:
            s = str(v).strip()
            if s:
                parts.append(f"{k}: {s[:110]}")
        if len(parts) >= 3:
            break
    return " | ".join(parts) or "Direct, natural spoken user."


def _parse_json_relaxed(raw: str) -> dict[str, Any]:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
        txt = re.sub(r"\n?```$", "", txt).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {"action": "speak", "utterance": txt, "trigger_kind": "USER", "covered_node": False, "done": False}


class AgenticUserSimulator:
    """Stateless, token-efficient V1 Agentic User Simulator bound to an `E2ESandbox`."""

    def __init__(
        self,
        sample_dir: str | Path,
        *,
        sandbox: Any | None = None,
        api_key: str,
        api_url: str | None = None,
        model: str | None = None,
        workspace_root: str = "/workspace",
        max_dialogue_window: int = 6,
    ) -> None:
        self.sample_dir = Path(sample_dir).resolve()
        self.sandbox = sandbox
        self.api_key = api_key
        self.api_url = (
            api_url
            or os.environ.get("SIMULATOR_API_URL")
            or os.environ.get("OPENAI_BASE_URL", "https://api.example.com/v1").rstrip("/")
            + "/chat/completions"
        )
        if not self.api_url.endswith("/chat/completions"):
            self.api_url = self.api_url.rstrip("/") + "/chat/completions"
        self.model = model or os.environ.get("USERSIM_MODEL") or "qwen3.8-max"
        self.workspace_root = workspace_root
        self.max_dialogue_window = max_dialogue_window

        script_path = self.sample_dir / "script.json"
        if not script_path.is_file():
            script_path = self.sample_dir / "script.simulator.json"
        self.script: dict[str, Any] = json.loads(script_path.read_text(encoding="utf-8")) if script_path.is_file() else {}
        orig_path = self.sample_dir / "original_source.json"
        if not orig_path.is_file():
            orig_path = self.sample_dir / "original_task.json"
        self.orig_src: dict[str, Any] = json.loads(orig_path.read_text(encoding="utf-8")) if orig_path.is_file() else {}

        self.persona_brief = _compact_persona(self.script.get("persona"))
        self.facts_map: dict[str, str] = self._extract_facts_map()
        self.agenda: list[dict[str, Any]] = self._normalize_agenda()
        self.primary_interaction = self.script.get("primary_interaction") or {}

        # Host-managed state machine
        self.covered_nodes: list[str] = []
        self.opened_notes: list[dict[str, Any]] = []  # [{"path": "/notes/note1.txt", "spoken_reference": "note1", "values": [...]}]
        self.observation_log: list[dict[str, Any]] = []
        self.turn_count: int = 0
        self.tokens = {"prompt": 0, "completion": 0, "total": 0, "llm_calls": 0}
        self.verifier_repairs: int = 0

    def _extract_facts_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        uf = self.script.get("user_facts")
        if isinstance(uf, Mapping):
            facts = uf.get("facts") if isinstance(uf.get("facts"), Mapping) else uf
            for k, v in facts.items():
                if isinstance(v, Mapping):
                    txt = str(v.get("text") or v.get("content") or v.get("value") or "").strip()
                else:
                    txt = str(v or "").strip()
                if txt:
                    out[str(k)] = txt
        elif isinstance(uf, list):
            for idx, item in enumerate(uf):
                if isinstance(item, Mapping):
                    k = str(item.get("id") or f"fact_{idx}")
                    txt = str(item.get("text") or item.get("content") or "").strip()
                    if txt:
                        out[k] = txt
                elif isinstance(item, str) and item.strip():
                    out[f"fact_{idx}"] = item.strip()
        return out

    def _normalize_agenda(self) -> list[dict[str, Any]]:
        raw = self.script.get("agenda") or self.script.get("nodes") or []
        nodes: list[dict[str, Any]] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, Mapping):
                continue
            nid = str(item.get("id") or f"node_{idx}")
            prereqs = item.get("depends_on") or item.get("prerequisites") or item.get("requires_nodes") or []
            if isinstance(prereqs, str):
                prereqs = [prereqs]
            allowed = item.get("allowed_facts") or item.get("disclose_facts") or item.get("fact_ids") or []
            forbidden = item.get("forbidden_facts") or item.get("do_not_disclose") or []
            nodes.append({
                "id": nid,
                "kind": str(item.get("kind") or "content"),
                "required": bool(item.get("required", True)),
                "objective": str(item.get("objective") or item.get("description") or "").strip(),
                "trigger_condition": str(item.get("trigger_condition") or item.get("when") or "").strip(),
                "prereqs": [str(x) for x in prereqs],
                "allowed_fact_ids": [str(x) for x in allowed] if isinstance(allowed, list) else [],
                "forbidden_fact_ids": [str(x) for x in forbidden] if isinstance(forbidden, list) else [],
            })
        return nodes

    def _eligible_candidates(self) -> list[dict[str, Any]]:
        """Return ONLY currently unlocked candidate nodes (strict privacy firewall)."""
        covered = set(self.covered_nodes)
        req_elig: list[dict[str, Any]] = []
        opt_elig: list[dict[str, Any]] = []
        for node in self.agenda:
            if node["id"] in covered:
                continue
            if all(p in covered for p in node["prereqs"]):
                (req_elig if node["required"] else opt_elig).append(node)
        # Keep packet ultra-compact: expose top 1-2 eligible nodes only
        return (req_elig[:2] if req_elig else opt_elig[:1])

    def _allowed_and_forbidden_facts(self, candidates: list[dict[str, Any]]) -> tuple[dict[str, str], list[str]]:
        allowed_ids: list[str] = []
        forbidden_ids: set[str] = set()
        for c in candidates:
            allowed_ids.extend(c["allowed_fact_ids"])
            forbidden_ids.update(c["forbidden_fact_ids"])
        # Also keep already-covered nodes' allowed facts available for follow-up answers
        covered = set(self.covered_nodes)
        for n in self.agenda:
            if n["id"] in covered:
                allowed_ids.extend(n["allowed_fact_ids"])
        # If script didn't specify explicit fact_ids on turn 0, allow first 3 non-forbidden facts
        if not allowed_ids and self.facts_map:
            allowed_ids = [k for k in self.facts_map if k not in forbidden_ids][:4]
        allowed: dict[str, str] = {}
        for fid in allowed_ids:
            if fid in self.facts_map and fid not in forbidden_ids:
                allowed[fid] = self.facts_map[fid]
        forbidden_hints = [self.facts_map[f][:80] for f in sorted(forbidden_ids) if f in self.facts_map][:4]
        return allowed, forbidden_hints

    # ------------------------------------------------------------------
    # Real Agentic Tool 1: Restricted Read-Only Environment Observer
    # ------------------------------------------------------------------
    def _exec_observe(self, kind: str, path: str = "") -> dict[str, Any]:
        if self.sandbox is None or not getattr(self.sandbox, "container_id", None):
            return {"ok": False, "error": "No live container attached."}
        raw_path = (path or "").strip()
        lower_p = raw_path.lower()
        if any(bad in lower_p for bad in _BLOCKED_OBS_PATTERNS) or ".." in raw_path:
            return {"ok": False, "error": "Access denied: restricted path."}

        _spec = getattr(self.sandbox, "task_spec", None) or getattr(self.sandbox, "env_decl", None) or {}
        ws = str(_spec.get("workspace") or getattr(self.sandbox, "workspace", None) or self.workspace_root or "/workspace")
        target = raw_path if raw_path.startswith("/") else (f"{ws.rstrip('/')}/{raw_path}" if raw_path else ws)
        q_ws = shlex.quote(ws)
        q_target = shlex.quote(target)

        if kind == "ls":
            cmd = f"ls -la {q_target} 2>&1 | head -n 30"
        elif kind == "read_file":
            cmd = f"head -n 45 {q_target} 2>&1 | cut -c 1-200"
        elif kind == "git_status":
            cmd = f"cd {q_ws} && git status --short 2>&1 | head -n 30"
        elif kind == "git_diff_stat":
            cmd = f"cd {q_ws} && git diff --stat 2>&1 | head -n 30"
        elif kind == "find_files":
            cmd = f"find {q_target} -maxdepth 3 -not -path '*/.*' 2>&1 | head -n 35"
        else:
            return {"ok": False, "error": f"Unsupported observe kind: {kind}"}

        try:
            res = self.sandbox.backend.exec(self.sandbox.container_id, ["bash", "-lc", cmd], timeout=20)
            out = (res.stdout or res.stderr or "").strip()
            if len(out) > 650:
                out = out[:650] + "\n...[truncated]"
            rec = {"kind": kind, "path": target, "ok": bool(res.ok), "output": out}
        except Exception as exc:
            rec = {"kind": kind, "path": target, "ok": False, "output": f"{type(exc).__name__}: {exc}"}
        self.observation_log.append(rec)
        return rec

    # ------------------------------------------------------------------
    # Real Agentic Tool 2: Shared Literal Note Writer (/notes/noteN.txt)
    # ------------------------------------------------------------------
    def _exec_stage_literal_notes(
        self,
        literal_refs: Sequence[str],
        catalog: dict[str, dict[str, str]],
    ) -> dict[str, Any]:
        values: list[str] = []
        invalid: list[str] = []
        for ref in literal_refs:
            r = str(ref).strip()
            if r in catalog:
                val = catalog[r]["value"]
                if val not in values:
                    values.append(val)
            else:
                invalid.append(r)
        if not values:
            return {"ok": False, "error": f"No valid L references from current literal_catalog (invalid={invalid})."}

        # Reuse identical previously opened note if exact match
        for existing in self.opened_notes:
            if existing["values"] == values:
                return {
                    "ok": True,
                    "reused": True,
                    "path": existing["path"],
                    "spoken_reference": existing["spoken_reference"],
                    "lines": values,
                }

        idx = len(self.opened_notes) + 1
        note_path = f"/notes/note{idx}.txt"
        spoken_ref = f"note{idx}"
        content = "\n".join(values) + "\n"
        written_live = False
        if self.sandbox is not None and getattr(self.sandbox, "container_id", None):
            b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
            cmd = f"mkdir -p /notes && printf %s {shlex.quote(b64)} | base64 -d > {shlex.quote(note_path)}"
            res = self.sandbox.backend.exec(self.sandbox.container_id, ["bash", "-lc", cmd], timeout=20)
            written_live = bool(res.ok)

        entry = {
            "path": note_path,
            "spoken_reference": spoken_ref,
            "values": values,
            "written_live": written_live,
            "turn": self.turn_count,
        }
        self.opened_notes.append(entry)
        return {
            "ok": True,
            "reused": False,
            "path": note_path,
            "spoken_reference": spoken_ref,
            "written_live": written_live,
            "lines": values,
        }

    # ------------------------------------------------------------------
    # LLM call helper (token-lean, OpenAI-compatible)
    # ------------------------------------------------------------------
    def _llm_call(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int = 320,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": max_tokens,
            "enable_thinking": False,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        elif json_mode:
            body["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        usage = data.get("usage") or {}
        self.tokens["prompt"] += int(usage.get("prompt_tokens") or 0)
        self.tokens["completion"] += int(usage.get("completion_tokens") or 0)
        self.tokens["total"] += int(usage.get("total_tokens") or 0)
        self.tokens["llm_calls"] += 1
        return data["choices"][0]["message"]

    # ------------------------------------------------------------------
    # Fast deterministic verification gate (0 tokens on clean utterances)
    # ------------------------------------------------------------------
    @staticmethod
    def _check_utterance(utterance: str, staged_refs: list[str], opened_refs: set[str] | None = None) -> list[str]:
        issues: list[str] = []
        u = utterance.strip()
        if not u:
            issues.append("Empty utterance.")
            return issues
        if _LEAK_RE.search(u):
            issues.append("Leaked internal node/fact/persona ID.")
        if _RAW_NOTE_PATH_RE.search(u):
            issues.append("Spoke raw '/notes/noteN.txt' path aloud instead of 'noteN'.")
        if "```" in u or re.search(r"(?m)^\s*[-*•]\s+", u):
            issues.append("Contains markdown/bullet formatting instead of natural speech.")
        if len(u.split()) > 110:
            issues.append("Too long for natural spoken turn (>110 words).")
        for ref in staged_refs:
            if ref.lower() not in u.lower():
                issues.append(f"Staged {ref} was not referenced in spoken utterance.")
        known = {r.lower() for r in (opened_refs or set())} | {r.lower() for r in staged_refs}
        for m in re.finditer(r"\b(note[1-9]\d*)\b", u, re.IGNORECASE):
            if m.group(1).lower() not in known:
                issues.append(f"Referenced un-staged '{m.group(1)}'; only mention notes returned by stage_literal_notes.")
        return issues

    # ------------------------------------------------------------------
    # Main turn entry point (drop-in replacement for lightweight sim)
    # ------------------------------------------------------------------
    def step(
        self,
        public_dialogue: Sequence[Mapping[str, Any]],
        *,
        active_tasks: Sequence[Mapping[str, Any]] | None = None,
        allow_observe: bool = True,
    ) -> dict[str, Any]:
        candidates = self._eligible_candidates()
        allowed_facts, forbidden_hints = self._allowed_and_forbidden_facts(candidates)
        raw_literals = _extract_literals(list(allowed_facts.values()))
        literal_catalog = {
            f"L{i+1}": {"kind": kind, "value": val}
            for i, (kind, val) in enumerate(raw_literals)
        }

        # Compact sliding dialogue window (prevents O(T^2) token growth!)
        recent_dialogue = [
            {"role": m.get("role", "user"), "text": str(m.get("text") or m.get("content") or "")[:360]}
            for m in public_dialogue[-self.max_dialogue_window :]
        ]

        turn_payload: dict[str, Any] = {
            "turn": self.turn_count,
            "persona": self.persona_brief,
            "candidate_nodes": [
                {
                    "id": c["id"],
                    "required": c["required"],
                    "objective": c["objective"][:240],
                    "when": c["trigger_condition"][:140],
                }
                for c in candidates
            ],
            "allowed_facts": {k: v[:280] for k, v in allowed_facts.items()},
            "recent_dialogue": recent_dialogue,
        }
        if forbidden_hints:
            turn_payload["forbidden_hints"] = forbidden_hints
        if literal_catalog:
            turn_payload["literal_catalog"] = literal_catalog
        if self.opened_notes:
            turn_payload["already_opened_notes"] = [
                {"spoken_reference": n["spoken_reference"], "lines": n["values"]}
                for n in self.opened_notes
            ]
        if active_tasks:
            turn_payload["active_tasks"] = list(active_tasks)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENTIC_USER_SIM_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(turn_payload, ensure_ascii=False)},
        ]

        # Offer only currently relevant tools to save schema tokens
        active_tools: list[dict[str, Any]] = []
        if allow_observe and self.sandbox is not None and self.turn_count >= 1:
            active_tools.append(AGENTIC_TOOLS[0])
        if literal_catalog:
            active_tools.append(AGENTIC_TOOLS[1])

        turn_obs: list[dict[str, Any]] = []
        turn_notes: list[dict[str, Any]] = []
        final_content = ""

        # Bounded agentic tool loop (at most 2 tool rounds; 1 LLM call when no tools needed)
        for _round in range(3):
            use_tools = active_tools if _round < 2 else None
            msg = self._llm_call(
                messages,
                tools=use_tools,
                json_mode=(not use_tools),
                max_tokens=320,
            )
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                final_content = str(msg.get("content") or "").strip()
                break

            messages.append(msg)
            for tc in tcalls[:2]:
                fn = (tc.get("function") or {})
                name = str(fn.get("name") or "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                if name == "observe_environment":
                    result = self._exec_observe(str(args.get("kind") or "ls"), str(args.get("path") or ""))
                    turn_obs.append(result)
                elif name == "stage_literal_notes":
                    result = self._exec_stage_literal_notes(args.get("literal_refs") or [], literal_catalog)
                    if result.get("ok"):
                        turn_notes.append(result)
                else:
                    result = {"ok": False, "error": f"Unknown tool {name}"}
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or "call_0"),
                    "content": json.dumps(result, ensure_ascii=False),
                })

        obj = _parse_json_relaxed(final_content)
        action = str(obj.get("action") or "speak").lower()
        if action not in ("speak", "wait", "end"):
            action = "speak"
        utterance = str(obj.get("utterance") or "").strip()
        trigger_kind = str(obj.get("trigger_kind") or "USER").upper()
        if trigger_kind not in ("USER", "CHITCHAT"):
            trigger_kind = "USER"

        # Fast deterministic verification gate + bounded 1-shot repair only if needed
        staged_refs = [n["spoken_reference"] for n in turn_notes if n.get("spoken_reference")]
        opened_refs = {n["spoken_reference"] for n in self.opened_notes if n.get("spoken_reference")}
        if action == "speak":
            issues = self._check_utterance(utterance, staged_refs, opened_refs)
            if issues:
                self.verifier_repairs += 1
                repair_msg = self._llm_call(
                    [
                        {"role": "system", "content": AGENTIC_USER_SIM_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps({
                                "draft_utterance": utterance,
                                "issues_to_fix": issues,
                                "staged_notes": staged_refs,
                                "instruction": "Rewrite into 1-3 natural casual spoken sentences fixing all issues. Return strict JSON only.",
                            }, ensure_ascii=False),
                        },
                    ],
                    json_mode=True,
                    max_tokens=220,
                )
                fixed = _parse_json_relaxed(str(repair_msg.get("content") or ""))
                if str(fixed.get("utterance") or "").strip():
                    utterance = str(fixed["utterance"]).strip()

        # Advance conditional node coverage
        active_nid = str(obj.get("node_id") or (candidates[0]["id"] if candidates else "")).strip()
        if action == "speak" and active_nid and (bool(obj.get("covered_node", True)) or self.turn_count == 0):
            if active_nid not in self.covered_nodes:
                self.covered_nodes.append(active_nid)

        done = bool(obj.get("done", False)) or action == "end"
        # Do not end before all required nodes are covered unless max turns reached
        remaining_req = [n["id"] for n in self.agenda if n["required"] and n["id"] not in self.covered_nodes]
        if done and remaining_req and self.turn_count < len(self.agenda) + 2:
            done = False

        self.turn_count += 1
        return {
            "action": action,
            "node_id": active_nid,
            "utterance": utterance,
            "trigger_kind": trigger_kind,
            "done": done,
            "observations": turn_obs,
            "staged_notes": turn_notes,
            "remaining_required_nodes": remaining_req,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "simulator_version": "v1-agentic-token-lean",
            "model": self.model,
            "turns": self.turn_count,
            "tokens": dict(self.tokens),
            "avg_prompt_tokens_per_call": round(self.tokens["prompt"] / max(1, self.tokens["llm_calls"]), 1),
            "observations_count": len(self.observation_log),
            "observations": self.observation_log,
            "notes_written_count": len(self.opened_notes),
            "notes_written": self.opened_notes,
            "covered_nodes": list(self.covered_nodes),
            "verifier_repairs": self.verifier_repairs,
        }

"""Persist causal inputs and replay only verified completed actor requests before a fork."""

import asyncio
import base64
import json
import os
import re
from pathlib import Path

from .contracts import canonical_hash
from .io import read
from .runtime import atomic


REQUEST_HASH_VERSION = 5
_CODEX_OUTPUT_ID = re.compile(r"fco_[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_CODEX_EXEC_HEADER = re.compile(
    r"^(?:Chunk ID: [0-9a-f]+\n)?"
    r"Wall time: [0-9]+(?:\.[0-9]+)? seconds\n"
    r"(?=(?:Process exited with code -?[0-9]+|Process running with session ID [0-9]+)\n)"
)
_CODEX_RUNNING_SESSION = re.compile(r"^(Process running with session ID )[0-9]+(\n)", re.MULTILINE)
_LS_LONG_LINE = re.compile(
    r"^("
    r"[dlcbps-][rwxstST-]{9}[+@.]?"
    r"\s+\d+"
    r"\s+\S+\s+\S+"
    r"\s+(?:\d+(?:\.\d+)?[KMGTPEZY]?|\d+,\s*\d+)"
    r"\s+)"
    r"(?:"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+(?:\d{2}:\d{2}|\d{4})"
    r"|"
    r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2}(?:\.\d+)?(?:\s+[+-]\d{4})?)?"
    r")"
    r"(\s+\S.*)$",
    re.MULTILINE,
)
_CODEX_ENV_CONTEXT = re.compile(r"^\s*<environment_context>[\s\S]*</environment_context>\s*$")
_CODEX_CURRENT_DATE = re.compile(r"(<current_date>)[0-9]{4}-[0-9]{2}-[0-9]{2}(</current_date>)")
_SHARE_ID = re.compile(r"^share_[0-9a-f]{32}$")
_SHARE_ID_FIELD = re.compile(r'("share_id"\s*:\s*")share_[0-9a-f]{32}(")')


def _normalize_codex_exec_output(output, *, normalize_ls_mtimes=False):
    if not isinstance(output, str):
        return output
    match = _CODEX_EXEC_HEADER.match(output)
    if not match:
        return output
    # Codex unified-exec prepends per-invocation Chunk ID, Wall time, and live
    # session ID headers before the command exit code and stdout/stderr body.
    rest = output[match.end():]
    rest = _CODEX_RUNNING_SESSION.sub(r"\1<session>\2", rest, count=1)
    if normalize_ls_mtimes:
        # Container boot touches directory/git mtimes in `ls -l` output; keep
        # permissions, ownership, byte size, filename, and ordering verbatim.
        rest = _LS_LONG_LINE.sub(r"\1<mtime>\2", rest)
    return "Chunk ID: <normalized>\nWall time: <normalized>\n" + rest


def _normalize_share_output(output):
    if not isinstance(output, str) or '"share_id"' not in output:
        return output
    try:
        parsed = json.loads(output)
    except ValueError:
        return output
    if isinstance(parsed, dict) and isinstance(parsed.get("share_id"), str) and _SHARE_ID.fullmatch(parsed["share_id"]):
        return _SHARE_ID_FIELD.sub(r"\1share_<normalized>\2", output)
    return output


def _normalize_codex_env_text(text):
    if not isinstance(text, str) or "<current_date>" not in text or not _CODEX_ENV_CONTEXT.fullmatch(text):
        return text
    return _CODEX_CURRENT_DATE.sub(r"\1<normalized>\2", text)


def _normalize_codex_environment_context(item):
    if item.get("type") != "message" or item.get("role") != "user":
        return item
    content = item.get("content")
    if isinstance(content, str):
        updated = _normalize_codex_env_text(content)
        return {**item, "content": updated} if updated != content else item
    if isinstance(content, list):
        changed = False
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                updated = _normalize_codex_env_text(part["text"])
                if updated != part["text"]:
                    part = {**part, "text": updated}
                    changed = True
            parts.append(part)
        return {**item, "content": parts} if changed else item
    return item


def inference_request(body, *, version=REQUEST_HASH_VERSION):
    """Compare semantic MaaS inputs while preserving all model-generated call IDs."""
    if type(version) is not int or version not in (1, 2, 3, 4, REQUEST_HASH_VERSION):
        raise ValueError("Unknown actor request hash version")
    value = {k: v for k, v in body.items() if k not in ("client_metadata", "prompt_cache_key")}
    if not isinstance(value.get("input"), list):
        return value
    items = []
    pending = set()
    for item in value["input"]:
        if isinstance(item, dict):
            kind = item.get("type")
            call = item.get("call_id")
            drop_id = kind == "message"
            paired_output = False
            if version >= 2 and isinstance(call, str) and call:
                if kind == "function_call":
                    pending.add(call)
                elif kind == "function_call_output" and call in pending:
                    pending.remove(call)
                    paired_output = True
                    # Codex mints an item envelope on replay. Qwen uses call_id
                    # to pair this result to its call and receives output verbatim.
                    ident = item.get("id")
                    drop_id = isinstance(ident, str) and bool(_CODEX_OUTPUT_ID.fullmatch(ident))
            if drop_id:
                item = {k: v for k, v in item.items() if k != "id"}
            if version >= 4 and kind == "message":
                item = _normalize_codex_environment_context(item)
            if version >= 3 and paired_output and isinstance(item.get("output"), str):
                normalized = _normalize_codex_exec_output(item["output"], normalize_ls_mtimes=(version >= 5))
                if version >= 4:
                    normalized = _normalize_share_output(normalized)
                if normalized != item["output"]:
                    item = {**item, "output": normalized}
        items.append(item)
    return {**value, "input": items}


class ActorTape:
    def __init__(self):
        self.offsets = {}
        self.pending = {}
        self.requests = {}
        self.released = False
        self.aborted = False
        self.delivery = None
        self.barrier = None
        self.order = None
        self.matcher_tape = None
        self.e2e_replay = None

    def covers_runs(self, runs):
        if not runs:
            return True
        bodies = [
            json.dumps(body, ensure_ascii=False)
            for (role, _), body in self.requests.items()
            if role == "backbrain"
        ]
        if len(runs) != len(bodies):
            return False
        if len(runs) == 1:
            return True
        matched = set()
        for run in runs:
            keys = [value for value in (run.get("run_id"), run.get("backend_session_id")) if value]
            found = [i for i, b in enumerate(bodies) if any(key in b for key in keys)]
            if len(found) != 1 or found[0] in matched:
                return False
            matched.add(found[0])
        return True

    def hold(self):
        if self.delivery is None:
            self.delivery = asyncio.Event()

    def release_hold(self):
        if self.delivery:
            self.delivery.set()
        self.delivery = None

    def resume(self):
        self.released = True
        if self.barrier:
            self.barrier.set()
        self.release_hold()
        if self.order is not None:
            self.order.release()
        if self.e2e_replay is not None:
            self.e2e_replay.release()

    def abort(self):
        self.aborted = True
        self.released = True
        if self.barrier:
            self.barrier.set()
        self.release_hold()
        if self.order is not None:
            self.order.release()
        if self.e2e_replay is not None:
            self.e2e_replay.release()

    async def request(self, role, body, invoke):
        folder = os.environ.get("GRL_PREDICATE_TAPE")
        if not folder:
            return await invoke()
        folder = Path(folder)
        prefix_replay = bool(os.environ.get("GRL_PREDICATE_REPLAY")) and not self.released
        req_hash = None
        if role == "backbrain" and self.order is not None and not self.released:
            req_hash = canonical_hash(inference_request(body))
            if not self.order.child:
                self.order.record("backbrain_request", req_hash)
            elif self.order.active and self.order.has_kind("backbrain_request"):
                await self.order.step("backbrain_request", req_hash)
                if self.aborted:
                    raise RuntimeError("Sibling replay aborted before injection")
        i = self.offsets.get(role, 0)
        self.offsets[role] = i + 1
        path = folder / f"{role}-{i:05}.json"
        if prefix_replay:
            record = read(path)
            if inference_request(record["request"]) != inference_request(body):
                atomic(folder.parent / ("replay-mismatch-" + role + "-" + str(i) + ".json"),
                       {"expected": inference_request(record["request"]), "actual": inference_request(body)})
                raise ValueError("Actor request differs from saved causal prefix: " + role)
            if record["status"] == "complete":
                if (
                    role == "backbrain"
                    and self.order is not None
                    and not self.released
                    and self.order.active
                    and self.order.has_kind("backbrain_response")
                ):
                    await self.order.step(
                        "backbrain_response",
                        f"{i}:{req_hash or canonical_hash(inference_request(body))}",
                    )
                    if self.aborted:
                        raise RuntimeError("Sibling replay aborted before injection")
                return record["mime"], base64.b64decode(record["payload"])
            if record["status"] != "pending":
                raise ValueError("Invalid actor tape")
            # A cut captured before v2 hashed the parent's physical output
            # envelope IDs. Verify the actual request as above, then recreate
            # the identity in the saved cut's hash format from its parent body.
            version = record.get("request_hash_version", 1)
            self.pending[role, i] = canonical_hash(inference_request(record["request"], version=version))
            self.requests[role, i] = body
            if self.barrier is None:
                self.barrier = asyncio.Event()
            try:
                await self.barrier.wait()
                if self.aborted:
                    raise RuntimeError("Sibling replay aborted before injection")
                return await invoke()
            finally:
                self.pending.pop((role, i), None)
                self.requests.pop((role, i), None)
        if not self.released:
            self.pending[role, i] = canonical_hash(inference_request(body))
            self.requests[role, i] = body
            atomic(path, dict(request=body, status="pending", request_hash_version=REQUEST_HASH_VERSION))
        try:
            mime, payload = await invoke()
            if self.delivery:
                await self.delivery.wait()
            if not self.released and not (self.order is not None and self.order.frozen):
                atomic(
                    path,
                    dict(
                        request=body,
                        status="complete",
                        request_hash_version=REQUEST_HASH_VERSION,
                        mime=mime,
                        payload=base64.b64encode(payload).decode(),
                    ),
                )
                if role == "backbrain" and self.order is not None and not self.order.child:
                    self.order.record(
                        "backbrain_response",
                        f"{i}:{req_hash or canonical_hash(inference_request(body))}",
                    )
            return mime, payload
        finally:
            self.pending.pop((role, i), None)
            self.requests.pop((role, i), None)


actors = ActorTape()

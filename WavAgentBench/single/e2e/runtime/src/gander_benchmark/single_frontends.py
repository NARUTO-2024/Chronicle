"""Frontend plugins; changing harness does not require changing the controller."""
from __future__ import annotations
import importlib
import json
from pathlib import Path
import re
import sys
import uuid

from .single_window import Generation


def turn_text_generation(text, *, complete=True):
    """Retain output order and malformed calls; never silently drop a call."""
    outputs, cursor = [], 0
    def speech(value):
        if value.strip():
            outputs.append({"type": "message", "role": "assistant",
                            "content": [{"type": "output_text", "text": value}]})
    for match in re.finditer(r"<tool_call>(.*?)</tool_call>", text, re.S):
        speech(text[cursor:match.start()])
        cid = "snapshot-" + uuid.uuid4().hex
        try:
            call = json.loads(match.group(1))
            if not isinstance(call, dict) or not isinstance(call.get("name"), str):
                raise ValueError("Invalid tool object")
            outputs.append({"type": "function_call", "name": call["name"],
                            "arguments": json.dumps(call.get("arguments"), ensure_ascii=False), "call_id": cid})
        except (ValueError, TypeError) as error:
            outputs.append({"type": "invalid_function_call", "name": "", "arguments": match.group(1),
                            "call_id": cid, "raw_text": match.group(), "error": str(error)})
        cursor = match.end()
    tail = text[cursor:]
    if "<tool_call>" in tail:
        offset = tail.index("<tool_call>")
        speech(tail[:offset])
        outputs.append({"type": "invalid_function_call", "name": "", "arguments": tail[offset:],
                        "call_id": "snapshot-" + uuid.uuid4().hex, "raw_text": tail[offset:],
                        "error": "Unclosed tool call"})
    else:
        speech(tail)
    return Generation(outputs=outputs, raw_text=text, complete=complete)


class VLLMHTTPFrontend:
    def __init__(self, options):
        self.endpoint = options["endpoint"].rstrip("/")
        self.timeout = options.get("timeout", 540)

    def generate(self, payload, directory):
        import httpx
        # Existing service owns mkdir and writes exact raw token evidence into
        # this path on the shared filesystem. Its allowed output root must match.
        with httpx.Client(timeout=self.timeout, trust_env=False) as client:
            response = client.post(self.endpoint + "/generate", json={"payload": payload, "directory": str(directory.resolve())})
            response.raise_for_status()
            reply = response.json()
        if Path(reply["directory"]).resolve() != directory.resolve():
            raise RuntimeError("Frontend returned a different evidence directory")
        raw = json.loads((directory / "thinker_output.json").read_text())
        return turn_text_generation(raw["text"], complete=raw["ended_with_im_end"])


def vllm_http(options):
    return VLLMHTTPFrontend(options)


class LocalTurnFrontend:
    def __init__(self, options):
        # Reuse the existing training-aligned audio encoder + vLLM decoder.
        # No running or hash-bound legacy files are modified.
        folder = Path(options["runtime_dir"]).resolve()
        sys.path.insert(0, str(folder))
        module = importlib.import_module(options.get("runtime_module", "turn_runtime"))
        self.runtime = module.TurnRuntime(options.get("model_key", "boundary1087"), lambda *a, **k: None)

    def generate(self, payload, directory):
        directory.mkdir(parents=True, exist_ok=False)
        self.runtime.generate(payload, directory)
        raw = json.loads((directory / "thinker_output.json").read_text())
        return turn_text_generation(raw["text"], complete=raw["ended_with_im_end"])


def local_turn_vllm(options):
    return LocalTurnFrontend(options)

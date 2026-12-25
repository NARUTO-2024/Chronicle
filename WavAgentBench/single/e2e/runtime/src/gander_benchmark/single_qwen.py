"""Native text Qwen frontend with the same conditional receipt protocol.

The published Responses history, instructions and dynamic tools are preserved.
Private scenario/checklist data is never included in a frontend request.
"""
import asyncio
import copy
import json
from pathlib import Path
from contextlib import contextmanager
import fcntl

from .single_gander import GanderSnapshotHarness, native_process, SLATE
from .single_gander_state import StateUnavailable
from .single_window import Generation, write


@contextmanager
def runtime_read_lock():
    """Prevent a reader seeing half of an audited runtime manifest promotion."""
    root = Path(__file__).resolve().parents[2]
    with (root / 'provenance/.runtime_source.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        yield


class TextGanderSnapshotHarness(GanderSnapshotHarness):
    def prepare(self):
        # Reuse the published-history restoration, native slate/schema checks
        # and trusted user binding. No audio inference or synthesis is performed.
        with runtime_read_lock():
            super().prepare()
        self.binding.update(user_text_fed_to_model=True,
                            trusted_user_input_source="published_snapshot_text")
        return copy.deepcopy(self.interfaces[0])

    def receipt_input(self, previous_input, generation):
        if self.capsule is None:
            raise StateUnavailable("Tool-first continuation requires a verified native cut")
        calls = [x for x in generation.outputs if x.get("type") == "function_call"]
        if not calls or any(not c.get("call_id") for c in calls):
            raise ValueError("Native calls require observed call IDs")
        if len({c["call_id"] for c in calls}) != len(calls):
            raise ValueError("Duplicate native call IDs")
        with runtime_read_lock():
            native = native_process(self.capsule, calls=calls, trusted_text=self.binding["text"])
        write(self.directory / "native_execution.json", native)
        payload = copy.deepcopy(previous_input)
        payload["instructions"] = payload["instructions"].rsplit(SLATE, 1)[0] + SLATE + native["interface_after"]["slate"]
        payload["tools"] = native["interface_after"]["tools"]
        payload["input"].extend(copy.deepcopy(generation.outputs))
        payload["input"].extend({"type": "function_call_output", "call_id": r["call_id"],
                                 "output": r["output"] if isinstance(r["output"], str)
                                 else json.dumps(r["output"], ensure_ascii=False)}
                                for r in native["receipts"])
        self.interfaces.append(copy.deepcopy(payload))
        return payload, {k: native[k] for k in ("receipts", "native_batch_response",
            "control_execution_performed", "backend_execution_performed", "worker_transport_connected")}

    def candidate(self, generations, receipt):
        value = super().candidate(generations, receipt)
        value["input_modality"] = "published_text_history_and_text_tools"
        value["frontend_transport"] = "native_qwen_responses"
        return value


class QwenResponsesFrontend:
    def __init__(self, options=None):
        self.options = dict(options or {})

    def generate(self, payload, directory):
        from snapshot_runtime.qwen_frontend import NativeQwenResponsesClient
        from .service_config import api_key, responses_url
        from .data import public_value
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        body = {**copy.deepcopy(payload), "model": "qwen3.8-max", "stream": True,
                "max_output_tokens": int(self.options.get("max_output_tokens", 2048)),
                "parallel_tool_calls": True, "store": False}
        write(directory / "request.json", body)
        async def predict():
            # The installed transport owns 3 primary attempts + one fallback;
            # the native client must not multiply that physical retry budget.
            client = NativeQwenResponsesClient(api_key=api_key(), upstream_url=responses_url(),
                                              timeout=300, max_http_attempts=1)
            try:
                return await client.complete(body)
            finally:
                await client.close()
        envelope = asyncio.run(predict())
        write(directory / "response.json", public_value(envelope))
        raw = envelope.get("response", envelope)
        if raw.get("error") or raw.get("status") != "completed":
            raise RuntimeError("Qwen response failed or was incomplete")
        if not isinstance(raw.get("output"), list):
            raise ValueError("Qwen response has no observed output list")
        return Generation(outputs=public_value(raw["output"]), complete=True)


def create_harness(*, sample_dir, directory, options=None):
    return TextGanderSnapshotHarness(sample_dir=sample_dir, directory=directory, options=options)


def qwen_responses(options=None):
    return QwenResponsesFrontend(options)

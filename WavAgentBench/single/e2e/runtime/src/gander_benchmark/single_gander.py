"""Pluggable Gander snapshot adapter for the tool-first receipt protocol."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

from .single_gander_state import compile_cut, read, StateUnavailable
from .single_gander_history import reconstruct_history
from .single_window import write

SLATE = "\n\nCurrent Gander task slate:\n"


def native_process(capsule, **kwargs):
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, "-m", "gander_benchmark.single_gander_native"],
                            input=json.dumps({"capsule": capsule, **kwargs}), text=True,
                            capture_output=True, env=env, timeout=150)
    if result.returncode:
        raise RuntimeError("Native Gander cut worker failed: " + result.stderr[-2500:])
    return json.loads(result.stdout)


def audio_payload(sample, interface, *, recorded_only=False):
    from .speech import snapshot_audio_input
    from .audio import load_audio
    source = snapshot_audio_input(sample, recorded_only=recorded_only)
    audio = {r["event_id"]: r for r in load_audio(sample)}
    turns = [{"role": "system", "text": interface["instructions"], "meta": {"supervise": False}}]
    def append(record):
        channel = record["channel"]
        meta = {"supervise": False, "event_id": record.get("id")}
        if channel == "user_to_frontend":
            turns.append({"role": "user", "audio_in": {"path": record["audio"]["path"]}, "meta": meta})
        elif channel == "frontend_to_user":
            turns.append({"role": "assistant", "text": audio[record["id"]]["text"], "meta": meta})
        elif channel == "frontend_to_backend":
            args = record["arguments"]
            if isinstance(args, str): args = json.loads(args)
            turns.append({"role": "assistant", "tool_calls": [{"name": record["name"], "arguments": args}], "meta": meta})
        elif channel == "backend_to_frontend":
            result = record.get("result", record.get("content", record.get("text")))
            if result is None: raise ValueError("Missing historical observed tool response")
            turns.append({"role": "tool", "tool_response": result, "meta": meta})
        else:
            raise ValueError("Unknown history channel: " + str(channel))
    for record in source["history"]: append(record)
    if source.get("trigger_type") == "backend":
        for message in source["current_backend_input"]["messages"]:
            turns.append({"role": "tool", "tool_response": message["content"], "meta": {"supervise": False}})
        binding = {"trigger_type": "backend"}
    else:
        current = source["current_user_input"]
        append(current)
        row = audio[current["id"]]
        binding = {"text": row["text"], "trusted_user_input_source": "published_tts_text_for_harness_binding_only",
                   "user_text_fed_to_model": False, "audio_sha256": row["audio_sha256"]}
    return {"id": source["sample_id"], "turns": turns, "tools": interface["tools"], "caps": {},
            "meta": {"paradigm": "turn", "history_policy": "user_audio_assistant_text_structured_tools",
                     "historical_tools_executed": False, "user_transcripts_fed": False,
                     "turn_boundary_protocol": "single_assistant_per_input_v1"}}, binding


class GanderSnapshotHarness:
    name = "gander"

    def __init__(self, *, sample_dir, directory, options=None):
        self.sample = Path(sample_dir)
        self.directory = Path(directory)
        self.options = options or {}
        self.capsule = self.binding = None
        self.interfaces = []
        self.directory.mkdir(parents=True, exist_ok=False)

    def prepare(self):
        interface = read(self.sample / "frontend_input.gander.json")
        split = read(self.sample / "sample.json")["split"]
        # No forced same-generation public reply prompt. Use the original
        # frozen instructions and dynamic tools, not the static full enum.
        if split in {"single_turn/requests", "single_turn/interactions"}:
            source = self.options.get("state_source", "published_history")
            if source not in {"published_history", "captured_cut"}:
                raise ValueError("state_source must be published_history or captured_cut")
            self.capsule = reconstruct_history(self.sample) if source == "published_history" else compile_cut(self.sample)
            write(self.directory / "control_cut.json", self.capsule)
            check = native_process(self.capsule)
            write(self.directory / "restore_check.json", check)
            expected_slate = interface["instructions"].rsplit(SLATE, 1)
            if len(expected_slate) != 2 or expected_slate[1].strip() != check["interface_before"]["slate"].strip():
                raise StateUnavailable("Cut slate differs from the published sampling point")
            if interface["tools"] != check["interface_before"]["tools"]:
                raise StateUnavailable("Cut tool schema differs from the published sampling point")
        self.interfaces.append(copy.deepcopy(interface))
        payload, self.binding = audio_payload(self.sample, interface, recorded_only=self.options.get("recorded_only", False))
        return payload

    def receipt_input(self, previous_input, generation):
        if self.capsule is None:
            raise StateUnavailable("Tool-first continuation needs a verified native cut; no receipt invented")
        calls = [x for x in generation.outputs if x.get("type") in {"function_call", "invalid_function_call"}]
        if not calls:
            raise ValueError("Tool-first generation has no parsed call evidence")
        if any(not x.get("call_id") for x in calls) or len({x["call_id"] for x in calls}) != len(calls):
            raise ValueError("Calls require unique IDs for receipt binding")
        native = native_process(self.capsule, calls=calls, trusted_text=self.binding["text"])
        write(self.directory / "native_execution.json", native)
        interface = copy.deepcopy(self.interfaces[0])
        interface["instructions"] = interface["instructions"].rsplit(SLATE, 1)[0] + SLATE + native["interface_after"]["slate"]
        interface["tools"] = native["interface_after"]["tools"]
        self.interfaces.append(interface)
        payload = copy.deepcopy(previous_input)
        payload["turns"][0]["text"] = interface["instructions"]
        payload["tools"] = interface["tools"]
        # Preserve the entire first assistant output, including original call
        # text. The training serializer must see precisely what was generated.
        if generation.raw_text is not None:
            payload["turns"].append({"role": "assistant", "text": generation.raw_text, "meta": {"supervise": False}})
        else:
            for item in generation.outputs:
                if item.get("type") == "message":
                    payload["turns"].append({"role": "assistant", "text": "\n".join(x["text"] for x in item.get("content", []) if x.get("type") == "output_text"), "meta": {"supervise": False}})
                elif item.get("type") == "function_call":
                    payload["turns"].append({"role": "assistant", "tool_calls": [{"name": item["name"], "arguments": json.loads(item["arguments"])}], "meta": {"supervise": False}})
        for receipt in native["receipts"]:
            payload["turns"].append({"role": "tool", "tool_response": receipt["output"],
                                     "meta": {"supervise": False, "call_id": receipt["call_id"]}})
        return payload, {k: native[k] for k in ("receipts", "native_batch_response", "control_execution_performed",
                                               "backend_execution_performed", "worker_transport_connected")}

    def candidate(self, generations, receipt):
        from .snapshots import validate_predicted_calls
        calls, stages = [], []
        actual = {r["call_id"]: r["output"] for r in (receipt or {}).get("receipts", [])}
        for index, generation in enumerate(generations):
            schemas = self.interfaces[index]["tools"]
            records = validate_predicted_calls(generation.outputs, schemas, self.binding.get("text"))
            for call in records:
                call["generation"] = index + 1
                if index == 0 and call["call_id"] in actual:
                    call.update(execution_status="native_control_executed", native_receipt=actual[call["call_id"]],
                                lifecycle_acceptance="native_receipt_observed")
            calls.extend(records)
            stages.append({"generation": index + 1, "frontend_outputs": generation.outputs, "tools": schemas})
        return {"frontend_outputs": [x for g in generations for x in g.outputs], "backend_calls": calls,
                "generations": stages, "tool_receipts": (receipt or {}).get("receipts", []),
                "harness": self.name, "backend_execution_performed": False,
                "harness_control_execution_performed": receipt is not None,
                "binding_evidence": self.binding, "input_modality": "user_audio_assistant_history_text_and_text_tools",
                "scoring_view": "thinker_text", "audio_outputs": [],
                "native_execution_scope": "synchronous_control_queue; asynchronous worker not resumed"}

    def close(self):
        pass  # Each native subprocess owns and closes its private in-memory DB.


def create_harness(*, sample_dir, directory, options=None):
    return GanderSnapshotHarness(sample_dir=sample_dir, directory=directory, options=options)

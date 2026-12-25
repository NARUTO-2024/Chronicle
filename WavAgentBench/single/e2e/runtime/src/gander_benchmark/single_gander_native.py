"""Isolated CPU process executing Gander's native synchronous control layer.

Task scheduling stops at the native control queue. No simulated worker, no
fabricated receipt, no replay of historical calls, no async backend result.
Freezing time is local to this process and preserves TTL/permission semantics.
"""
from __future__ import annotations
import asyncio
import dataclasses
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from .single_gander_state import VENDOR, digest


def run_native(capsule, *, calls=None, trusted_text=None):
    for path, expected in capsule["runtime_hashes"].items():
        if digest(path) != expected:
            raise RuntimeError("Native source changed after cut compilation")
    for package in (VENDOR / "gander_runtime", VENDOR / "minicpm_ft"):
        sys.path.insert(0, str(package))
    from gander_runtime import gateway as native_gateway
    from gander_runtime.supervision import TaskLedger, _decode, _ENTITY_TYPES
    from gander_runtime.providers.codex import CODEX_WORKER_CAPABILITIES
    from gander_runtime.task_tools_online import TaskToolsRealtimeCoordinator
    from gander_runtime.coordination import ContractBody, SupervisionContractRevision
    if not Path(native_gateway.__file__).resolve().is_relative_to(VENDOR):
        raise RuntimeError("Another Gander runtime is already imported; use the isolated worker")

    class CutGateway(native_gateway.GanderGateway):
        # Preserve all native task decisions and native queue writes. Only the
        # asynchronous worker scheduler is outside this single-turn boundary.
        def _schedule(self, task_id, run=None):
            self.scheduled.append({"task_id": task_id, "run_id": getattr(run, "run_id", None)})

    class ControlTransport:
        def __init__(self): self.responses = []
        def feed_tool_response(self, response): self.responses.append(response)

    class InProcessCoordinator(TaskToolsRealtimeCoordinator):
        async def _call_session(self, method, *args, **kwargs):
            # This transport is a synchronous in-process recorder, not a model
            # inference thread. All validation/dispatch/error logic is native.
            return getattr(self.session, method)(*args, **kwargs)

    async def execute():
        ledger = TaskLedger()
        state, owner = capsule["state"], capsule["state"]["owner_id"]
        names = capsule.get("provider_names") or sorted({t["provider_name"] for t in state["tasks"]})
        providers = tuple(SimpleNamespace(name=name, capabilities=CODEX_WORKER_CAPABILITIES) for name in names)
        if {p.name for p in providers} != {"codex-app-server"}:
            raise RuntimeError("Source provider capabilities are not verified")
        gateway = CutGateway(None, native_gateway.ProviderRegistry(providers), ledger=ledger, mode="lean")
        gateway.scheduled = []
        # This is an already-running captured control plane, not a cold runtime
        # recovery. Cold start would incorrectly fail the absent worker process.
        gateway._started = True
        if capsule["standing_allow"]: gateway._standing_allow.add(owner)
        try:
            with ledger._connection:
                for row in capsule["extra_entities"]:
                    obj = _decode(_ENTITY_TYPES[row["kind"]], row["value"])
                    if row["kind"] == "turn": ledger.put_turn(obj)
                    else: ledger._put(row["kind"], row["entity_id"], owner, obj)
                for key, kind, ident in (("tasks", "task", "task_id"), ("runs", "run", "run_id"),
                                          ("provider_commands", "provider_command", "command_id"),
                                          ("interactions", "interaction", "interaction_id"),
                                          ("deliveries", "delivery", "delivery_id")):
                    for value in state[key]:
                        ledger._put(kind, value[ident], owner, _decode(_ENTITY_TYPES[kind], value))
                for row in capsule["contracts"]:
                    ledger._connection.execute("INSERT INTO contracts (task_id,revision,payload,created_at_ms) VALUES (?,?,?,?)",
                                               tuple(row[k] for k in ("task_id", "revision", "payload", "created_at_ms")))
                if capsule["schema"] == "gander_history_control_v1":
                    for task in ledger.list_tasks(owner):
                        contract = SupervisionContractRevision(task.task_id, 1, ContractBody.default(), (task.source_turn_id,))
                        ledger._connection.execute("INSERT INTO contracts (task_id,revision,payload,created_at_ms) VALUES (?,?,?,?)",
                            (task.task_id, 1, json.dumps(dataclasses.asdict(contract)), capsule["at_ms"]))
            transport = ControlTransport()
            coordinator = InProcessCoordinator(gateway, owner, capsule["session_id"], transport,
                                                       provider_name=providers[0].name, turn_bind_grace_sec=0)
            coordinator._loop = asyncio.get_running_loop()
            coordinator._next_context_revision = max((x.context_revision for x in ledger.list_turns(owner)), default=0)
            def interface():
                return {"slate": coordinator.task_tools.system_prompt_slate(),
                        "tools": [{"type": "function", **x} for x in coordinator.task_tools.task_tool_schemas()]}
            def view():
                return {name: [dataclasses.asdict(x) for x in getattr(ledger, "list_" + name)(owner)]
                        for name in ("tasks", "runs", "interactions", "provider_commands", "deliveries")}
            before = interface()
            result = {"interface_before": before, "control_before": view(),
                      "native_functions": ["TaskToolsRealtimeCoordinator.observe_frontbrain",
                                           "TaskToolHandler.handle_native_tool_call", "GanderGateway"],
                      "backend_execution_performed": False,
                      "worker_transport_connected": False,
                      "control_execution_performed": calls is not None}
            if calls is not None:
                if not trusted_text:
                    raise ValueError("Trusted current-user text is required for native binding")
                coordinator.bind_final_turn({"type": "turn.final", "turn_id": capsule["user_input_id"],
                                             "text": trusted_text, "environment_ref": capsule["environment_ref"],
                                             "timestamp_ms": capsule["at_ms"]})
                parsed, parse_error = [], None
                for call in calls:
                    try:
                        args = json.loads(call.get("arguments", ""))
                    except (ValueError, TypeError):
                        args = None
                        parse_error = "Function arguments must be valid JSON objects"
                    parsed.append({"name": call.get("name"), "arguments": args})
                # Unknown external tools have no executor in this harness. Use
                # the native coordinator's error receipt instead of timing out
                # waiting for a nonexistent external provider.
                known = {x["name"] for x in before["tools"]} | {"task_resolve"}
                if any(c["name"] not in known for c in parsed):
                    await coordinator._deliver_tool_error("Unsupported tool in selected snapshot harness")
                else:
                    coordinator.observe_frontbrain(SimpleNamespace(is_tool_call=True, tool_calls=parsed,
                        tool_error=parse_error, tool_response_expected=True, end_of_turn=False))
                    if coordinator._jobs:
                        await asyncio.wait_for(asyncio.gather(*tuple(coordinator._jobs)), timeout=120)
                if len(transport.responses) != 1:
                    raise RuntimeError("Native coordinator did not deliver exactly one response batch")
                response = transport.responses[0]
                receipts = response["results"] if response.get("status") == "batch" else [response] * len(calls)
                if len(receipts) != len(calls):
                    raise RuntimeError("Native receipt count differs from call count")
                result.update(receipts=[{"type": "function_call_output", "call_id": call["call_id"],
                                         "output": receipt} for call, receipt in zip(calls, receipts)],
                              native_batch_response=response)
            result.update(interface_after=interface(), control_after=view(), scheduled= gateway.scheduled)
            return result
        finally:
            ledger.close()

    # All native now_ms functions use this clock. asyncio timeouts use monotonic.
    with patch("time.time", return_value=capsule["at_ms"] / 1000):
        return asyncio.run(execute())


def main():
    request = json.loads(sys.stdin.read())
    result = run_native(request["capsule"], calls=request.get("calls"), trusted_text=request.get("trusted_text"))
    sys.stdout.write(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

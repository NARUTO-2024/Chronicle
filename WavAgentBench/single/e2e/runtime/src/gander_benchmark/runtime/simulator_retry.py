"""Recover an unaccepted simulator decision/utterance in its existing thread."""
from __future__ import annotations

import asyncio
import copy
import json
import shutil
import time
import uuid

from .technical_retry import VERSION, TechnicalRetryExhausted, transport_budget


def append(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def preflight(state, method, *args):
    """Run real host acceptance against a private copy, never commit delivery.

Some guards apply agenda updates before rejecting the remainder. A separate
data copy AND audit directory prevent partial mutation of the live state.
"""
    shadow = copy.copy(state)
    shadow.data = copy.deepcopy(state.data)
    for name in ("script", "nodes"):
        if hasattr(state, name):
            setattr(shadow, name, copy.deepcopy(getattr(state, name)))
    shadow.directory = state.directory / "private_trace/retry_validation" / uuid.uuid4().hex
    shadow.save = lambda: None
    from gander_sim.e2e_v6.state import EndProposalRejected
    try:
        result = getattr(shadow, method)(*copy.deepcopy(args))
    except EndProposalRejected:
        # Preserve the native completion-rejection path and its classification.
        # Let Runner apply the original decision to the real state.
        return
    if method == "candidate" and result is None:
        raise ValueError("Unaccepted generation has no deliverable utterance")


def service_type(base, options):
    class RecoverableService(base):
        def __init__(self, config, *args, **kwargs):
            config = {**config, "turn_timeout_seconds": max(
                float(config.get("turn_timeout_seconds", 300)), transport_budget(options) + 30)}
            super().__init__(config, *args, **kwargs)

    return RecoverableService


def simulator_type(base, options):
    class RecoverableSimulator(base):
        # The outer logical retry loop below owns recovery. Do not multiply
        # vendor transport attempts by the relay's three-primary/one-fallback.
        max_attempts = 1

        async def start(self):
            # Local app-server setup has no model endpoint to fall back to.
            # Retain bounded setup recovery before a simulator thread exists.
            self.max_attempts = 3
            try:
                return await super().start()
            finally:
                self.max_attempts = 1

        def _retry_record(self, logical, phase, attempt, event, **fields):
            append(self.directory / "transport_retries.jsonl", {
                "at": time.time(), "protocol": VERSION, "logical_request_id": logical,
                "phase": phase, "attempt": attempt, "max_attempts": 4,
                "route": "primary" if attempt <= 3 else "fallback", "event": event,
                "whole_episode_restarted": False, "session_restarted": False,
                "native_user_actions_replayed": False, **fields})

        async def _recover(self, phase, operation, validate=None):
            from gander_sim.e2e_v6.state import EndProposalRejected
            if getattr(self, "_local_recovery", None) is not None:
                return await operation()
            logical = phase.lower() + "-" + uuid.uuid4().hex
            previous, recovery = None, None
            for attempt in range(1, 5):
                service = self.service
                relay = getattr(service, "relay", None)
                exhausted_before = getattr(relay, "_technical_exhaustions", 0)
                self._local_recovery = {"logical_id": logical, "attempt": attempt,
                                        "previous_error": previous, "recovery": recovery}
                if relay is not None:
                    relay._technical_route = "primary" if attempt <= 3 else "fallback"
                self._retry_record(logical, phase, attempt, "started")
                try:
                    value = await operation()
                    if validate:
                        validate(value)
                    self._retry_record(logical, phase, attempt, "completed")
                    return value
                except asyncio.CancelledError:
                    self._retry_record(logical, phase, attempt, "cancelled")
                    raise
                except EndProposalRejected:
                    self._retry_record(logical, phase, attempt, "native_completion_deferred")
                    raise
                except Exception as error:
                    self._retry_record(logical, phase, attempt, "failed",
                        error_type=type(error).__name__, reason_code=getattr(error, "reason_code", None))
                    # A complete relay budget must never become a fresh outer
                    # primary3+fallback1 sequence. The same applies to a lost
                    # thread, pending delivery, or a host programming/IO fault.
                    transport_exhausted = (getattr(relay, "_technical_exhaustions", 0) > exhausted_before
                                           or isinstance(error, TechnicalRetryExhausted))
                    from gander_snapshot.service_turn import ServiceTransportError
                    from gander_e2e.runtime import SimulatorRetryExhausted
                    retryable = isinstance(error, (ValueError, KeyError, ServiceTransportError,
                                                  SimulatorRetryExhausted, TimeoutError, ConnectionError))
                    if (transport_exhausted or not retryable or attempt == 4
                            or self.state.data.get("pending_delivery") or not self.state.active()):
                        self._retry_record(logical, phase, attempt, "exhausted_or_unsafe",
                                           transport_budget_exhausted=transport_exhausted)
                        raise TechnicalRetryExhausted(phase) from error
                    # A native USER tool may already have changed the environment
                    # before its simulator JSON failed. Settle that exact physical
                    # turn and carry its real receipts; never replay the action.
                    try:
                        recovery = await service.prepare_retry(error)
                    except asyncio.CancelledError:
                        raise
                    except Exception as preparation_error:
                        self._retry_record(logical, phase, attempt, "settlement_failed",
                                           error_type=type(preparation_error).__name__)
                        raise TechnicalRetryExhausted("turn_settlement") from preparation_error
                    if not recovery.get("turn_terminated"):
                        raise TechnicalRetryExhausted("previous_turn_still_active")
                    previous = type(error).__name__
                    delay = min(options["backoff_max_seconds"], options["backoff_seconds"] * 2 ** (attempt - 1))
                    self._retry_record(logical, phase, attempt, "backoff", seconds=delay)
                    await asyncio.sleep(delay)
                finally:
                    self._local_recovery = None
                    if relay is not None:
                        relay._technical_route = "primary"

        async def turn(self, prompt_name, packet, **kwargs):
            parent = super().turn
            current = getattr(self, "_local_recovery", None)
            if current is None:
                return await self._recover(kwargs["phase"], lambda: self.turn(prompt_name, packet, **kwargs))
            packet = copy.deepcopy(packet)
            if current["attempt"] > 1:
                packet["technical_recovery"] = {
                    "instruction": "The previous candidate was not accepted. Return a valid response under the same supplied protocol and current visible evidence. No new user utterance was delivered. Do not infer any hidden task outcome or repeat an already executed USER action.",
                    "attempt": current["attempt"],
                }
                recovery = current.get("recovery") or {}
                if recovery.get("require_format_recovery") or recovery.get("native_user_action_attempted"):
                    packet["format_recovery"] = {
                        "instruction": "Use these actual USER receipts to recover the unaccepted response. Do not run USER actions again. Unknown action outcome is not success.",
                        **recovery,
                    }
            try:
                return await parent(prompt_name, packet, **kwargs)
            finally:
                # The vendor writes canonical phase files. CLASSIFY/SCORE can
                # reuse an ident, so retain every failed candidate separately
                # before a new local attempt updates those canonical files.
                ident = kwargs.get("ident")
                if ident is not None:
                    evidence = self.directory / "retry_attempts" / current["logical_id"] / str(current["attempt"])
                    for suffix in ("request.json", "raw.txt", "response.json", "attempt-01.request.json",
                                   "attempt-01.raw.txt", "attempt-01.response.json"):
                        source = self.directory / f"{ident}.{suffix}"
                        if source.is_file():
                            evidence.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(source, evidence / source.name)

        async def decide(self, event):
            await self.score_pending_public_replies()
            parent = super().decide
            return await self._recover("DECIDE", lambda: parent(event),
                                       lambda value: preflight(self.state, "accept_decision", value))

        async def generate(self, plan):
            parent = super().generate
            return await self._recover("GENERATE", lambda: parent(plan),
                                       lambda value: preflight(self.state, "candidate", plan, value))

    return RecoverableSimulator


def install(runtime, base_simulator, options):
    """Call after existing notes/draining adapters so all validation is inside."""
    from gander_snapshot.backend_adapter import vendor_imports
    from .technical_retry import install_relay
    install_relay(vendor_imports()["QwenStdioRelay"], options)
    runtime.E2EServiceTurnClient = service_type(runtime.E2EServiceTurnClient, options)
    return simulator_type(base_simulator, options)

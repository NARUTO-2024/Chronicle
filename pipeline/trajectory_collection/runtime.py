"""Local, event-driven user simulator. No model, TTS, or transport is bundled.

Only call ``front_reply_finished`` with text that was actually audible to the
user, never with a pending generation, tool result, or executor transcript.
``deliver`` must support cancellation: after cancellation it must stop playing
and must not start queued audio. See DeliveryInterrupted for partial playback.
"""

from __future__ import annotations

import asyncio
import copy
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence


PERSONA_FIELDS = frozenset({
    "id", "name", "age", "role", "background", "expertise", "language",
    "tone", "verbosity", "patience", "speaking_style", "preferences", "traits",
    "voice", "voice_id", "title", "description", "explicit_preferences",
    "implementation_detail_expectation",
})
TURN_FIELDS = frozenset({
    "id", "intent", "instruction", "trigger", "allowed_facts", "must_not_say",
    "example_utterance",
})
TERMINAL_STATES = frozenset({"completed", "early_end", "timed_out", "error", "closed"})


def _whitelist(source: Mapping[str, Any], allowed: frozenset) -> Dict[str, Any]:
    """Accept flat descriptive fields, not arbitrary nested harness objects."""
    result: Dict[str, Any] = {}
    for key in sorted(allowed):
        if key not in source:
            continue
        value = source[key]
        if key == "trigger" and isinstance(value, Mapping):
            if set(value) != {"source", "event", "condition"}:
                raise ValueError("trigger must contain exactly source, event, condition")
            if value["source"] != "public_forebrain":
                raise ValueError("Only public_forebrain triggers are allowed")
            if value["event"] not in {"session_start", "after_message", "after_question", "after_status", "silence"}:
                raise ValueError("Unsupported public trigger event")
            if not isinstance(value["condition"], str):
                raise ValueError("trigger condition must be natural-language text")
            result[key] = dict(value)
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value):
            result[key] = list(value)
        else:
            raise ValueError(f"{key} must be a scalar or a list of strings")
    return result


@dataclass(frozen=True)
class RuntimeConfig:
    min_turns: int = 3
    max_turns: int = 5
    timer_min_seconds: float = 1.0
    timer_max_seconds: float = 3.0
    initial_delay_seconds: float = 0.0
    max_wait_decisions: int = 6
    max_wait_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not 1 <= self.min_turns <= self.max_turns:
            raise ValueError("Invalid turn bounds")
        if not 0 <= self.timer_min_seconds <= self.timer_max_seconds:
            raise ValueError("Invalid timer bounds")
        if self.initial_delay_seconds < 0 or self.max_wait_seconds <= 0:
            raise ValueError("Delays must be non-negative and wait budget positive")
        if self.max_wait_decisions < 1:
            raise ValueError("max_wait_decisions must be positive")


@dataclass(frozen=True)
class DeliveryReceipt:
    """Actual playback receipt; None from deliver means full text played.

    An incomplete receipt records only the audible prefix and does not advance
    the script. A player can return this after stopping partial playback.
    """

    spoken_text: str
    completed: bool = True


class DeliveryInterrupted(Exception):
    """Player stopped after partial playback, including on task cancellation.

    A cancellable player should catch CancelledError, stop its audio device,
    then raise this exception with the prefix actually played (possibly empty).
    """

    def __init__(self, spoken_text: str = "", completed: bool = False) -> None:
        super().__init__("Playback interrupted")
        self.spoken_text = spoken_text
        self.completed = completed


class DeliveryStateUnknown(RuntimeError):
    """Playback could not be acknowledged; continuing would invent history."""


class UserSimulatorRuntime:
    """A single event-loop runtime; turn count includes the initial instruction.

    model(messages) -> await {decision: SPEAK|WAIT|END, text?, trigger_met?, reason?}
    tts(text, persona) -> await audio
    deliver(audio, text) -> await None | DeliveryReceipt

    ``trigger_met`` must be explicitly true for SPEAK. It is a semantic decision
    based only on the public history, not proof that an agent claim is true.
    No simulator runs in the background while the front agent is speaking.
    """

    def __init__(
        self,
        persona: Mapping[str, Any],
        turns: Sequence[Mapping[str, Any]],
        model: Callable[[List[Dict[str, str]]], Awaitable[Mapping[str, Any]]],
        tts: Callable[[str, Dict[str, Any]], Awaitable[Any]],
        deliver: Callable[[Any, str], Awaitable[Optional[DeliveryReceipt]]],
        *,
        config: Optional[RuntimeConfig] = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.config = config or RuntimeConfig()
        if not self.config.min_turns <= len(turns) <= self.config.max_turns:
            raise ValueError("Script length must be within configured main-turn bounds")
        self.persona = _whitelist(persona, PERSONA_FIELDS)
        self.turns = [_whitelist(turn, TURN_FIELDS) for turn in turns]
        if any(not turn.get("instruction") for turn in self.turns):
            raise ValueError("Each turn needs an instruction")
        self._model, self._tts, self._deliver = model, tts, deliver
        self._sleep, self._monotonic = sleep, monotonic
        self._rng = rng or random.Random()
        self._prompt = (Path(__file__).resolve().parents[1] / "prompts" / "simulator.md").read_text(encoding="utf-8")
        self._history: List[Dict[str, str]] = []
        self._tasks: set[asyncio.Task] = set()
        self._cancel_requested: set[asyncio.Task] = set()
        self._playback_settled = asyncio.Event()
        self._playback_settled.set()
        self._task: Optional[asyncio.Task] = None
        self._epoch = 0
        self._front_reply_id: Optional[str] = None
        self._wait_started: Optional[float] = None
        self._wait_count = 0
        self.turn_index = 0
        self.state = "new"
        self.reason = ""
        self.events: List[Dict[str, Any]] = []
        self._session_started: Optional[float] = None

    @property
    def public_history(self) -> List[Dict[str, str]]:
        return copy.deepcopy(self._history)

    @property
    def done(self) -> bool:
        return self.state in TERMINAL_STATES

    def _record(self, event: str, **fields: Any) -> None:
        now = self._monotonic()
        elapsed = 0.0 if self._session_started is None else now - self._session_started
        self.events.append({"event": event, "epoch": self._epoch, "turn_index": self.turn_index,
                            "monotonic_seconds": now, "session_elapsed_seconds": elapsed, **fields})

    def _valid(self, epoch: int) -> bool:
        return epoch == self._epoch and not self.done and self._front_reply_id is None

    def _invalidate(self) -> None:
        self._epoch += 1
        current = asyncio.current_task()
        for task in tuple(self._tasks):
            if task is not current and not task.done() and task not in self._cancel_requested:
                self._cancel_requested.add(task)
                task.cancel()

    def _finish(self, state: str, reason: str) -> None:
        self._invalidate()
        self.state, self.reason = state, reason
        self._record("finished", status=state, reason=reason)

    def _schedule(self, delay: float) -> None:
        epoch = self._epoch
        self.state = "timer"
        self._record("timer_started", delay_seconds=delay)
        task = asyncio.create_task(self._run(epoch, delay))
        self._task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(self._cancel_requested.discard)

    async def start(self) -> None:
        if self.state != "new":
            raise RuntimeError("Runtime has already been started")
        self._session_started = self._monotonic()
        self._record("session_started")
        self._schedule(self.config.initial_delay_seconds)

    async def front_reply_started(self, reply_id: str) -> None:
        if self.done:
            return
        if self.state == "new":
            raise RuntimeError("Call start before accepting front-agent events")
        self._invalidate()
        self._front_reply_id = str(reply_id)
        self.state = "listening"
        self._record("front_reply_started", reply_id=str(reply_id))

    async def front_reply_finished(self, reply_id: str, spoken_text: str) -> None:
        """Finish the matching audible reply (including an interrupted prefix)."""
        if self.done or self._front_reply_id != str(reply_id):
            return
        if not isinstance(spoken_text, str):
            raise TypeError("spoken_text must contain only actually played text")
        self._invalidate()
        self._front_reply_id = None
        if spoken_text:
            self._history.append({"role": "assistant", "content": spoken_text})
        self._record("front_reply_finished", reply_id=str(reply_id))
        # After the final user input, allow the real front agent to answer first.
        if self.turn_index >= len(self.turns):
            self._finish("completed", "script_exhausted_after_front_reply")
            return
        if self._wait_started is None:
            self._wait_started = self._monotonic()
        self._schedule(self._rng.uniform(self.config.timer_min_seconds, self.config.timer_max_seconds))

    async def observe_front_reply(self, spoken_text: str, reply_id: Optional[str] = None) -> None:
        """Convenience for adapters that receive an already completed reply."""
        reply_id = reply_id or f"reply-{self._epoch + 1}"
        await self.front_reply_started(reply_id)
        await self.front_reply_finished(reply_id, spoken_text)

    def build_model_messages(self) -> List[Dict[str, str]]:
        """Return an isolated request; future turns and private logs never enter it."""
        if self.turn_index >= len(self.turns):
            raise RuntimeError("No remaining script turn")
        payload = {
            "persona": _whitelist(self.persona, PERSONA_FIELDS),
            "current_turn": _whitelist(self.turns[self.turn_index], TURN_FIELDS),
            "public_history": self._history,
        }
        return [
            {"role": "system", "content": self._prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def _actual_delivery(self, text: str, history_index: Optional[int] = None) -> None:
        if text:
            entry = {"role": "user", "content": text}
            if history_index is None:
                self._history.append(entry)
            else:
                # A cancellation ACK may arrive after the interrupting front
                # reply. Keep this already-heard user prefix before that reply.
                self._history.insert(history_index, entry)

    async def _run(self, epoch: int, delay: float) -> None:
        delivery_history_index = None
        text = ""
        try:
            await self._sleep(delay)
            # Do not build the next model context until any canceled playback
            # has acknowledged the prefix actually heard by the front agent.
            await self._playback_settled.wait()
            if not self._valid(epoch):
                return
            if self.turn_index >= len(self.turns):
                self._finish("completed", "script_exhausted_after_front_reply")
                return
            if self._wait_started is not None and self._monotonic() - self._wait_started >= self.config.max_wait_seconds:
                self._finish("timed_out", "wait_time_budget_exhausted")
                return
            self.state = "thinking"
            self._record("model_started")
            decision = await self._model(self.build_model_messages())
            self._record("model_finished")
            if not self._valid(epoch):
                return
            if not isinstance(decision, Mapping):
                raise ValueError("Model must return a decision object")
            action = decision.get("decision")
            if action not in {"SPEAK", "WAIT", "END"}:
                raise ValueError("Invalid decision; expected SPEAK, WAIT, or END")
            if action == "END":
                self._finish("early_end", str(decision.get("reason", "user_ended")))
                return
            if action == "WAIT" or decision.get("trigger_met") is not True:
                self._wait_count += 1
                if self._wait_started is None:
                    self._wait_started = self._monotonic()
                self._record("wait", count=self._wait_count)
                if self._wait_count >= self.config.max_wait_decisions:
                    self._finish("timed_out", "wait_decision_budget_exhausted")
                    return
                self._schedule(self._rng.uniform(self.config.timer_min_seconds, self.config.timer_max_seconds))
                return
            text = decision.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("SPEAK requires non-empty text")
            self.state = "synthesizing"
            self._record("tts_started")
            audio = await self._tts(text, _whitelist(self.persona, PERSONA_FIELDS))
            self._record("tts_finished")
            if not self._valid(epoch):
                return
            self.state = "speaking"
            delivery_history_index = len(self._history)
            self._playback_settled.clear()
            self._record("user_playback_started")
            try:
                receipt = await self._deliver(audio, text)
            finally:
                self._playback_settled.set()
            if receipt is None:
                receipt = DeliveryReceipt(text)
            if not isinstance(receipt, DeliveryReceipt):
                raise TypeError("deliver must return None or DeliveryReceipt")
            if not isinstance(receipt.spoken_text, str) or not text.startswith(receipt.spoken_text):
                raise DeliveryStateUnknown("Playback receipt is not an audible prefix")
            self._actual_delivery(receipt.spoken_text, delivery_history_index)
            if not self._valid(epoch):
                # A player that ignores cancellation cannot be made safe by a
                # generation version check: its side effects already happened.
                if receipt.spoken_text and not self.done:
                    self._finish("error", "player_delivered_after_cancellation")
                return
            if not receipt.completed:
                self.state = "awaiting_front"
                self._record("user_playback_interrupted")
                return
            if receipt.spoken_text != text:
                self._finish("error", "completed_receipt_text_mismatch")
                return
            self.turn_index += 1
            self._wait_count, self._wait_started = 0, None
            self.state = "awaiting_front"
            self._record("user_turn_delivered")
        except DeliveryInterrupted as exc:
            if not isinstance(exc.spoken_text, str) or not text.startswith(exc.spoken_text) or (exc.completed and exc.spoken_text != text):
                if not self.done:
                    self._finish("error", "invalid_interrupted_playback_receipt")
                return
            self._actual_delivery(exc.spoken_text, delivery_history_index)
            if exc.completed:
                # Playback can finish just before cancellation reaches the
                # driver. Its explicit completed ACK is authoritative.
                self.turn_index += 1
                self._wait_count, self._wait_started = 0, None
                self._record("user_turn_delivered", acknowledged_after_cancel=True)
            else:
                self._record("user_playback_interrupted")
            if self._valid(epoch):
                self.state = "awaiting_front"
        except DeliveryStateUnknown as exc:
            if not self.done:
                self._finish("error", str(exc))
        except asyncio.CancelledError:
            # Adapters that played a prefix must report DeliveryInterrupted.
            self._record("work_cancelled")
        except Exception as exc:
            if self._valid(epoch):
                self._finish("error", f"{type(exc).__name__}: {exc}")

    async def wait_until_idle(self) -> None:
        """Wait for pending timer/model/TTS/playback work; not a full episode.

        A test using a manual clock must release timers before awaiting this.
        Callbacks must honor cancellation for this method and close to settle.
        """
        while self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)

    async def close(self) -> None:
        if not self.done:
            self._finish("closed", "closed_by_caller")
        else:
            self._invalidate()
        await self.wait_until_idle()

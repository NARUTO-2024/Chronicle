"""JSON-lines bridge for an external Gander audio driver and TTS plugin."""
from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
import sys
import uuid

from .api import load_module
from .runtime import (DeliveryReceipt, DeliveryInterrupted, DeliveryStateUnknown,
                      UserSimulatorRuntime, RuntimeConfig)


class TTSPlugin:
    """User-supplied module: async synthesize(text, persona) -> WAV/audio path."""
    def __init__(self, module_path):
        if not module_path:
            raise ValueError("TTS_MODULE_REQUIRED: configure runtime.tts_module")
        self.module = load_module(module_path, "gander_sim_tts_plugin")
        if not callable(getattr(self.module, "synthesize", None)):
            raise ValueError("TTS_PLUGIN_REQUIRES_SYNTHESIZE")

    async def __call__(self, text, persona):
        fn = self.module.synthesize
        result = await fn(text, persona) if inspect.iscoroutinefunction(fn) else await asyncio.to_thread(fn, text, persona)
        path = Path(result).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("TTS_DID_NOT_RETURN_NONEMPTY_AUDIO_FILE")
        return str(path)


class AudioTransport:
    """Do not consider queued audio delivered until the driver acknowledges it."""
    def __init__(self, emit, ack_timeout=60):
        if ack_timeout <= 0:
            raise ValueError("Positive delivery ACK timeout required")
        self.emit = emit
        self.ack_timeout = ack_timeout
        self.pending = {}
        self.closed = False

    @staticmethod
    def _receipt(event, text):
        spoken = event.get("spoken_text", "")
        complete = event.get("completed")
        if (not isinstance(spoken, str) or not isinstance(complete, bool)
                or not text.startswith(spoken) or (complete and spoken != text)):
            raise DeliveryStateUnknown("DELIVERY_ACK_MUST_MATCH_ACTUAL_PREFIX")
        return DeliveryReceipt(spoken, complete)

    async def _await_ack(self, future):
        # asyncio.wait leaves the receipt future intact on cancellation and
        # avoids wait_for swallowing a simultaneous completion/cancel on 3.9.
        done, _ = await asyncio.wait({future}, timeout=self.ack_timeout)
        if not done:
            raise asyncio.TimeoutError
        return future.result()

    async def deliver(self, audio, text):
        if self.closed:
            raise DeliveryStateUnknown("AUDIO_TRANSPORT_CLOSED")
        ident = uuid.uuid4().hex
        future = asyncio.get_running_loop().create_future()
        self.pending[ident] = future
        self.emit({"type": "user_audio", "delivery_id": ident, "audio_path": audio, "text": text,
                   "requires_ack": True})
        try:
            event = await self._await_ack(future)
            return self._receipt(event, text)
        except asyncio.CancelledError:
            # The driver must stop immediately, then ACK the actual audible
            # prefix. Losing this evidence would corrupt next-turn history.
            self.emit({"type":"cancel_user_audio", "delivery_id":ident})
            # Retain the same shielded future: replacing it after emitting
            # cancellation would lose a synchronous or already queued ACK.
            try:
                event = await self._await_ack(future)
                receipt = self._receipt(event, text)
                raise DeliveryInterrupted(receipt.spoken_text, receipt.completed)
            except asyncio.TimeoutError:
                raise DeliveryStateUnknown("CANCEL_ACK_TIMEOUT: playback history is unknown") from None
        except asyncio.TimeoutError:
            self.emit({"type":"cancel_user_audio", "delivery_id":ident})
            raise DeliveryStateUnknown("DELIVERY_ACK_TIMEOUT: playback history is unknown") from None
        except DeliveryStateUnknown:
            self.emit({"type":"cancel_user_audio", "delivery_id":ident})
            raise
        finally:
            self.pending.pop(ident, None)
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()  # Also consume a close error racing cancellation.

    def acknowledge(self, event):
        if not isinstance(event, dict) or not isinstance(event.get("delivery_id"), str):
            raise ValueError("Invalid delivery acknowledgment")
        future = self.pending.get(event.get("delivery_id"))
        if future is not None and not future.done():
            future.set_result(event)

    def close(self):
        """Request physical stop without blocking shutdown on a missing driver.

        Pending history remains unknown and is not fabricated as an empty ACK.
        Normal conversation cancellation still waits for a real prefix ACK.
        """
        self.closed = True
        for ident, future in tuple(self.pending.items()):
            self.emit({"type":"cancel_user_audio", "delivery_id":ident})
            if not future.done():
                future.set_exception(DeliveryStateUnknown("TRANSPORT_CLOSED_WITH_UNCONFIRMED_PLAYBACK"))


async def run_stdio(script, persona, model, runtime_cfg, output_path):
    """Only accept public speech events; reject unknown/private event types."""
    def emit(value):
        print(json.dumps(value, ensure_ascii=False), flush=True)

    tts = TTSPlugin(runtime_cfg.get("tts_module"))
    transport = AudioTransport(emit, runtime_cfg.get("delivery_ack_timeout_seconds", 60))
    cfg = RuntimeConfig(timer_min_seconds=runtime_cfg.get("delay_min_seconds", 1),
                        timer_max_seconds=runtime_cfg.get("delay_max_seconds", 4),
                        max_wait_decisions=runtime_cfg.get("max_wait_decisions", 4),
                        max_wait_seconds=runtime_cfg.get("max_wait_seconds", 180))
    runtime = UserSimulatorRuntime(persona, script["turns"], model, tts, transport.deliver, config=cfg)
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    pipe_transport, _ = await loop.connect_read_pipe(lambda: protocol, sys.stdin)

    async def accept_events():
        while not runtime.done:
            raw = await reader.readline()
            if not raw:
                transport.close()
                await runtime.close()
                return
            try:
                event = json.loads(raw)
                if not isinstance(event, dict):
                    raise ValueError("Event must be an object")
                kind = event.get("type")
                if kind == "forebrain_start":
                    await runtime.front_reply_started(event["reply_id"])
                elif kind == "forebrain_end":
                    await runtime.front_reply_finished(event["reply_id"], event["spoken_text"])
                elif kind == "delivery_ack":
                    transport.acknowledge(event)
                elif kind == "close":
                    transport.close()
                    await runtime.close()
                else:
                    emit({"type":"protocol_error", "reason":"Only public speech events and delivery acknowledgments are accepted"})
            except (ValueError, TypeError, KeyError):
                emit({"type":"protocol_error", "reason":"Malformed event"})

    async def monitor():
        while not runtime.done:
            await asyncio.sleep(.1)

    await runtime.start()
    events_task = asyncio.create_task(accept_events())
    monitor_task = asyncio.create_task(monitor())
    try:
        await asyncio.wait_for(monitor_task, runtime_cfg.get("max_episode_seconds", 900))
    except asyncio.TimeoutError:
        emit({"type":"episode_timeout", "task_success":None})
    finally:
        events_task.cancel()
        monitor_task.cancel()
        await asyncio.gather(events_task, monitor_task, return_exceptions=True)
        status, reason = runtime.state, runtime.reason
        transport.close()
        await runtime.close()
        pipe_transport.close()
        from .api import atomic_json
        report = {"status":status, "reason":reason, "public_history":runtime.public_history,
                  "events":runtime.events, "main_turns_delivered":runtime.turn_index,
                  "task_success":None, "note":"Script completion is not sandbox task success."}
        atomic_json(output_path, report)
        emit({"type":"session_end", "status":status, "report_path":str(output_path), "task_success":None})

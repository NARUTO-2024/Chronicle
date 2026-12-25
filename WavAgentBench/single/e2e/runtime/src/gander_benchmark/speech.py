"""Model-independent speech transport and durable audio evidence.

Synthesis, recognition and audio-native frontend factories are supplied by the
evaluated system. The benchmark never replaces a spoken reply with its intended
text: only the recognizer's result is delivered to the text user simulator.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import time
import wave

from .runtime.contracts import load_factory


def audio_metadata(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    with wave.open(str(path), "rb") as wav:
        frames, rate = wav.getnframes(), wav.getframerate()
        if frames <= 0 or rate <= 0 or wav.getcomptype() != "NONE":
            raise ValueError("Speech evidence must be a nonempty PCM WAV")
        return {"path": str(path), "sha256": digest.hexdigest(), "sample_rate": rate,
                "frames": frames, "channels": wav.getnchannels(),
                "sample_width_bytes": wav.getsampwidth(), "duration_seconds": frames / rate}


async def invoke(component, method, *args, **kwargs):
    call = getattr(component, method)
    result = (await call(*args, **kwargs) if inspect.iscoroutinefunction(call)
              else await asyncio.to_thread(call, *args, **kwargs))
    return await result if inspect.isawaitable(result) else result


class SpeechPipeline:
    def __init__(self, config, *, directory, trace):
        if not isinstance(config, dict) or not config.get("synthesizer") or not config.get("recognizer"):
            raise ValueError("Speech requires synthesizer and recognizer factories")
        self.directory = Path(directory).resolve() / "audio"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.trace = trace
        self.synthesizer = load_factory(config["synthesizer"])(dict(config.get("synthesizer_options", {})))
        self.recognizer = load_factory(config["recognizer"])(dict(config.get("recognizer_options", {})))

    def record(self, kind, **fields):
        row = {"event_type": kind, "timestamp": time.time(), **fields}
        with (self.directory / "manifest.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.trace(kind, **fields)

    async def synthesize(self, text, *, utterance_id):
        name = hashlib.sha256(utterance_id.encode()).hexdigest()[:24]
        destination = self.directory / ("user-" + name + ".wav")
        if destination.exists():
            raise FileExistsError("Refusing to synthesize over existing audio evidence")
        started = time.time()
        result = await invoke(self.synthesizer, "synthesize", text, destination=str(destination),
                              utterance_id=utterance_id)
        path = Path(result["path"] if isinstance(result, dict) else result).resolve(strict=True)
        if path != destination:
            with path.open("rb") as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
        audio = await asyncio.to_thread(audio_metadata, destination)
        self.record("user_audio_synthesized", utterance_id=utterance_id, audio=audio,
                    source_text=text, started_at=started)
        return audio

    async def preserve_reply(self, value, *, event_id):
        source = Path(value["path"]).resolve(strict=True)
        destination = self.directory / ("assistant-" + hashlib.sha256(event_id.encode()).hexdigest()[:24] + ".wav")
        if source != destination:
            with source.open("rb") as stream, destination.open("xb") as output:
                shutil.copyfileobj(stream, output)
        return await asyncio.to_thread(audio_metadata, destination)

    async def recognize(self, audio, *, utterance_id, role):
        result = await invoke(self.recognizer, "transcribe", audio)
        text = result.get("text") if isinstance(result, dict) else result
        if not isinstance(text, str):
            raise TypeError("Recognizer must return actual transcript text")
        self.record("speech_recognized", utterance_id=utterance_id, role=role,
                    audio=audio, text=text, transcription_source="audio_asr")
        return text

    async def close(self):
        for component in (self.synthesizer, self.recognizer):
            if callable(getattr(component, "close", None)):
                await invoke(component, "close")


class SpeechFrontend:
    """Adapt text simulator delivery to audio, preserving native tool transport.

The native frontend receives WAV metadata and a separately identified ASR
transcript for trusted task binding. It must feed audio, not this transcript,
to its conversational model. Backend/tool messages retain their native API.
"""
    def __init__(self, factory, context, config):
        self.context = context
        self.pipeline = SpeechPipeline(config, directory=context.component.environment["run_dir"],
                                       trace=context.component.trace)
        self._error, self._active = None, 0
        self._receipts, self._delivered, self._replies = {}, set(), set()
        self._delivery_lock = asyncio.Lock()
        self._reply_lock = asyncio.Lock()
        self.native = factory(replace(context, on_public_reply=self._audio_reply))
        if not callable(getattr(self.native, "send_audio", None)):
            raise TypeError("A speech frontend plugin must implement send_audio")

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def error(self):
        return self._error or self.native.error

    @property
    def is_busy(self):
        return bool(self._active or self.native.is_busy)

    async def start(self):
        return await self.native.start()

    async def send_user(self, text, *, turn_id, environment_ref):
        async with self._delivery_lock:
            if turn_id in self._receipts:
                return self._receipts[turn_id]
            if turn_id in self._delivered:
                raise RuntimeError("Audio delivery outcome is unknown; refusing duplicate execution")
            self._delivered.add(turn_id)
            self._active += 1
            try:
                audio = await self.pipeline.synthesize(text, utterance_id=turn_id)
                transcript = await self.pipeline.recognize(audio, utterance_id=turn_id, role="user")
                if not transcript.strip():
                    raise ValueError("User audio ASR was empty; trusted backend instruction is unavailable")
                receipt = await self.native.send_audio(audio, turn_id=turn_id,
                    environment_ref=environment_ref, trusted_transcript=transcript)
                if not isinstance(receipt, dict) or not isinstance(receipt.get("accepted_at"), (int, float)):
                    raise ValueError("Audio frontend did not acknowledge actual input acceptance")
                receipt = {**receipt, "audio": audio, "trusted_transcript": transcript,
                           "model_input_modality": "audio"}
                self._receipts[turn_id] = receipt
                return receipt
            except Exception as error:
                self._error = error
                raise
            finally:
                self._active -= 1

    async def _audio_reply(self, event):
        async with self._reply_lock:
            ident = event["event_id"]
            if ident in self._replies:
                return
            self._active += 1
            try:
                if not isinstance(event.get("audio"), dict):
                    raise ValueError("Speech frontend emitted a public reply without actual audio")
                audio = await self.pipeline.preserve_reply(event["audio"], event_id=ident)
                text = await self.pipeline.recognize(audio, utterance_id=ident, role="assistant")
                public = {key: value for key, value in event.items()
                          if key not in {"text", "generated_text", "audio"}}
                public.update(text=text, audio=audio, transcript_source="audio_asr")
                self.pipeline.record("public_audio_reply", event_id=ident, audio=audio,
                    reply_to_turn_id=event.get("reply_to_turn_id"), text=text)
                self.context.component.trace("public_reply", actor="frontend", **public)
                await self.context.on_public_reply(public)
                self._replies.add(ident)
            except Exception as error:
                self._error = error
                raise
            finally:
                self._active -= 1

    async def close(self):
        await self.native.close()
        async with self._reply_lock:
            await self.pipeline.close()


def snapshot_audio_input(sample_dir, *, recorded_only=False):
    """Four-channel frozen prefix: public speech is audio; tool events stay text.

    No transcripts, checklist, script, persona or target output are returned to
    the model adapter. Direction and ordering of assistant audio are preserved.
    """
    from .audio import load_audio
    from .snapshots import load_snapshot
    from .snapshot_view import require_chitchat_audio
    snapshot = load_snapshot(sample_dir, recorded_only=recorded_only)
    if snapshot.get("trigger_type") == "backend":
        from .backend_snapshots import backend_audio_input
        return backend_audio_input(sample_dir, recorded_only=recorded_only)
    audio = {row["event_id"]: row for row in load_audio(sample_dir)}
    require_chitchat_audio(sample_dir, snapshot["history"], audio)

    def convert(event, *, current=False):
        event = dict(event)
        channel = event.get("channel", "user_to_frontend" if current else None)
        if channel not in {"user_to_frontend", "frontend_to_user"}:
            return event
        row = audio[event["id"]]
        return {"id": event["id"], "channel": channel, "modality": "audio",
                "at": event.get("at"), "audio": {key: row[key] for key in
                    ("path", "audio_sha256", "sample_rate", "frames", "duration_seconds")}}

    return {"sample_id": snapshot["sample_id"], "history_is_read_only": True,
            "history": [convert(event) for event in snapshot["history"]],
            "current_user_input": convert(snapshot["current_user_input"], current=True)}

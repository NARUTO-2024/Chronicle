#!/usr/bin/env python3
"""Stage 1: Full-Duplex-Bench v3 evaluation for checkpoint-40.

Strict GPU isolation per worker (2 GPUs per shard):
  - cuda:0 (local 0): checkpoint-40 Thinker ONLY (zero TTS/ASR contention -> clean latency/speed).
  - cuda:1 (local 1): Detached Gander Talker (checkpoint/Gander/talker + Token2wav) synthesizing 24kHz output.wav.
System prompt: GANDER_DUPLEX_SYSTEM_PROMPT + 12 FDB v3 business tool schemas (+ optional task trio).
Real-time 1.0x streaming loop preserving exact wall-clock Playback into output.wav.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(".")
CACHE = ROOT / "cache"
for k, sub in (
    ("HF_MODULES_CACHE", "hf_modules"),
    ("TMPDIR", "tmp"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
    ("VLLM_CACHE_ROOT", "vllm"),
    ("NUMBA_CACHE_DIR", "numba"),
):
    p = CACHE / sub
    p.mkdir(parents=True, exist_ok=True)
    os.environ[k] = str(p)

SFT_ROOT = Path(".")
MCPMFT_ROOT = SFT_ROOT / "runtime/minicpm_ft"
OMNI_ROOT = Path(".")
FDB_V3_ROOT = Path(".")
FDB_DATA = FDB_V3_ROOT / "fdb_v3_data_released"
FDB_TOOLS_PATH = OMNI_ROOT / "fdv3-scripts/configs/tools.fdb_v3.json"
BASE_THINKER = Path(".")
TALKER_DIR = Path(".")
RL_CHECKPOINT = Path(".")

for p in (str(MCPMFT_ROOT), str(OMNI_ROOT), str(FDB_V3_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

TASK_TOOL_NAMES = frozenset({"task_start", "task_send", "task_resolve"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def task_tool_stub(name: str, arguments: dict) -> dict:
    if name == "task_start":
        return {"status": "ok", "task_ids": ["task_eval_stub"], "content": str(arguments.get("name") or "task")}
    if name == "task_send":
        return {"status": "ok", "task_ids": ["task_eval_stub"]}
    return {"status": "ok", "task_ids": []}


def discover_samples() -> list[Path]:
    return sorted(
        p for p in FDB_DATA.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / "input.wav").is_file() and (p / "metadata.json").is_file()
    )


def duplex_params():
    from mcpmft.infer.online import DuplexParams
    return DuplexParams(
        generate_audio=False,  # Detached Talker runs on cuda:1
        speak_text_tokens_per_unit=8,
        max_new_speak_tokens_per_chunk=11,
        max_new_tool_tokens=256,
        max_tool_response_tokens=256,
        max_tool_schemas=16,
        max_tool_schema_tokens=2048,
        talker_speech_tokens_per_unit=50,
        sliding_window_mode="context_memory",
        context_max_units=128,
        context_previous_max_tokens=1500,
    )


async def run_one_sample(
    bundle,
    talker,
    prefix_snapshot,
    tools,
    sample_dir: Path,
    out_dir: Path,
    *,
    trailing_sec: float = 1.5,
    max_tool_calls: int = 8,
) -> dict:
    import soxr
    from fdb_v3_eval.audio_runtime import Playback, browser_pcm16
    from mcpmft.infer.realtime import DuplexLiveConfig, DuplexLiveSession
    from mcpmft.prompts import GANDER_DUPLEX_SYSTEM_PROMPT
    from mock_apis import MockAPIRegistry

    done_file = out_dir / "inference.json"
    if done_file.is_file():
        prev = json.loads(done_file.read_text(encoding="utf-8"))
        if prev.get("status") == "completed" and (out_dir / "output.wav").is_file():
            return prev

    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.jsonl"
    if events_path.exists():
        events_path.unlink()

    sample_wav = sample_dir / "input.wav"
    source, rate = sf.read(str(sample_wav), dtype="float32", always_2d=True)
    mono = source.mean(axis=1)
    audio48 = soxr.resample(mono, rate, 48000).astype(np.float32) if rate != 48000 else mono
    audio_duration = float(len(mono) / rate)

    report = {
        "status": "started",
        "sample_id": sample_dir.name,
        "input_audio": str(sample_wav),
        "input_sha256": sha256_file(sample_wav),
        "input_duration_s": round(audio_duration, 4),
        "node": socket.gethostname(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "front_prompt_sha256": hashlib.sha256(GANDER_DUPLEX_SYSTEM_PROMPT.encode()).hexdigest(),
        "tool_names": [t["name"] for t in tools],
        "checkpoint": str(RL_CHECKPOINT),
    }
    atomic_json(done_file, report)

    session = DuplexLiveSession(
        bundle,
        params=duplex_params(),
        system_prompt=GANDER_DUPLEX_SYSTEM_PROMPT,
        config=DuplexLiveConfig(trailing_silence_sec=60.0, stop_on_turn_end=False),
        detached_talker=talker,
        tools=tools,
        prefix_snapshot=prefix_snapshot,
    )
    api = MockAPIRegistry(latency_profile="instant", enable_logging=False)
    exposed_tools = frozenset(t["name"] for t in tools)

    audio_queue: asyncio.Queue = asyncio.Queue()
    origin = time.monotonic()
    epoch = time.time()
    clock = lambda: time.monotonic() - origin
    playback = Playback(clock)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fdb-thinker")
    stop_speech = asyncio.Event()

    records = []
    tool_calls = []
    tool_errors = []
    unit_thinker_ms = []
    unit_queue_delay_ms = []
    routed_to_task_tool = 0
    n_calls_dropped = 0
    assistant_open = False
    units = 0

    def record(ev: dict) -> None:
        ev = dict(ev, observed_at_s=round(clock(), 4))
        records.append(ev)
        with events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")

    def execute_tool_event(event, unit_idx: int, wall_start: float) -> None:
        nonlocal routed_to_task_tool, n_calls_dropped
        expected = bool(getattr(event, "tool_response_expected", False))
        error = getattr(event, "tool_error", None)
        calls = list(getattr(event, "tool_calls", None) or [])
        if not expected:
            tool_errors.append({"unit": unit_idx, "error": str(error or "no response slot")[:300]})
            return
        if error or not calls:
            err_msg = str(error or "empty tool call")[:300]
            try:
                session.feed_tool_response({"status": "error", "message": err_msg})
            except Exception:
                pass
            tool_errors.append({"unit": unit_idx, "error": err_msg})
            return
        if len(calls) > 1:
            n_calls_dropped += len(calls) - 1
        call = calls[0]
        name = str(call.get("name") or "")
        arguments = dict(call.get("arguments") or {})
        if name in TASK_TOOL_NAMES:
            routed_to_task_tool += 1
            try:
                session.feed_tool_response(task_tool_stub(name, arguments))
            except Exception as exc:
                tool_errors.append({"unit": unit_idx, "error": f"task stub delivery failed: {exc}"})
            return
        if len(tool_calls) >= max_tool_calls:
            try:
                session.feed_tool_response({"status": "error", "message": "tool call budget exhausted"})
            except Exception:
                pass
            return
        t_call_start = clock()
        if name in api.FUNCTIONS:
            try:
                res = api.call(name, **arguments)
            except Exception as exc:
                res = {"status": "error", "message": str(exc)[:300]}
                tool_errors.append({"unit": unit_idx, "error": f"{name}: {exc}"})
        else:
            res = {"status": "error", "message": f"Unknown function: {name}"}
            tool_errors.append({"unit": unit_idx, "error": f"unknown tool {name}"})
        t_call_end = clock()
        try:
            session.feed_tool_response(res)
        except Exception as exc:
            tool_errors.append({"unit": unit_idx, "error": f"delivery failed: {exc}"})
        tool_calls.append({
            "function": name,
            "args": arguments,
            "unit": unit_idx,
            "timestamp_start": round(t_call_start, 4),
            "timestamp_end": round(t_call_end, 4),
            "audio_unit_start": float(unit_idx - 1),
            "result": res,
            "in_exposed_set": name in exposed_tools,
        })

    async def consume_model() -> None:
        nonlocal assistant_open, units
        loop = asyncio.get_running_loop()
        while True:
            item = await audio_queue.get()
            try:
                if item is None:
                    return
                pcm, capture_start = item
                started = clock()
                q_delay_ms = max(0.0, (started - capture_start - 1.0) * 1000.0)
                t0_u = time.perf_counter()
                events = await loop.run_in_executor(
                    worker,
                    lambda: session.feed_pcm16(pcm, unit_capture_start_ms=(epoch * 1000.0 + capture_start * 1000.0,)),
                )
                dt_ms = (time.perf_counter() - t0_u) * 1000.0
                unit_thinker_ms.append(round(dt_ms, 2))
                unit_queue_delay_ms.append(round(q_delay_ms, 2))
                for event in events:
                    units += 1
                    event.metrics["evaluation_thinker_ms"] = round(dt_ms, 2)
                    event.metrics["evaluation_input_queue_delay_ms"] = round(q_delay_ms, 2)
                    record(event.to_payload())
                    if event.generation_id > playback.generation:
                        playback.generation = event.generation_id
                    if event.interrupted:
                        playback.cancel()
                        assistant_open = False
                    if event.is_tool_call:
                        execute_tool_event(event, units, started)
                    elif not event.is_listen and event.text:
                        if not assistant_open:
                            playback.floor_unit = event.unit_id or 0
                            if playback.next_time - clock() > 1.5:
                                playback.cancel()
                            assistant_open = True
                        if event.end_of_turn:
                            assistant_open = False
            finally:
                audio_queue.task_done()

    speech_errors = []
    talker_metrics = []

    async def consume_speech() -> None:
        while not stop_speech.is_set():
            item = await asyncio.to_thread(session.poll_output, 0.05)
            if item is None:
                continue
            kind = type(item).__name__
            if kind == "SpeechSynthesisChunk":
                playback.push(item)
            elif kind == "PlaybackCancel":
                if item.generation_id >= playback.generation:
                    playback.cancel(item.generation_id)
            elif kind == "SpeechSynthesisError":
                speech_errors.append(item.message)
                record({"type": "speech.error", "unit_id": item.unit_id, "message": item.message})
            elif kind == "SpeechSynthesisDone":
                talker_metrics.append(item.metrics)
                record({"type": "speech.done", "unit_id": item.unit_id, "metrics": item.metrics})

    jobs = [asyncio.create_task(consume_model()), asyncio.create_task(consume_speech())]

    def check_jobs() -> None:
        for j in jobs:
            if j.done() and not j.cancelled() and j.exception() is not None:
                raise j.exception()

    try:
        samples_total = round((audio_duration + trailing_sec) * 48000)
        buf = np.zeros(0, dtype="<i2")
        model_pos = 0
        for start in range(0, samples_total, 4096):
            end = min(start + 4096, samples_total)
            await asyncio.sleep(max(0.0, end / 48000.0 - clock()))
            check_jobs()
            frame = np.zeros(end - start, dtype=np.float32)
            if start < len(audio48):
                avail = min(end, len(audio48)) - start
                frame[:avail] = audio48[start : start + avail]
            pcm = browser_pcm16(frame, 48000)
            buf = np.concatenate([buf, pcm])
            while len(buf) >= 16000:
                audio_queue.put_nowait((buf[:16000].tobytes(), model_pos / 16000.0))
                buf = buf[16000:]
                model_pos += 16000
        audio_queue.put_nowait(None)
        async with asyncio.timeout(30):
            await audio_queue.join()
        check_jobs()
        # Drain any pending speech chunks produced right before window end
        await asyncio.sleep(0.3)
        while True:
            item = session.poll_output(0.0)
            if item is None:
                break
            if type(item).__name__ == "SpeechSynthesisChunk":
                playback.push(item)

        out_wav_path = out_dir / "output.wav"
        sf.write(str(out_wav_path), playback.waveform(audio_duration), 24000, subtype="PCM_16")
        atomic_json(out_dir / "playback.json", playback.events)
        atomic_json(out_dir / "tool_calls.json", tool_calls)

        sorted_ms = sorted(unit_thinker_ms)
        n_u = len(sorted_ms)
        speed_stats = {
            "units": n_u,
            "mean_unit_ms": round(sum(sorted_ms) / n_u, 2) if n_u else None,
            "p50_unit_ms": sorted_ms[n_u // 2] if n_u else None,
            "p95_unit_ms": sorted_ms[min(n_u - 1, int(n_u * 0.95))] if n_u else None,
            "max_unit_ms": sorted_ms[-1] if n_u else None,
            "mean_rtf": round((sum(sorted_ms) / n_u) / 1000.0, 4) if n_u else None,
            "max_queue_delay_ms": max(unit_queue_delay_ms) if unit_queue_delay_ms else 0.0,
        }
        spoken_text = "".join(
            str(r.get("text", "")) for r in records if r.get("type") == "chunk" and not r.get("is_listen")
        ).strip()
        report.update(
            status="completed",
            wall_duration_s=round(clock(), 3),
            tool_calls_count=len(tool_calls),
            routed_to_task_tool=routed_to_task_tool,
            n_calls_dropped=n_calls_dropped,
            tool_errors=tool_errors,
            speech_errors=speech_errors,
            spoken_text_thinker=spoken_text,
            output_audio=str(out_wav_path),
            output_audio_sha256=sha256_file(out_wav_path),
            speed=speed_stats,
            talker_units=len(talker_metrics),
        )
        atomic_json(done_file, report)
        return report
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        atomic_json(done_file, report)
        raise
    finally:
        stop_speech.set()
        for j in jobs:
            j.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await asyncio.to_thread(session.close)
        worker.shutdown(wait=True, cancel_futures=True)


async def main_async(args: argparse.Namespace) -> None:
    import torch
    from fdb_v3_eval.compat import install_soundfile_io
    install_soundfile_io()
    from mcpmft.args import ModelArguments
    from mcpmft.infer.common import load_for_infer
    from mcpmft.infer.detached_talker import DetachedTalkerConfig, DetachedTalkerRuntime
    from mcpmft.infer.online import OnlineRunner
    from mcpmft.infer.realtime import DuplexLiveSession
    from mcpmft.prompts import GANDER_DUPLEX_SYSTEM_PROMPT
    from mcpmft.tool_protocol import ensure_lean_task_tools, normalize_tool_schema

    assert torch.cuda.device_count() >= 2, f"Need 2 GPUs (Thinker + Detached Talker), got {torch.cuda.device_count()}"
    torch.manual_seed(42)

    t0 = time.time()
    margs = ModelArguments(
        model_name_or_path=str(BASE_THINKER),
        processor_name_or_path=str(BASE_THINKER),
        init_vision=False,
        init_audio=True,
        init_tts=False,
        attn_implementation="sdpa",
        torch_dtype="bfloat16",
        device_map=None,
    )
    with torch.cuda.device("cuda:0"):
        bundle = load_for_infer(margs, checkpoint=str(args.checkpoint), init_token2wav=False, load_processor=False)
        bundle.model.to("cuda:0")
    talker = DetachedTalkerRuntime.from_thinker_model(
        bundle.model,
        base_model_checkpoint=str(TALKER_DIR),
        talker_checkpoint=str(TALKER_DIR),
        token2wav_dir=str(TALKER_DIR / "assets/token2wav"),
        prompt_wav_path=str(TALKER_DIR / "assets/ref_audio.wav"),
        device="cuda:1",
        n_timesteps=10,
        enable_float16=False,
        config=DetachedTalkerConfig(speech_tokens_per_unit=50),
    )

    fdb_tools = json.loads(FDB_TOOLS_PATH.read_text(encoding="utf-8"))["tools"]
    if args.with_task_tools:
        tools = ensure_lean_task_tools(fdb_tools)
    else:
        tools = [normalize_tool_schema(t) for t in fdb_tools]

    # Prepare pristine prefix snapshot and warm up Thinker + Talker kernels before timing
    runner = OnlineRunner(bundle, duplex_params())
    runner.prepare(system_prompt=GANDER_DUPLEX_SYSTEM_PROMPT, tools=tools)
    prefix_snapshot = runner.capture_prefix_snapshot()
    talker.warm_token2wav()
    warm = DuplexLiveSession(bundle, params=duplex_params(), prefix_snapshot=prefix_snapshot)
    try:
        warm.feed_pcm16(np.zeros(32000, dtype="<i2").tobytes())
    finally:
        warm.close()
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    print(
        f"[fdb_v3 shard {args.shard}/{args.shards}] Loaded & warmed in {time.time()-t0:.1f}s "
        f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, n_tools={len(tools)})",
        flush=True,
    )

    all_samples = discover_samples()
    assert len(all_samples) == 100, f"Expected 100 FDB v3 samples, found {len(all_samples)}"
    my_samples = [s for i, s in enumerate(all_samples) if i % args.shards == args.shard]
    if args.limit:
        my_samples = my_samples[: args.limit]

    out_root = Path(args.output_dir) / "samples"
    for idx, sdir in enumerate(my_samples, 1):
        res = await run_one_sample(
            bundle,
            talker,
            prefix_snapshot,
            tools,
            sdir,
            out_root / sdir.name,
        )
        sp = res.get("speed") or {}
        print(
            f"[shard {args.shard}] [{idx}/{len(my_samples)}] {sdir.name}: "
            f"calls={res.get('tool_calls_count')} task_routed={res.get('routed_to_task_tool')} "
            f"p50={sp.get('p50_unit_ms')}ms p95={sp.get('p95_unit_ms')}ms "
            f"text={repr((res.get('spoken_text_thinker') or '')[:60])}",
            flush=True,
        )
    print(f"[shard {args.shard}] ALL {len(my_samples)} SAMPLES COMPLETE", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", default=str(ROOT / "stage1_fdb_v3"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--with-task-tools", action="store_true", default=True)
    p.add_argument("--no-task-tools", dest="with_task_tools", action="store_false")
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

"""CosyVoice3 cache and real ASR transport for online RL public dialogue."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from urllib.request import Request, urlopen

from .gander_talker import uses_gander_talker
from .contracts import canonical_hash
from .io import post_json, read, sha256_file, write_new


def recognize(audio, endpoint):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    path = Path(audio['path'])
    if sha256_file(path) != audio['sha256']:
        raise ValueError('ASR audio changed after publication')
    wave, rate = sf.read(path, dtype='float32', always_2d=True)
    wave = wave.mean(axis=1)
    if rate != 16000:
        common = gcd(rate, 16000)
        wave = resample_poly(wave, 16000 // common, rate // common)
    pcm = (np.clip(wave, -1, 1) * 32767).astype('<i2').tobytes()
    request = Request(endpoint.rstrip('/') + '/transcribe?sample_rate=16000&start_ms=0',
                      data=pcm, method='POST', headers={'Content-Type': 'application/octet-stream'})
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    if not isinstance(result.get('text'), str):
        raise ValueError('ASR returned no transcript; intended text cannot replace failed ASR')
    return {'text': result['text'], 'audio_sha256': audio['sha256'], 'source': 'actual_audio_asr'}


_FALLBACK_QUEUES: dict[tuple[str, ...], object] = {}
_FALLBACK_LOCK = threading.Lock()


def _get_fallback_queue(endpoints: list[str]):
    from .tts_router import AtomicTTSQueue
    import random
    key = tuple(str(e).rstrip('/') for e in endpoints if str(e).strip())
    with _FALLBACK_LOCK:
        q = _FALLBACK_QUEUES.get(key)
        if q is None:
            # Randomize initial cursor per subprocess so standalone invocations don't all hit slot 0
            rotated = list(key)
            if rotated:
                offset = random.randrange(len(rotated))
                rotated = rotated[offset:] + rotated[:offset]
            q = AtomicTTSQueue(rotated)
            _FALLBACK_QUEUES[key] = q
        return q


async def synthesize_dedicated(http, endpoint, request, audit, *, fallback_endpoints=None):
    """Synthesize via atomic least-queued router or dynamically across all healthy TTS endpoints."""
    import httpx
    from . import openai_retry as maas_retry
    from .tts_router import read_cached_tts_receipt, wait_cpfs_audio_ready

    dest = Path(request['destination']).resolve()
    cached = await asyncio.to_thread(read_cached_tts_receipt, dest, request)
    if cached is not None:
        audit({'attempt': 0, 'status': 'ok', 'cached': True})
        return cached

    base_delays = maas_retry.DELAYS if maas_retry.enabled() else (1, 2, 4, 8, 12, 16)
    pool_list = [str(e).rstrip('/') for e in (fallback_endpoints or []) if str(e).strip()]
    queue_sel = _get_fallback_queue(pool_list) if len(pool_list) > 1 else None
    use_router = bool(endpoint and (not pool_list or str(endpoint).rstrip('/') not in pool_list))
    tried: set[str] = set()
    max_tries = max(len(base_delays) + 1, min(12, len(pool_list) + 2))

    for attempt in range(1, max_tries + 1):
        claimed_from_queue = False
        if use_router:
            target_ep = str(endpoint).rstrip('/')
        elif queue_sel is not None:
            if len(tried) >= len(queue_sel.endpoints):
                tried.clear()
            target_ep = queue_sel.claim(excluded=tried)
            tried.add(target_ep)
            claimed_from_queue = True
        else:
            target_ep = str(endpoint).rstrip('/')

        failed = False
        try:
            response = await http.post(target_ep + '/synthesize', json=request)
            response.raise_for_status()
        except (httpx.HTTPStatusError, httpx.TransportError) as error:
            failed = True
            status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            # If the driver router socket is unreachable (e.g. standalone replay), switch immediately to direct 28-worker queue
            if use_router and status is None and queue_sel is not None:
                use_router = False
            invalid_audio = False
            if status == 400:
                try:
                    detail = error.response.json().get('error')
                except (ValueError, AttributeError):
                    detail = None
                invalid_audio = isinstance(detail, str) and ('InvalidAudio' in detail)
            retry = attempt < max_tries and (status is None or status in (408, 429) or status >= 500 or invalid_audio)
            audit({'attempt': attempt, 'endpoint': target_ep, 'status': 'failed', 'http_status': status,
                   'will_retry': retry, 'error_type': 'invalid_audio' if invalid_audio else type(error).__name__})
            if not retry:
                raise
            delay = 0.2 if (queue_sel is not None and not use_router and attempt <= len(pool_list)) else base_delays[min(attempt - 1, len(base_delays) - 1)]
            await asyncio.sleep(delay)
            continue
        finally:
            if claimed_from_queue and queue_sel is not None:
                queue_sel.release(target_ep, failed=failed)

        value = response.json()
        expected_sha = value.get('audio_sha256')
        visible = bool(expected_sha) and await asyncio.to_thread(wait_cpfs_audio_ready, dest, expected_sha, timeout=6.0)
        if (value.get('status') != 'ok' or value.get('utterance_id') != request['utterance_id']
                or Path(value.get('path', '')).resolve() != dest or value.get('frames', 0) <= 0
                or not visible):
            if attempt < max_tries:
                audit({'attempt': attempt, 'endpoint': target_ep, 'status': 'failed', 'error_type': 'ReceiptMismatch', 'will_retry': True})
                await asyncio.sleep(0.5)
                continue
            raise ValueError('CosyVoice receipt does not match the requested waveform')
        audit({'attempt': attempt, 'endpoint': value.get('routed_endpoint', target_ep), 'status': 'ok'})
        return value


class SpeechClient:
    def __init__(self, config, *, voice_key):
        self.config, self.voice_key = config, voice_key

    async def user_audio(self, text):
        if self.config.get('transport') == 'benchmark_synthesize_v1':
            import importlib.util
            import sys
            import httpx
            endpoints = list(self.config.get('tts_endpoints') or [])
            router_ep = self.config.get('tts_router_endpoint')
            primary_ep = router_ep or (endpoints[0] if endpoints else self.config['tts_endpoint'])
            ident = 'utterance-' + canonical_hash([text, self.voice_key])
            destination = Path(self.config['audio_root']) / (ident + '.wav')
            def audit(row):
                from .io import append
                append(destination.with_suffix('.retry.jsonl'), {**row, 'at': time.time()})
            async with httpx.AsyncClient(timeout=float(self.config.get('request_timeout_seconds', 1200)),
                                         trust_env=False) as client:
                if uses_gander_talker(self.config) or router_ep or len(endpoints) > 1:
                    value = await synthesize_dedicated(
                        client, primary_ep,
                        {'text': text, 'voice_key': self.voice_key, 'utterance_id': ident,
                         'destination': str(destination)},
                        audit,
                        fallback_endpoints=endpoints,
                    )
                else:
                    helper = Path(self.config['benchmark_tts_helper'])
                    name = '_grl_canonical_tts_' + sha256_file(helper)[:16]
                    if name not in sys.modules:
                        spec = importlib.util.spec_from_file_location(name, helper)
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        sys.modules[name] = module
                    value = await sys.modules[name].synthesize_with_retry(
                        client, primary_ep,
                        {'text': text, 'voice_key': self.voice_key, 'utterance_id': ident,
                         'destination': str(destination)},
                        audit,
                    )
            return {**value, 'sha256': value['audio_sha256']}
        return await asyncio.to_thread(post_json, self.config['tts_endpoint'].rstrip('/') + '/tts',
                                       {'text': text, 'voice_key': self.voice_key},
                                       timeout=float(self.config.get('request_timeout_seconds', 600)))

    async def transcribe(self, audio):
        return await asyncio.to_thread(recognize, audio, self.config['asr_endpoint'])


class CosyVoiceWorker:
    """Reuse the proven CosyVoice3 vLLM worker, retaining failed WAV evidence."""
    def __init__(self, config):
        self.config = config
        self.root = Path(config['audio_root']).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = (self.root / config.get('worker_log_name', 'cosyvoice-worker.log')).open('a')
        self.lock = threading.Lock()
        command = [config['python'], config['worker_script'], 'worker',
                   '--output', str(self.root), '--en-prompt-meta', config['en_prompt_meta'],
                   '--zh-prompt-meta', config['zh_prompt_meta'],
                   '--gpu-memory-utilization', str(config.get('gpu_memory_utilization', .35))]
        env = dict(os.environ, TTS_RANDOM_SEED=str(config['seed']), PYTHONNOUSERSITE='1')
        # CosyVoice/vLLM uses its proven Transformers overlay in this child
        # only. The policy and SFT trainer retain their pinned environment.
        env.update({str(key): str(value) for key, value in config.get('env_vars', {}).items()})
        cache_root = config.get('compiler_cache_root')
        if cache_root:
            private_cache = str(Path(cache_root) / str(os.getpid()))
            env['TRITON_CACHE_DIR'] = private_cache + '/triton'
            env['TORCHINDUCTOR_CACHE_DIR'] = private_cache + '/inductor'
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, bufsize=1, env=env)
        result = self.receive()
        if result.get('status') != 'ready':
            raise RuntimeError('CosyVoice worker did not become ready')

    def receive(self):
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError('CosyVoice process ended; inspect retained worker log')
            if line.startswith('@@COSYVOICE_TTS_JSON@@'):
                return json.loads(line[len('@@COSYVOICE_TTS_JSON@@'):])
            self.log.write(line); self.log.flush()

    def synthesize(self, request):
        text, voice = request['text'], request['voice_key']
        identity = {'text': text, 'voice': voice, 'service_version': self.config['version'],
                    'seed': self.config['seed'], 'worker_sha256': sha256_file(self.config['worker_script'])}
        ident = 'utterance-' + canonical_hash(identity)
        path, receipt = self.root / (ident + '.wav'), self.root / (ident + '.json')
        with self.lock:
            if receipt.exists():
                value = read(receipt)
                if sha256_file(value['path']) != value['sha256']:
                    raise ValueError('Cached speech differs from immutable receipt')
                return value
            self.process.stdin.write(json.dumps({'utterance_id': ident, 'text': text,
                                                  'voice_key': voice}) + '\n')
            self.process.stdin.flush()
            result = self.receive()
            if result.get('utterance_id') != ident or result.get('status') not in {'saved', 'skipped'}:
                raise RuntimeError('CosyVoice synthesis failed; original evidence retained')
            import wave
            with wave.open(str(path)) as wav:
                if wav.getnframes() <= 0:
                    raise ValueError('CosyVoice returned empty speech')
                value = {'path': str(path), 'sha256': sha256_file(path),
                         'sample_rate': wav.getframerate(), 'identity': identity, 'service_receipt': result}
            write_new(receipt, value)
            return value


class CosyVoicePool:
    """Several independent vLLM children on the service's one reserved card."""
    def __init__(self, config):
        self.config = config
        count = config.get('workers', 1)
        if type(count) is not int or not 1 <= count <= 3:
            raise ValueError('CosyVoice workers must be an integer from one to three')
        budget = float(config.get('gpu_memory_utilization', .35))
        if not 0 < budget < 1 or count * budget > .9:
            raise ValueError('Combined CosyVoice vLLM memory budgets must not exceed 90% of one card')
        self.root = Path(config['audio_root']).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.locks = self.root / '.utterance-locks'
        self.locks.mkdir(exist_ok=True)
        self.available = queue.Queue()
        self.workers = []
        self.worker_sha256 = sha256_file(config['worker_script'])
        try:
            # Initialize sequentially so each child profiles stable free memory.
            for index in range(count):
                worker = CosyVoiceWorker({**config, 'worker_log_name': f'cosyvoice-worker-{index}.log'})
                self.workers.append(worker)
                self.available.put((index, worker))
        except BaseException:
            self.close()
            raise

    def health(self):
        alive = [worker.process.poll() is None for worker in self.workers]
        return {'status': 'ready' if all(alive) else 'failed',
                'workers': len(self.workers), 'available_workers': self.available.qsize(),
                'worker_pids': [worker.process.pid for worker in self.workers],
                'worker_alive': alive, 'backend': 'cosyvoice3_vllm',
                'gpu_memory_utilization_per_worker': self.config.get('gpu_memory_utilization', .35)}

    def synthesize(self, request):
        import fcntl
        identity = {'text': request['text'], 'voice': request['voice_key'],
                    'service_version': self.config['version'], 'seed': self.config['seed'],
                    'worker_sha256': self.worker_sha256}
        ident = 'utterance-' + canonical_hash(identity)
        receipt = self.root / (ident + '.json')
        started = time.monotonic()
        # Different utterances use different locks; duplicate utterances share
        # one synthesis and immutable receipt across workers and service restarts.
        with (self.locks / (ident + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if receipt.exists():
                value = read(receipt)
                if sha256_file(value['path']) != value['sha256']:
                    raise ValueError('Cached speech differs from immutable receipt')
                return value
            index, worker = self.available.get()
            acquired = time.monotonic()
            try:
                if worker.process.poll() is not None:
                    raise RuntimeError('CosyVoice worker exited; retained evidence must be inspected')
                value = worker.synthesize(request)
                print(json.dumps({'stage': 'tts_completed', 'worker': index,
                                  'utterance_id': ident, 'queue_seconds': acquired - started,
                                  'synthesis_seconds': time.monotonic() - acquired}), flush=True)
                return value
            finally:
                self.available.put((index, worker))

    def close(self):
        for worker in self.workers:
            if worker.process.poll() is None:
                worker.process.terminate()
        for worker in self.workers:
            try:
                worker.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                worker.process.kill()
                worker.process.wait(timeout=10)
            worker.log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18980)
    args = parser.parse_args()
    worker = CosyVoicePool(read(args.config)['speech']['cosyvoice'])
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            value = worker.health()
            data = json.dumps(value).encode()
            self.send_response(200 if value['status'] == 'ready' else 503)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)

        def do_POST(self):
            try:
                if self.path != '/tts':
                    raise ValueError('Unknown speech operation')
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4 * 1024 * 1024:
                    raise ValueError('Invalid speech request length')
                result = worker.synthesize(json.loads(self.rfile.read(size)))
                data, status = json.dumps(result, ensure_ascii=False).encode(), 200
            except Exception as error:
                data, status = json.dumps({'error_type': type(error).__name__, 'error': str(error)}).encode(), 400
            self.send_response(status); self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)
    try:
        ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    finally:
        worker.close()


if __name__ == '__main__':
    main()

"""TurnPolicy with the exact training audio frontend and a vLLM decoder.

Original prefix construction, validation, action parsing and generation-boundary
handling remain in TurnPolicy. Only its _generate backend is replaced.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import Future
import gc
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
import uuid

from .gander_talker import uses_gander_talker
from .io import read
from .policy import TurnPolicy
from .vllm_engine_worker import OWNER_KEY, receive, send, stop_owned


class EngineProcess:
    """Isolate vLLM's Transformers dependency from the pinned HF frontend."""
    def __init__(self, config, checkpoint, policy_version):
        settings = config.get('vllm', {})
        self.connection, child = socket.socketpair()
        self.connection.settimeout(float(settings.get('request_timeout', 1800)))
        env = dict(os.environ)
        overrides = settings.get('worker_env_vars', {})
        if 'CUDA_VISIBLE_DEVICES' in overrides:
            raise ValueError('vLLM must preserve the Ray-assigned device')
        env.update(overrides)
        slot = str(env.get('GRL_SERVICE_SLOT') or f'pid-{os.getpid()}')
        vllm_cache_base = Path(settings.get('cache_root') or env.get('VLLM_CACHE_ROOT') or (Path(config['run_root']) / 'cache' / 'vllm'))
        for key, default_dir in (
            ('TRITON_CACHE_DIR', vllm_cache_base / 'triton'),
            ('TORCHINDUCTOR_CACHE_DIR', vllm_cache_base / 'inductor'),
            ('TORCH_EXTENSIONS_DIR', vllm_cache_base / 'torch_ext'),
            ('VLLM_CACHE_ROOT', vllm_cache_base / 'vllm_root'),
        ):
            base = Path(env[key]) if env.get(key) else default_dir
            target = base if base.name == slot else (base / slot)
            target.mkdir(parents=True, exist_ok=True)
            env[key] = str(target)
        self.owner = uuid.uuid4().hex
        env[OWNER_KEY] = self.owner
        env['GANDER_RL_VLLM_PARENT_PID'] = str(os.getpid())
        root = str(Path(__file__).resolve().parents[1])
        env['PYTHONPATH'] = root + os.pathsep + env.get('PYTHONPATH', '')
        env['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        self.process = subprocess.Popen(
            [settings.get('python', sys.executable), '-m', 'grl.vllm_engine_worker', '--fd', str(child.fileno())],
            pass_fds=(child.fileno(),), env=env, cwd=root)
        child.close()
        self.closed = False
        try:
            send(self.connection, {'config': config, 'checkpoint': str(checkpoint),
                                  'tokenizer_path': config['initial_checkpoint'],
                                  'policy_version': policy_version})
            self.environment = receive(self.connection)
            if self.environment.get('status') != 'ready':
                raise RuntimeError('vLLM startup failed: ' + repr(self.environment))
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def generate_batch(self, items):
        if self.closed or self.process.poll() is not None:
            raise RuntimeError('vLLM worker is no longer running')
        request_id = uuid.uuid4().hex
        try:
            send(self.connection, {'operation': 'generate_batch', 'request_id': request_id, 'items': items})
            response = receive(self.connection)
            if response.get('request_id') != request_id:
                raise RuntimeError('Private vLLM response belongs to another batch')
        except BaseException:
            # A late response after a timeout must never be read as the next
            # request's tokens/logprobs. A failed transport is permanently closed.
            self.close()
            raise
        if response.get('status') != 'ok':
            raise RuntimeError('vLLM generation failed: ' + repr(response))
        return response['results']

    def close(self):
        if getattr(self, 'closed', True):
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
        finally:
            self.connection.close()
            # Covers SIGKILL/startup failures where the worker cannot run finally.
            stop_owned(self.owner)


class BatchDecoder:
    """One engine owner batches queued independent requests, preserving seeds."""
    def __init__(self, engine, *, maximum=8, wait_ms=10, timeout=1800):
        if not 1 <= maximum <= 32 or not 0 <= wait_ms <= 100:
            raise ValueError('Invalid vLLM batching limits')
        self.engine, self.maximum = engine, maximum
        self.wait_seconds, self.timeout = wait_ms / 1000, timeout
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, name='native-vllm-batcher', daemon=True)
        self.thread.start()

    def submit(self, item):
        future = Future()
        self.queue.put((item, future))
        return future.result(timeout=self.timeout)

    def _run(self):
        while True:
            first = self.queue.get()
            if first is None:
                return
            jobs = [first]
            deadline = time.monotonic() + self.wait_seconds
            while len(jobs) < self.maximum:
                try:
                    jobs.append(self.queue.get(timeout=max(0, deadline - time.monotonic())))
                except queue.Empty:
                    break
            try:
                results = self.engine.generate_batch([item for item, _ in jobs])
                if len(results) != len(jobs):
                    raise ValueError('vLLM batch result count differs from request count')
                for (_, future), result in zip(jobs, results):
                    future.set_result(result)
            except BaseException as error:
                for _, future in jobs:
                    future.set_exception(error)


class VLLMTurnPolicy(TurnPolicy):
    def __init__(self, config, *, checkpoint, policy_version, device='cuda:0'):
        if config['speech']['delivery_mode'] != 'text_direct':
            raise ValueError('Native vLLM rollout currently requires the approved text-direct delivery')
        super().__init__(config, checkpoint=checkpoint, policy_version=policy_version, device=device)
        import torch
        self.frontend_lock = threading.Lock()
        self.prefix_lock = threading.Lock()
        # Keep the *same objects and weights* used by the training frontend.
        # Only the duplicate HF decoder/head are released before vLLM starts.
        original = self.model.llm

        class EmbeddingFrontend(torch.nn.Module):
            def __init__(self, original):
                super().__init__()
                self.embedding = original.get_input_embeddings()
                self.config = original.config

            def get_input_embeddings(self):
                return self.embedding

            @property
            def dtype(self):
                return self.embedding.weight.dtype

            @property
            def device(self):
                return self.embedding.weight.device

            def forward(self, *args, **kwargs):
                raise RuntimeError('HF decoder was released; sampling must use vLLM')

        self.gander_talker = None
        if uses_gander_talker(config['speech']) and config['speech'].get('delivery_mode') != 'text_direct':
            from .gander_talker import GanderTalker
            self.gander_talker = GanderTalker(self.model, config['speech']['talker_checkpoint'],
                                             config['speech']['reference_audio'], self.device)
            # Teacher-force the sampled tokens through the same frozen version to recover
            # their actual hidden states. vLLM remains the only generator.
            self.generate_speech = True
        else:
            self.model.llm = EmbeddingFrontend(original).eval()
        del original
        gc.collect()
        torch.cuda.empty_cache()
        self.engine = EngineProcess(config, checkpoint, policy_version)
        options = config.get('vllm', {})
        self.decoder = BatchDecoder(self.engine, maximum=int(options.get('max_num_seqs', 8)),
                                    wait_ms=float(options.get('batch_wait_ms', 10)),
                                    timeout=float(options.get('request_timeout', 1800)))
        print(json.dumps({'stage': 'native_vllm_policy_ready', 'policy_version': policy_version,
                          'frontend_python': sys.executable,
                          'engine_environment': self.engine.environment}), flush=True)

    def prefix(self, request):
        with self.prefix_lock:
            return super().prefix(request)

    def _generate(self, prefix, seed, limit):
        import torch
        if limit != self.sampling['max_new_tokens']:
            raise ValueError('Generation budget differs from the pinned vLLM policy')
        with self.frontend_lock, torch.inference_mode():
            batch = self.batch(prefix)
            positions = batch['position_ids'][0]
            expected = torch.arange(len(prefix['input_ids']), device=positions.device)
            if not torch.equal(positions, expected) or not bool(batch['attention_mask'].all()):
                raise ValueError('Native vLLM requires the original contiguous, unpadded turn prefix')
            embeds = self.wrapper._build_inputs_embeds(batch)
            # CPU transfer preserves BF16 values and detaches rollout inference
            # only. Training still independently encodes the original audio.
            item = {'prefix': prefix, 'inputs_embeds': embeds[0].detach().cpu().contiguous(),
                    'seed': int(seed), 'policy_version': self.policy_version}
        result = self.decoder.submit(item)
        return result['token_ids'], result['old_logprobs'], result['stop_reason']

    def speak(self, request):
        with self.frontend_lock:
            return super().speak(request)

    def duplex_plan(self, request):
        if self.config.get('active_mode') != 'duplex':
            raise ValueError('This pool is not in duplex mode')
        from .duplex import build_plan
        with self.prefix_lock:
            return build_plan(request, self.tokenizer, self.config)

    def _duplex_generate(self, prefix, seed, limit, stop):
        import torch
        with self.frontend_lock, torch.inference_mode():
            embeds = self.wrapper._build_inputs_embeds(self.batch(prefix))
            item = {'prefix': prefix, 'inputs_embeds': embeds[0].detach().cpu().contiguous(),
                    'seed': int(seed), 'policy_version': self.policy_version,
                    'duplex_limit': limit, 'duplex_stop': stop}
        return self.decoder.submit(item)

    def duplex_sample(self, request):
        from .duplex import (next_prefix, LISTEN, SPEAK, INTERRUPT, TOOL_START,
                            CHUNK_EOS, TURN_EOS, UNIT_END)
        from .contracts import canonical_hash
        if self.config.get('active_mode') != 'duplex' or request['policy_version'] != self.policy_version:
            raise ValueError('Wrong duplex policy version or mode')
        plan = request['plan']
        if not 1 <= len(plan['units']) <= 128:
            raise ValueError('Unsupported duplex plan length')
        history, audios, bounds = list(plan['header']), [], []
        actions, text_ids, status = [], [], 'complete'
        backchannel = self.tokenizer.convert_tokens_to_ids('<|backchannel|>')
        for chunk, unit in enumerate(plan['units']):
            prefix = next_prefix(history, unit, audios, bounds)
            seed = int(canonical_hash([request['seed'], chunk])[:15], 16)
            if len(prefix['input_ids']) + 2048 > self.config['max_seq_length']:
                status = 'context_exhausted'; break
            first = self._duplex_generate(prefix, seed, 1, -1)
            ids, scores = list(first['token_ids']), list(first['old_logprobs'])
            if len(ids) != 1 or len(scores) != 1:
                raise RuntimeError('Decoder returned no usable duplex control token/logprob')
            if ids[0] in (SPEAK, backchannel, TOOL_START):
                suffix = dict(prefix, input_ids=prefix['input_ids'] + ids)
                continuation = self._duplex_generate(suffix, seed + 1,
                    2047 if ids[0] == TOOL_START else 10, CHUNK_EOS)
                ids += continuation['token_ids']; scores += continuation['old_logprobs']
                if ids[-1] != CHUNK_EOS:
                    status = 'invalid_chunk_termination'
                if ids[0] != TOOL_START and len([t for t in ids[1:] if t not in (TURN_EOS, CHUNK_EOS)]) > 8:
                    status = 'invalid_text_chunk_length'
                text_ids.extend(t for t in ids if t not in (SPEAK, backchannel, CHUNK_EOS, TURN_EOS))
            elif ids[0] not in (LISTEN, INTERRUPT):
                status = 'invalid_action_token'
            actions.append({'chunk': chunk, 'prefix': prefix, 'token_ids': ids, 'old_logprobs': scores})
            # Structural separators are masked, never included in sampled loss.
            history = prefix['input_ids'] + ids + [UNIT_END]
            audios, bounds = prefix['audio_inputs'], prefix['audio_bounds']
            if status != 'complete':
                break
            if request['source'] != 'interact' and (TURN_EOS in ids or ids[0] == TOOL_START):
                break
        else:
            if request['source'] != 'interact':
                status = 'answer_horizon_exhausted'
        return {'policy_version': self.policy_version, 'status': status, 'actions': actions,
                'text': self.tokenizer.decode(text_ids, skip_special_tokens=False)}


def serve(config, *, checkpoint, policy_version, host, port, device):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    policy = VLLMTurnPolicy(config, checkpoint=checkpoint, policy_version=policy_version, device=device)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            ready = policy.engine.process.poll() is None
            data = json.dumps({'status': 'ready' if ready else 'failed',
                               'policy_version': policy_version, 'backend': 'native_vllm_turn',
                               'gander_talker_tensors': getattr(policy.gander_talker, 'tensor_count', 0)}).encode()
            self.send_response(200 if ready else 503)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                value = json.loads(self.rfile.read(length))
                if self.path not in {'/prefix', '/sample', '/duplex_plan', '/duplex_sample', '/speak', '/teacher_edit'}:
                    raise ValueError('Unknown native vLLM policy operation')
                # Audio encoding is serialized, but decoding requests can batch.
                result = getattr(policy, self.path[1:])(value)
                data, status = json.dumps(result, ensure_ascii=False, allow_nan=False).encode(), 200
            except Exception as error:
                data, status = json.dumps({'error_type': type(error).__name__, 'error': str(error)}).encode(), 400
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    try:
        ThreadingHTTPServer((host, port), Handler).serve_forever()
    finally:
        policy.engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--policy-version', required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18960)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    config = read(args.config)
    serve(config, checkpoint=args.checkpoint or config['initial_checkpoint'],
          policy_version=args.policy_version, host=args.host, port=args.port, device=args.device)


if __name__ == '__main__':
    main()

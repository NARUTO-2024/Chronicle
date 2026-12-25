"""Private vLLM process: native prompt embeddings in, raw sampled tokens out.

The inherited socket is private to the rollout parent. No HTTP chat template,
audio processor, tool parser, or external input is used by this process.
"""
from __future__ import annotations

import argparse
import os
import pickle
import signal
import socket
import struct
import threading
import time
from pathlib import Path

OWNER_KEY = 'GANDER_RL_VLLM_OWNER'


def _receive_exact(connection, count):
    chunks = bytearray()
    while len(chunks) < count:
        chunk = connection.recv(min(count - len(chunks), 8 * 1024 * 1024))
        if not chunk:
            raise EOFError('Private vLLM socket closed')
        chunks.extend(chunk)
    return chunks


def receive(connection):
    length, = struct.unpack('!Q', _receive_exact(connection, 8))
    if not 0 < length <= 8 * 1024**3:
        raise ValueError('Invalid private vLLM frame size')
    # Only the local parent can write to this inherited socketpair.
    return pickle.loads(_receive_exact(connection, length))


def send(connection, value):
    payload = pickle.dumps(value, protocol=5)
    connection.sendall(struct.pack('!Q', len(payload)))
    connection.sendall(payload)


def owned_processes(owner):
    result = {}
    marker = (OWNER_KEY + '=' + owner).encode()
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if marker in (entry / 'environ').read_bytes().split(b'\0'):
                ticks = (entry / 'stat').read_text().rsplit(')', 1)[1].split()[19]
                result[int(entry.name)] = ticks
        except (OSError, IndexError):
            pass
    return result


def stop_owned(owner):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, ticks in owned_processes(owner).items():
            if owned_processes(owner).get(pid) != ticks:
                continue
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fd', type=int, required=True)
    args = parser.parse_args()
    owner = os.environ[OWNER_KEY]
    parent = int(os.environ['GANDER_RL_VLLM_PARENT_PID'])
    connection = socket.socket(fileno=args.fd)

    def guard():
        while os.getppid() == parent:
            time.sleep(0.5)
        stop_owned(owner)
        os._exit(1)

    threading.Thread(target=guard, daemon=True).start()

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        from .vllm_native_plugin import NativeVLLMEngine
        initial = receive(connection)
        engine_options = initial['config'].get('vllm', {}).get('engine_options', {})
        engine = NativeVLLMEngine(initial['config'], checkpoint=initial['checkpoint'],
                                  tokenizer_path=initial['tokenizer_path'],
                                  policy_version=initial['policy_version'], **engine_options)
        import sys
        import torch
        import transformers
        import vllm
        send(connection, {'status': 'ready', 'pid': os.getpid(), 'python': sys.executable,
                          'torch': torch.__version__, 'transformers': transformers.__version__,
                          'vllm': vllm.__version__})
        while True:
            request = receive(connection)
            if request.get('operation') == 'close':
                break
            if request.get('operation') != 'generate_batch':
                raise ValueError('Unknown private engine operation')
            try:
                result = engine.generate_batch(request['items'])
                send(connection, {'status': 'ok', 'request_id': request['request_id'], 'results': result})
            except Exception as error:
                send(connection, {'status': 'error', 'request_id': request.get('request_id'), 'error_type': type(error).__name__,
                                  'error': str(error)})
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        try:
            send(connection, {'status': 'error', 'error_type': type(error).__name__,
                              'error': str(error)})
        except OSError:
            pass
        raise
    finally:
        stop_owned(owner)
        connection.close()


if __name__ == '__main__':
    main()

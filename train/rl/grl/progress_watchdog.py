"""Operational no-progress deadline for every launched rollout in one RL run.

Runs independently of the controller, including already imported runtimes.
Only the owning runtime gets one SIGINT; its existing finalizers and controller
retain evidence, clean owned containers, and retry/skip the failed attempt.
No simulator prompt, reward, model input, or benchmark source is changed.
"""
from __future__ import annotations

import argparse
import asyncio
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import time
from urllib.request import urlopen

from .io import append, read, write_new
from .runtime import ROOT, atomic

VERSION = 'rollout-no-progress-v1'
TIMEOUT = 1200
POLL_SECONDS = 15
ACTIVE_STATUSES = {None, 'preparing', 'collecting'}
PROGRESS_FILES = (
    # Each generation attempt is recorded after /sample returns and before /speak starts.
    'initial_state.json', 'audio_events.jsonl', 'decisions.jsonl', 'generation_attempts.jsonl',
    'action_intents.jsonl', 'public_delivery_events.jsonl',
    'attempt/public_dialogue.jsonl', 'multitask/public_dialogue.jsonl',
)
PROGRESS_EVENTS = {
    'user_delivery', 'user_input_delivered', 'trusted_turn_bound',
    'frontend_request', 'frontend_response', 'public_reply',
    'frontend_tool_call', 'frontend_tool_result', 'worker_tool_call',
    'worker_tool_result', 'backend_result', 'frontend_context_received',
    'delivery_acknowledged', 'backend_context_received', 'business_tool_call', 'business_tool_result',
}
BACKEND_METHODS = {
    'thread/started', 'turn/started', 'turn/completed',
    'item/started', 'item/completed', 'item/tool/call',
    'item/tool/requestUserInput', 'item/commandExecution/requestApproval',
    'item/fileChange/requestApproval',
}
BACKEND_DELTAS = {
    'item/reasoning/textDelta', 'item/reasoning/summaryTextDelta',
    'item/agentMessage/delta', 'item/commandExecution/outputDelta',
    'item/fileChange/outputDelta',
}


def maybe_read(path):
    try:
        return read(path)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ESTALE):
            return None
        raise


def event_is_progress(row):
    kind = row.get('event_type', row.get('event'))
    if kind in PROGRESS_EVENTS:
        return True
    if kind != 'backend_appserver_event':
        return False
    message = row.get('message') or {}
    method = message.get('method')
    if method in BACKEND_METHODS:
        return True
    return method in BACKEND_DELTAS and bool((message.get('params') or {}).get('delta'))


def trace_progress(path, cursor=None):
    """Read complete appended records only; polling/transport chatter is ignored."""
    cursor = dict(cursor or {'offset': 0, 'last_at': 0, 'event_type': None})
    try:
        stat = path.stat()
    except FileNotFoundError:
        return cursor
    identity = [stat.st_dev, stat.st_ino]
    if cursor.get('identity', identity) != identity or stat.st_size < cursor['offset']:
        cursor = {'offset': 0, 'last_at': 0, 'event_type': None}
    cursor['identity'] = identity
    with path.open('rb') as stream:
        stream.seek(cursor['offset'])
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line or not line.endswith(b'\n'):
                cursor['offset'] = start
                break
            row = json.loads(line)
            if event_is_progress(row):
                at = row.get('timestamp')
                if isinstance(at, (int, float)) and math.isfinite(at) and at > cursor['last_at']:
                    cursor.update(last_at=at, event_type=row.get('event_type', row.get('event')),
                                  event_id=row.get('event_id'))
    return cursor


def observe(attempt, *, now=None, cursor=None, launch=None):
    """Heartbeat mtimes, wait counters, API starts and in-flight flags are NOT progress.

    Real backend token/tool output counts even without a public reply. A pending
    simulator/TTS/model request cannot suspend this independent wall-clock limit.
    """
    attempt = Path(attempt)
    now = time.time() if now is None else now
    if (attempt / 'PROCESS_FINISHED.json').exists():
        return {'state': 'finished', 'attempt': str(attempt)}, cursor
    if launch is None:
        launch = read(attempt / 'REMOTE_LAUNCH.json')
    status = maybe_read(attempt / 'status.json') or {}
    state = maybe_read(attempt / 'attempt/state.json') or {}
    phase = status.get('status')
    if phase not in ACTIVE_STATUSES:
        return {'state': 'finalizing', 'attempt': str(attempt), 'node': launch['node'],
                'pid': launch['pid'], 'phase': phase, 'phase_at': status.get('at')}, cursor
    sources = {'process_started': float(launch['at'])}
    native_at = state.get('last_progress_at')
    if isinstance(native_at, (int, float)) and math.isfinite(native_at):
        sources['native_semantic_progress'] = native_at
    for name in PROGRESS_FILES:
        path = attempt / name
        if path.exists() and path.stat().st_size:
            sources[name] = path.stat().st_mtime
    # State/native progress does not expose private backend execution; its real
    # output is inspected separately, never injected into the user simulator.
    trace = attempt / 'multitask/trace.jsonl' if (attempt / 'multitask').is_dir() else attempt / 'attempt/private_trace/events.jsonl'
    cursor = trace_progress(trace, cursor)
    if cursor['last_at']:
        sources['backend_and_frontend_events'] = cursor['last_at']
    last_at = max(sources.values())
    if last_at > now + 60:
        raise ValueError('Progress timestamp is in the future; verify node clock')
    result = {'state': 'active', 'attempt': str(attempt), 'node': launch['node'],
              'pid': launch['pid'], 'phase': phase or 'starting',
              'last_progress_at': last_at, 'idle_seconds': max(0, now-last_at),
              'sources': sources, 'last_event': {k: cursor.get(k) for k in ['event_type', 'event_id']},
              'heartbeat_at': status.get('at'),
              'actual_user_inputs': status.get('actual_user_inputs'),
              'public_frontend_messages': status.get('public_frontend_messages'),
              'task_statuses': status.get('task_statuses'),
              'simulator_activity': state.get('simulator_activity'),
              'pending_delivery': bool(state.get('pending_delivery'))}
    return result, cursor


def due(observation, timeout=TIMEOUT):
    return observation['state'] == 'active' and observation['idle_seconds'] >= timeout


def validate_policy(policy_path):
    policy_path = Path(policy_path).resolve()
    policy = read(policy_path)
    root = Path(policy['run_root']).resolve()
    if not root.is_relative_to(ROOT / 'runs') or policy_path.parent != root / 'progress_watchdog':
        raise ValueError('Watchdog must be pinned to one RL run')
    if policy['version'] != VERSION or not isinstance(policy['timeout_seconds'], int) or policy['timeout_seconds'] <= 0:
        raise ValueError('Unexpected progress deadline contract')
    if not 1 <= policy['poll_seconds'] <= 60:
        raise ValueError('Polling interval must be between 1 and 60 seconds')
    config_path = Path(policy['config_path'])
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != policy['config_sha256']:
        raise ValueError('Training config changed since watchdog registration')
    config = read(config_path)
    if policy['timeout_seconds'] != config.get('rollout', {}).get('no_progress_seconds', TIMEOUT):
        raise ValueError('Watchdog deadline differs from the run configuration')
    if Path(config['run_root']).resolve() != root:
        raise ValueError('Policy and config run differ')
    return policy, config


def open_verified_process(attempt, launch, node):
    """Stable pidfd plus host/boot/complete argv check; never signal a reused PID."""
    if socket.gethostname() != node['hostname']:
        raise ValueError('Wrong Docker host')
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != node['boot_id']:
        raise ValueError('Docker host boot changed')
    argv = launch['argv']
    for flag, expected in [('--output', str(attempt)), ('--node', node['name'])]:
        if argv[argv.index(flag) + 1] != expected:
            raise ValueError('Launch receipt does not match target')
    if ['-m', 'grl.runtime'] != argv[argv.index('-m'):argv.index('-m')+2] or '--execute' not in argv:
        raise ValueError('Target is not an executed rollout runtime')
    pid = int(launch['pid'])
    if pid <= 1:
        raise ValueError('Unsafe PID')
    fd = os.pidfd_open(pid)
    try:
        proc = Path('/proc') / str(pid)
        command = [x.decode() for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
        if command[1:] != argv[1:] or Path(command[0]).name not in {'python', 'python3', 'python3.12'}:
            raise ValueError('PID argv differs from launch receipt')
        fields = dict(line.split(':', 1) for line in (proc / 'status').read_text().splitlines() if ':' in line)
        if not int(fields['SigCgt'], 16) & 2 or int(fields['SigIgn'], 16) & 2:
            raise ValueError('Runtime has no graceful SIGINT handler')
        return fd
    except BaseException:
        os.close(fd)
        raise


def interrupt_attempt(policy_path, attempt):
    """Remote one-shot command; rechecks progress on the owning node before SIGINT."""
    from .docker_nodes import load_nodes
    policy, config = validate_policy(policy_path)
    root = Path(policy['run_root'])
    timeout = policy.get('timeout_seconds', TIMEOUT)
    attempt = Path(attempt).resolve()
    relative = attempt.relative_to(root)
    if len(relative.parts) != 4 or not all(part.startswith(prefix) for part, prefix in zip(
            relative.parts, ('batch-', 'sample-', 'branch-', 'attempt-'))):
        raise ValueError('Target is not a rollout attempt')
    if (attempt / 'NO_PROGRESS_SIGNAL_INTENT.json').exists():
        return {'status': 'already_requested', 'attempt': str(attempt)}
    observation, _ = observe(attempt)
    if not due(observation, timeout):
        return {'status': 'not_due', 'observation': observation}
    launch = read(attempt / 'REMOTE_LAUNCH.json')
    node = next(n for n in load_nodes(config) if n['name'] == launch['node'])
    fd = open_verified_process(attempt, launch, node)
    try:
        # Re-read full durable evidence, including progress racing the remote RPC.
        observation, _ = observe(attempt)
        if not due(observation, timeout):
            return {'status': 'progress_resumed', 'observation': observation}
        intent = {'at': time.time(), 'version': VERSION, 'reason_code': 'rollout_no_progress_timeout',
                  'timeout_seconds': timeout, 'observation': observation, 'signal': 'SIGINT',
                  'scope': 'one runtime PID; native finalization and existing retry policy',
                  'training_controller_interrupted': False, 'changes_rewards': False}
        try:
            write_new(attempt / 'NO_PROGRESS_SIGNAL_INTENT.json', intent)
        except FileExistsError:
            return {'status': 'already_requested', 'attempt': str(attempt)}
        write_new(attempt / 'NO_PROGRESS_TIMEOUT.json', {
            **intent, 'status': 'error', 'error_type': 'RolloutNoProgressTimeout',
            'native_cancellation_label': 'controller_interrupted',
            'retry_policy': 'existing technical_retries; exhausted branch excluded, other groups retained'})
        signal.pidfd_send_signal(fd, signal.SIGINT)
        receipt = {'at': time.time(), 'status': 'signal_sent', 'node': launch['node'],
                   'pid': launch['pid'], 'signals_sent': 1, 'signal': 'SIGINT', 'attempt': str(attempt)}
        write_new(attempt / 'NO_PROGRESS_SIGNAL_SENT.json', receipt)
        return receipt
    finally:
        os.close(fd)


def scan(root, cursors, finished):
    active, errors, handled = [], [], []
    for launch in sorted(Path(root).glob('batch-*/sample-*/branch-*/attempt-*/REMOTE_LAUNCH.json')):
        attempt = launch.parent
        key = str(attempt)
        if key in finished:
            continue
        try:
            observation, cursor = observe(attempt, cursor=cursors.get(key))
            if observation['state'] == 'finished':
                finished.add(key)
                cursors.pop(key, None)
                if (attempt / 'NO_PROGRESS_SIGNAL_INTENT.json').exists():
                    handled.append({'attempt': key, 'process_finished': read(attempt / 'PROCESS_FINISHED.json')})
                continue
            cursors[key] = cursor
            observation['signal_requested'] = (attempt / 'NO_PROGRESS_SIGNAL_INTENT.json').exists()
            active.append(observation)
        except Exception as error:
            # A partial/unreadable file never authorizes a signal or takes down
            # monitoring of the other 31 attempts.
            errors.append({'attempt': key, 'error_type': type(error).__name__})
    return active, errors, handled


async def dispatch_due(policy_path, nodes, observations):
    from .docker_nodes import mcp_launch
    gate = asyncio.Semaphore(6)
    async def one(observation):
        node = next(n for n in nodes if n['name'] == observation['node'])
        command = shlex.join(['/usr/local/bin/python3', '-B', str(ROOT / 'infra/progress_watchdog_entry.py'),
                              'signal', '--policy', str(policy_path), '--attempt', observation['attempt']])
        async with gate:
            result = await mcp_launch(node, command)
        return {'at': time.time(), 'attempt': observation['attempt'], 'result': result}
    return await asyncio.gather(*(one(o) for o in observations))


def parent_status(policy):
    if not policy.get('parent_ray_job'):
        return None
    with urlopen(policy['ray_dashboard'].rstrip('/') + '/api/jobs/' + policy['parent_ray_job'], timeout=10) as response:
        return json.load(response)['status']


def preflight(policy_path, name):
    """Read-only connection/identity check; does not create task containers."""
    from .docker_nodes import load_nodes
    _, config = validate_policy(policy_path)
    node = next(n for n in load_nodes(config) if n['name'] == name)
    hostname = socket.gethostname()
    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if hostname != node['hostname'] or boot_id != node['boot_id']:
        raise ValueError('Docker node identity changed')
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('Stable process signalling unavailable')
    return {'status': 'ready', 'node': name, 'hostname': hostname, 'boot_id': boot_id,
            'version': VERSION, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'signals_sent': 0, 'docker_operations': 0}


def monitor(policy_path, *, execute=False, once=False):
    from .docker_nodes import load_nodes
    policy, config = validate_policy(policy_path)
    root = Path(policy['run_root'])
    directory = Path(policy_path).parent
    nodes = load_nodes(config)
    cursors, finished, transport_attempts = {}, set(), {}
    with (directory / 'monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous_parent = None
        while True:
            began = time.monotonic()
            active, errors, handled = scan(root, cursors, finished)
            try:
                previous_parent = parent_status(policy)
            except Exception as error:
                errors.append({'component': 'ray_status', 'error_type': type(error).__name__})
            candidates = [o for o in active if due(o, policy['timeout_seconds']) and not o['signal_requested']
                          and time.time()-transport_attempts.get(o['attempt'], 0) >= 90]
            status = {'at': time.time(), 'pid': os.getpid(), 'hostname': socket.gethostname(),
                      'version': VERSION, 'mode': 'execute' if execute else 'observe_only',
                      'timeout_seconds': policy['timeout_seconds'], 'poll_seconds': policy['poll_seconds'],
                      'nodes': [n['name'] for n in nodes], 'parent_job_status': previous_parent,
                      'completed_attempts_seen': len(finished), 'active_attempts': active,
                      'due_count': len(candidates), 'errors': errors}
            atomic(directory / 'status.json', status)
            for event in handled:
                append(directory / 'events.jsonl', {'at': time.time(), 'event': 'attempt_finalized', **event})
            if execute and candidates:
                for observation in candidates:
                    transport_attempts[observation['attempt']] = time.time()
                # Remote helper's exclusive intent prevents repeat signals even
                # if MCP loses its response or the monitor process restarts.
                for result in asyncio.run(dispatch_due(policy_path, nodes, candidates)):
                    append(directory / 'events.jsonl', {'event': 'timeout_dispatch', **result})
                    print(json.dumps({'event': 'timeout_dispatch', 'attempt': result['attempt'],
                                      'transport_status': result['result']['status']}), flush=True)
            if once or (previous_parent in {'SUCCEEDED', 'FAILED', 'STOPPED'} and not active):
                return status
            time.sleep(max(.1, policy['poll_seconds']-(time.monotonic()-began)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['monitor', 'signal', 'preflight'])
    parser.add_argument('--policy', required=True)
    parser.add_argument('--attempt')
    parser.add_argument('--node')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.command == 'signal':
        if not args.attempt:
            parser.error('--attempt is required for signal')
        result = interrupt_attempt(args.policy, args.attempt)
    elif args.command == 'preflight':
        if not args.node:
            parser.error('--node is required for preflight')
        result = preflight(args.policy, args.node)
    else:
        result = monitor(args.policy, execute=args.execute, once=args.once)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

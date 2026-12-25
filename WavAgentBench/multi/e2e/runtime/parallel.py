"""Three live sample slots per host, with a global benchmark-before-training gate."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import ROOT, read, save

PLAN = ROOT / 'parallel_plan.json'


def processes():
    rows = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / 'cmdline').read_bytes().decode().split('\0')
            script = next((s for s in args if s in {str(ROOT / n) for n in ('collect.py', 'batch.py', 'parallel.py')}), None)
            if script:
                rows.append({'pid': int(p.name), 'script': Path(script).name, 'args': args})
        except (OSError, UnicodeError):
            pass
    return rows


def argument(row, name):
    a = row['args']
    return a[a.index(name) + 1] if name in a else None


def active_collectors(plan, node):
    roots = [Path(p['output']) / node for p in plan['phases']]
    found = []
    for row in processes():
        if row['script'] != 'collect.py' or not argument(row, '--output'):
            continue
        out = Path(argument(row, '--output'))
        if any(out.is_relative_to(r) for r in roots):
            found.append({'pid': row['pid'], 'sample': argument(row, '--sample'), 'output': str(out)})
    return found


def latest(phase, node, sample):
    folder = Path(phase['output']) / node / sample
    attempts = sorted(p for p in folder.glob('attempt-*') if p.is_dir())
    result = read(attempts[-1] / 'summary.json') if attempts and (attempts[-1] / 'summary.json').exists() else None
    return attempts, result


def complete(result):
    return bool(result and result.get('status') == 'record_complete' and
                result.get('coverage', {}).get('satisfied'))


def phase_progress(phase):
    counts = Counter()
    for node, samples in phase['nodes'].items():
        for sample in samples:
            attempts, result = latest(phase, node, sample)
            counts['complete' if complete(result) else 'failed' if result else
                   'started' if attempts else 'pending'] += 1
    return dict(counts)


def choose_phase(plan):
    for phase in plan['phases']:
        if phase_progress(phase).get('complete', 0) != phase['total']:
            return phase
    return None


def candidates(phase, node, active, maximum):
    busy = {a['sample'] for a in active}
    priority_targets = phase.get('priority_retry_attempts', {})
    options = []
    for index, sample in enumerate(phase['nodes'][node]):
        attempts, result = latest(phase, node, sample)
        if sample in busy or complete(result) or len(attempts) >= maximum:
            continue
        # A requested retry gets the next free slot once. After that attempt
        # starts, normal ordering resumes so one failure cannot starve others.
        priority = len(attempts) < priority_targets.get(sample, 0)
        options.append((0 if priority else 1, len(attempts), index, sample))
    return [s for _, _, _, s in sorted(options)]


def make_plan():
    old = read(ROOT / 'plan.json')
    train = read(ROOT / 'training/manifest.json')['records']
    nodes = {n: [] for n in old['nodes']}
    for i, row in enumerate(train):
        nodes[f'node{i % 4 + 1}'].append(row['sample_id'])
    value = {'processes_per_node': 3, 'total_parallel': 12, 'max_attempts': 6,
        'models': old['models'], 'phases': [
            {'name': 'benchmark', 'manifest': str(ROOT / 'manifest.json'),
             'output': old['output'], 'nodes': old['nodes'], 'total': 119},
            {'name': 'training', 'manifest': str(ROOT / 'training/manifest.json'),
             'output': str(ROOT / 'runs/training500_20261119'), 'nodes': nodes, 'total': 500,
             'ready_file': str(ROOT / 'training/runtime_ready.json')}],
        'barrier': 'All 119 benchmark trajectories must be record_complete before any training launch.'}
    if PLAN.exists() and read(PLAN) != value:
        raise ValueError('An existing parallel plan differs; preserve and review it first')
    save(PLAN, value)
    print({'slots_per_node': 3, 'total_slots': 12, 'phases': [119, 500]})


def launch(node, replace=False):
    from environment_gate import require_ready
    require_ready()
    plan = read(PLAN)
    root = Path(plan['phases'][0]['output']) / node
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'parallel_launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = [p for p in processes() if p['script'] == 'parallel.py' and
                    'work' in p['args'] and argument(p, '--node') == node]
        if existing and not replace:
            print({'node': node, 'already_running': [p['pid'] for p in existing]})
            return
        stopped = []
        for row in existing:
            os.kill(row['pid'], signal.SIGTERM)
            stopped.append(row['pid'])
        for row in processes():
            if row['script'] == 'batch.py' and 'work' in row['args'] and argument(row, '--node') == node:
                # Only the queue manager: child collectors continue and are adopted below.
                os.kill(row['pid'], signal.SIGTERM)
                stopped.append(row['pid'])
        with (root / 'parallel.log').open('ab') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'parallel.py'), 'work', '--node', node],
                stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        record = {'node': node, 'pid': child.pid, 'replaced_managers': stopped,
                  'preserved_collectors': active_collectors(plan, node), 'at': time.time()}
        save(root / 'parallel_launch.json', record)
        print(record)


def work(node):
    from environment_gate import require_ready
    require_ready()
    plan = read(PLAN)
    root = Path(plan['phases'][0]['output']) / node
    children = {}
    with (root / 'worker.lock').open('a') as manager_lock:
        fcntl.flock(manager_lock, fcntl.LOCK_EX)
        while True:
            for pid, child in list(children.items()):
                if child.poll() is not None:
                    out = Path(child.args[child.args.index('--output') + 1])
                    if not (out / 'summary.json').exists():
                        save(out / 'summary.json', {'sample_id': child.args[child.args.index('--sample') + 1],
                            'status': 'technical_failed', 'coverage': {'satisfied': False},
                            'error': {'type': 'CollectorProcessExit', 'returncode': child.returncode},
                            'finished_at': time.time(), 'evidence_preserved': True})
                    children.pop(pid)
            phase = choose_phase(plan)
            active = active_collectors(plan, node)
            report = {'node': node, 'pid': os.getpid(), 'at': time.time(),
                'phase': phase['name'] if phase else 'complete', 'capacity': plan['processes_per_node'],
                'active': active, 'progress': {p['name']: phase_progress(p) for p in plan['phases']}}
            save(root / 'parallel_status.json', report)
            if phase is None and not active:
                return
            if not phase or (phase.get('ready_file') and not Path(phase['ready_file']).exists()):
                time.sleep(10)
                continue
            for sample in candidates(phase, node, active, plan['max_attempts']):
                if len(active) >= plan['processes_per_node']:
                    break
                folder = Path(phase['output']) / node / sample
                folder.mkdir(parents=True, exist_ok=True)
                with (folder / 'launch.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    active = active_collectors(plan, node)
                    if len(active) >= plan['processes_per_node'] or sample in {a['sample'] for a in active}:
                        continue
                    attempts, result = latest(phase, node, sample)
                    if complete(result):
                        continue
                    if attempts and result is None:
                        save(attempts[-1] / 'orphaned.json', {'at': time.time(),
                            'reason': 'No matching local collector process; original evidence preserved.'})
                    number = max([int(p.name.split('-')[1]) for p in attempts] or [0]) + 1
                    out = folder / ('attempt-%02d' % number)
                    with out.with_suffix('.log').open('ab') as log:
                        child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'collect.py'),
                            '--manifest', phase['manifest'], '--sample', sample, '--output', str(out)],
                            stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
                    children[child.pid] = child
                    record = {'pid': child.pid, 'sample': sample, 'output': str(out), 'at': time.time(),
                              'phase': phase['name']}
                    save(folder / 'parallel_launch.json', record)
                    active.append(record)
            report.update(active=active, at=time.time())
            if not active:
                report['status'] = 'waiting_global_barrier_or_retry_limit'
            save(root / 'parallel_status.json', report)
            time.sleep(10)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['plan', 'launch', 'work'])
    p.add_argument('--node', choices=['node1', 'node2', 'node3', 'node4'])
    p.add_argument('--replace-manager', action='store_true')
    args = p.parse_args()
    if args.mode == 'plan':
        make_plan()
    elif not args.node:
        p.error('--node is required')
    elif args.mode == 'launch':
        launch(args.node, replace=args.replace_manager)
    else:
        work(args.node)

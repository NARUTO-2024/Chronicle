"""One persistent queue per dedicated Docker host; one episode per subprocess."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from common import ROOT, read, save


def create_plan():
    rows = read(ROOT / 'manifest.json')['records']
    # Spread domains and sources across all hosts; preserve both original splits.
    rows = sorted(rows, key=lambda r: (r['environment_kind'] == 'swe_polybench_native', r['sample_id']))
    nodes = {f'node{i+1}': [] for i in range(4)}
    pilots = ['mt-19f53d4afa9b52607f8c7a42', 'mt-02d9155d35abbe376aef82c6',
              'mt-379d16a6a411286261684788', 'mt-ac5541e0e62aa5b19e9e510b']
    for i, sample in enumerate(pilots):
        nodes[f'node{i+1}'].append(sample)
    for i, row in enumerate(r for r in rows if r['sample_id'] not in pilots):
        nodes[f'node{i % 4 + 1}'].append(row['sample_id'])
    output = ROOT / 'runs/collection_20261119'
    save(ROOT / 'plan.json', {'output': str(output), 'nodes': nodes, 'models': {
         'user_simulator': 'qwen3.8-max', 'frontend': 'qwen3.8-max', 'backend': 'qwen3.8-max'},
         'primary': 'scripts/aliyun.py', 'fallback': 'scripts/qwen3-flash.py',
         'processes_per_node': 1, 'total': len(rows)})
    print({k: len(v) for k, v in nodes.items()})


def main(args):
    if args.mode == 'plan':
        return create_plan()
    plan = read(ROOT / 'plan.json')
    output = Path(plan['output'])
    node_dir = output / args.node
    node_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == 'launch':
        with (node_dir / 'worker.log').open('ab') as log:
            command = [sys.executable, '-u', '-B', __file__, 'work', '--node', args.node]
            if args.limit:
                command += ['--limit', str(args.limit)]
            if args.retry_failed:
                command += ['--retry-failed']
            if args.wait_existing:
                command += ['--wait-existing']
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        save(node_dir / 'launch.json', {'pid': child.pid, 'node': args.node, 'at': time.time()})
        print({'node': args.node, 'pid': child.pid})
        return
    with (node_dir / 'worker.lock').open('a') as lock:
        if args.wait_existing:
            save(node_dir / 'queued_launch.json', {'pid': os.getpid(), 'status': 'waiting_for_previous_worker'})
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait_existing else fcntl.LOCK_NB))
        completed, held, processed = [], [], 0
        rows = {r['sample_id']: r for r in read(ROOT / 'manifest.json')['records']}
        for sample in plan['nodes'][args.node]:
            runtime = read(ROOT / 'configs/runtime.json')
            if ':banking_knowledge:' in rows[sample]['source_identity'] and not runtime.get('banking_retrieval_variant'):
                held.append(sample)
                save(node_dir / 'held.json', {'reason': 'native_banking_embedding_configuration', 'samples': held})
                continue
            attempts = sorted((node_dir / sample).glob('attempt-*'))
            attempts = [p for p in attempts if p.is_dir()]
            run = attempts[-1] if attempts else node_dir / sample / 'attempt-01'
            if (run / 'summary.json').exists():
                result = read(run / 'summary.json')
                if result['status'] == 'record_complete' or not args.retry_failed:
                    completed.append(sample)
                    continue
                run = node_dir / sample / ('attempt-%02d' % (len(attempts) + 1))
            if run.exists():
                save(node_dir / 'status.json', {'status': 'needs_explicit_resume', 'sample': sample,
                                               'existing_attempt_preserved': True})
                return
            if args.limit and processed >= args.limit:
                break
            run.parent.mkdir(parents=True, exist_ok=True)
            with run.with_suffix('.log').open('ab') as log:
                child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'collect.py'),
                    '--sample', sample, '--output', str(run)], stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                save(node_dir / 'status.json', {'status': 'running', 'sample': sample, 'pid': os.getpid(),
                     'episode_pid': child.pid, 'completed': completed, 'at': time.time()})
                code = child.wait()
            processed += 1
            if code != 0 or not (run / 'summary.json').exists():
                save(node_dir / 'status.json', {'status': 'worker_error', 'sample': sample, 'exit_code': code})
                return
            completed.append(sample)
        save(node_dir / 'status.json', {'status': 'complete' if not args.limit else 'pilot_complete',
             'completed': completed, 'held': held, 'at': time.time()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['plan', 'launch', 'work'])
    parser.add_argument('--node', choices=['node1', 'node2', 'node3', 'node4'])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--wait-existing', action='store_true')
    main(parser.parse_args())

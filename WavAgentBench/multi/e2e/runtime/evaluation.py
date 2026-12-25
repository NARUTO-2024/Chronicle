"""Fresh benchmark-only evaluation queues and continuous-score aggregation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

from common import ROOT, BENCH, DOCKER, read, save, sha, bootstrap
from inference.config import RUN, MODEL, CHECKPOINT, TRAIN


def make_plan(root, node_ip, nodes, refresh=False):
    if len(nodes) != 4 or len(set(nodes)) != 4:
        raise ValueError('Specify four distinct Docker nodes for four inference workers')
    manifest = read(ROOT / 'manifest.json')
    records = manifest['records']
    assert len(records) == 119 and all(not r['sample_id'].startswith('train-') for r in records)
    old_plan = read(ROOT / 'parallel_plan.json')
    deferred_file = Path(old_plan['deferred_samples'])
    deferred_source = read(deferred_file)
    # Only the four previously authorized image deferrals remain deferred. The
    # two old coverage failures get fresh predictions with the new checkpoint.
    deferred_text = json.dumps(deferred_source)
    deferred = [r['sample_id'] for r in records if r['sample_id'] in deferred_text
                and read(Path(r['directory']) / 'environment.json')['kind'] == 'swe_polybench_native']
    original = next(p for p in old_plan['phases'] if p['name'] == 'benchmark')['nodes']
    assignments, used = {n: [] for n in nodes}, set()
    # Preserve the earlier environment allocation where possible.
    for old_node, new_node in zip(original, nodes):
        for ident in original[old_node]:
            if ident not in deferred:
                assignments[new_node].append(ident)
                used.add(ident)
    for row in records:
        ident = row['sample_id']
        if ident not in used and ident not in deferred:
            assignments[min(assignments, key=lambda n: len(assignments[n]))].append(ident)
    with (TRAIN / 'data/multitask_398.jsonl').open() as stream:
        training_system = json.loads(next(stream))['turns'][0]['text']
    bindings = {str(ROOT / 'manifest.json'): sha(ROOT / 'manifest.json')}
    for row in records:
        bindings.update({str(p): sha(p) for p in Path(row['directory']).glob('*.json')})
    code = [*ROOT.glob('*.py'), *(ROOT / 'inference').glob('*.py'), *(ROOT / 'prompts').glob('*.md')]
    bindings.update({str(p): sha(p) for p in code})
    tts_root = BENCH / 'paper-benchamark/gpt_live_codex_e2e_20261120/shared_tts_multitask4744'
    private_nodes = read(ROOT / 'configs/nodes.private.json')['nodes']
    plan = {'model': MODEL, 'checkpoint': str(CHECKPOINT), 'node_ip': node_ip,
        'dataset_role': 'benchmark', 'total': len(records), 'active': len(records) - len(deferred),
        'deferred_images': deferred, 'nodes': assignments, 'root': str(root.resolve()),
        'manifest': str(ROOT / 'manifest.json'), 'bindings': bindings,
        'system_prompt': training_system, 'worker_count': 4, 'samples_per_worker': 1,
        'metrics': ['native_task_score', 'interaction_experience', 'all_input_turn_score'],
        'main_interaction_metric': False, 'user_audio': True, 'assistant_history': 'text',
        'frontend_output': 'thinker_text', 'backend': 'qwen3.8-max', 'simulator': 'qwen3.8-max',
        'tts_output_root': str(tts_root), 'tts_policy': 'reuse_existing_eight_services',
        'docker_endpoints': {n['name']: n['url'] for n in private_nodes}}
    target = root / 'evaluation_plan.json'
    if target.exists() and read(target) != plan:
        if not refresh or any((root / name).exists() for name in ('samples', 'preflight', 'workers')):
            raise ValueError('Changed plan can only be refreshed before any environment/evaluation worker starts')
        archive = root / 'plan_history' / str(time.time_ns())
        archive.mkdir(parents=True)
        shutil.copy2(target, archive / target.name)
        if (root / 'frontend_configs').exists():
            shutil.copytree(root / 'frontend_configs', archive / 'frontend_configs')
    save(target, plan)
    for index, node in enumerate(nodes):
        save(root / 'frontend_configs' / (node + '.json'), {'model': MODEL, 'checkpoint': str(CHECKPOINT),
            'thinker_endpoint': f'http://{node_ip}:{20440+index}',
            'tts_endpoints': [f'http://{node_ip}:{20210+2*index+j}' for j in range(2)],
            'tts_output_root': str(tts_root), 'system_prompt': training_system})
    return plan


def verify_bindings(plan):
    for path, expected in plan['bindings'].items():
        if sha(path) != expected:
            raise ValueError('Evaluation input/code changed: ' + path)


def historical_validation(job, image_id):
    """Reuse a passed original probe only for identical input files and image."""
    from environment_gate import digest
    config = read(ROOT / 'configs/environment_check.json')
    base = Path(config['output'])
    ident = job['row']['sample_id']
    for proof in sorted(base.glob('node*/samples/benchmark/' + ident + '/attempt-*/result.json')):
        previous = read(proof)
        source_job = proof.parent.with_suffix('.job.json')
        if not source_job.exists() or previous.get('status') != 'passed' or previous.get('image_id') != image_id:
            continue
        original = read(source_job)
        if (previous.get('job_digest') == digest(original) and original.get('reference') == job['reference']
                and original.get('bindings') == job['bindings']):
            return {'path': str(proof), 'sha256': sha(proof),
                    'job_path': str(source_job), 'job_sha256': sha(source_job)}
    return None


def preflight(root, node):
    bootstrap()
    from check_environments import reference, load_image, execute_probe
    from environment_gate import digest
    plan = read(root / 'evaluation_plan.json')
    verify_bindings(plan)
    rows = {r['sample_id']: r for r in read(plan['manifest'])['records']}
    directory = root / 'preflight' / node
    directory.mkdir(parents=True, exist_ok=True)
    state = {'node': node, 'plan_sha256': sha(root / 'evaluation_plan.json'), 'status': 'checking', 'receipts': {}}
    from environment import Docker
    state['docker_id'] = Docker(directory)('info', '--format', '{{.ID}}').strip()
    save(directory / 'status.json', state)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(plan['nodes'][node])
        deadline = time.monotonic() + 12 * 3600
        while pending:
          deferred = []
          for ident in pending:
            row = rows[ident]
            job = {'row': row, 'reference': reference(row),
                   'bindings': {str(p): sha(p) for p in Path(row['directory']).glob('*.json')}}
            parent = directory / 'samples' / ident
            previous = sorted(parent.glob('attempt-*/result.json'))
            path = previous[-1] if previous else None
            result = read(path) if path else {}
            if not (result.get('status') == 'passed' and result.get('job_digest') == digest(job)
                    and result.get('docker_id') == state['docker_id']):
                cache = directory / 'images' / digest(job['reference'])[:16]
                cache.mkdir(parents=True, exist_ok=True)
                attempt = parent / ('attempt-%02d' % (len(previous) + 1))
                path = attempt / 'result.json'
                try:
                    info = load_image(job['reference'], cache, local_only=True)
                    proof = historical_validation(job, info['Id'])
                    if proof:
                        result = {'status': 'passed', 'job_digest': digest(job),
                            'docker_id': state['docker_id'], 'image_id': info['Id'],
                            'mode': 'reused_original_validation_identical_inputs_and_image',
                            'original_validation': proof, 'finished': time.time()}
                        save(path, result)
                    else:
                        result = execute_probe(job, attempt)
                except FileNotFoundError as exc:
                    if not str(exc).startswith('Awaiting local image/archive:'):
                        raise
                    state.setdefault('waiting_local_images', {})[ident] = job['reference']
                    deferred.append(ident)
                    save(directory / 'status.json', state)
                    continue
                except Exception as exc:
                    result = {'status': 'failed', 'job_digest': digest(job), 'docker_id': state['docker_id'],
                              'error_type': type(exc).__name__, 'error': str(exc)}
                    save(path, result)
            state['receipts'][ident] = {'path': str(path), 'sha256': sha(path), 'status': result['status']}
            state.get('waiting_local_images', {}).pop(ident, None)
            save(directory / 'status.json', state)
          pending = deferred
          if pending:
            if time.monotonic() > deadline:
                raise TimeoutError('Local image import exceeded 12 hours')
            time.sleep(20)
        state['status'] = 'passed' if all(r['status'] == 'passed' for r in state['receipts'].values()) else 'failed'
        save(directory / 'status.json', state)
    return state


def require_ready(root, plan):
    verify_bindings(plan)
    for node, ids in plan['nodes'].items():
        state = read(root / 'preflight' / node / 'status.json')
        if (state.get('status') != 'passed' or state.get('plan_sha256') != sha(root / 'evaluation_plan.json')
                or set(state['receipts']) != set(ids)):
            raise RuntimeError('Full environment preflight incomplete: ' + node)
        for proof in state['receipts'].values():
            if proof['status'] != 'passed' or sha(proof['path']) != proof['sha256']:
                raise RuntimeError('Environment receipt invalid')
    ready = read(root / 'SERVICES_READY.json')
    if ready['checkpoint'] != str(CHECKPOINT) or len(ready['workers']) != 4:
        raise RuntimeError('Four checkpoint-4744 workers are not ready')
    for worker in ready['workers']:
        if plan.get('tts_policy') == 'dedicated_four_services':
            index = worker['index']
            expected = [f"http://{plan['node_ip']}:{20510+index}"]
            node = list(plan['nodes'])[index]
            actual = read(root / 'frontend_configs' / (node + '.json'))['tts_endpoints']
            if ready.get('tts_policy') != plan['tts_policy'] or worker['tts_endpoints'] != expected or actual != expected:
                raise RuntimeError('Dedicated TTS endpoint binding mismatch')
            with urllib.request.urlopen(expected[0] + '/health', timeout=10) as response:
                if json.load(response).get('status') != 'ready':
                    raise RuntimeError('Dedicated TTS service is not ready')
        with urllib.request.urlopen(worker['thinker_endpoint'] + '/health', timeout=10) as response:
            health = json.load(response)
        if health.get('status') != 'ready' or health.get('checkpoint') != str(CHECKPOINT):
            raise RuntimeError('Inference worker health/checkpoint mismatch')
    if plan.get('skip_model_smoke'):
        skipped = read(root / 'MODEL_SMOKE_SKIPPED.json')
        if skipped.get('checkpoint') != str(CHECKPOINT) or skipped.get('smoke_passed') is not False:
            raise RuntimeError('Explicit smoke-skip receipt mismatch')
        return
    smoke = read(root / 'SHARED_TTS_SMOKE_PASSED.json')
    if smoke['checkpoint'] != str(CHECKPOINT):
        raise RuntimeError('Shared TTS inference smoke has not passed')


def launch(root, node):
    folder = root / 'workers' / node
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = folder / 'launch.json'
        if previous.exists():
            record = read(previous)
            cmd = Path('/proc') / str(record['pid']) / 'cmdline'
            if record['host'] == socket.gethostname() and cmd.exists() and b'evaluation.py' in cmd.read_bytes():
                return record
        with (folder / 'driver.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'evaluation.py'),
                'driver', '--root', str(root), '--node', node], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        record = {'node': node, 'pid': child.pid, 'host': socket.gethostname(), 'at': time.time()}
        save(previous, record)
        return record


def driver(root, node):
    folder = root / 'workers' / node
    with (folder / 'driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if read(root / 'evaluation_plan.json').get('model') == 'gpt-live-1':
                from live_evaluation import work as live_work
                live_work(root, node)
                return
            save(folder / 'status.json', {'state': 'preflight', 'pid': os.getpid()})
            state = preflight(root, node)
            if state['status'] != 'passed':
                raise RuntimeError('Environment checks failed; retained evidence requires recovery')
            plan = read(root / 'evaluation_plan.json')
            deadline = time.monotonic() + 12 * 3600
            while True:
                try:
                    require_ready(root, plan)
                    break
                except (FileNotFoundError, RuntimeError, OSError) as exc:
                    save(folder / 'status.json', {'state': 'waiting_for_global_gate', 'reason': str(exc)})
                    if time.monotonic() > deadline:
                        raise TimeoutError('Global environment/model readiness gate exceeded 12 hours') from exc
                    time.sleep(15)
            work(root, node)
        except Exception as exc:
            save(folder / 'status.json', {'state': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
            raise


def work(root, node):
    plan = read(root / 'evaluation_plan.json')
    require_ready(root, plan)
    folder = root / 'workers' / node
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for ident in plan['nodes'][node]:
            destination = root / 'samples' / ident / 'attempt-01'
            if (destination / 'summary.json').exists():
                continue  # A model failure is a result, never automatically resample it.
            if destination.exists():
                raise RuntimeError('Unfinished attempt requires explicit recovery: ' + str(destination))
            destination.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, '-u', '-B', str(ROOT / 'collect.py'), '--sample', ident,
                '--output', str(destination), '--manifest', plan['manifest'],
                '--frontend-config', str(root / 'frontend_configs' / (node + '.json'))]
            with destination.with_suffix('.log').open('a') as log:
                child = subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
                save(folder / 'status.json', {'sample_id': ident, 'pid': child.pid, 'started_at': time.time(), 'state': 'running'})
                code = child.wait()
            if code or not (destination / 'summary.json').exists():
                raise RuntimeError('Sample process failed without finalized results: ' + ident)
        save(folder / 'status.json', {'state': 'complete', 'finished_at': time.time()})


def aggregate(root):
    rows = []
    for path in sorted((root / 'samples').glob('*/attempt-01/summary.json')):
        value = read(path)
        value['source'] = str(path)
        rows.append(value)
    result = {'total_scripts': 119, 'finished': len(rows), 'groups': {}}
    for domain in ('ALL', 'code', 'general'):
        selected = [r for r in rows if domain == 'ALL' or r['domain'] == domain]
        native = [r['native_evaluation'].get('task_score', r['native_evaluation'].get('score'))
            for r in selected if r['status'] != 'technical_failed'
            if (r.get('native_evaluation') or {}).get('status') == 'ok'
            and type(r['native_evaluation'].get('task_score', r['native_evaluation'].get('score'))) in (int, float)]
        experience = {}
        for category in ('ACKNOWLEDGEMENT', 'EXPLANATION', 'RESOLUTION', 'ALL'):
            items = [(r.get('interaction_experience') or {}).get(category, {}) for r in selected]
            count = sum(i.get('count', 0) for i in items)
            experience[category] = {'count': count,
                'mean': sum(i['mean'] * i['count'] for i in items if i.get('count')) / count if count else None}
        turns = [t for r in selected for t in (r.get('turn_evaluation') or {}).get('turns', [])]
        from turn_scoring import summarize
        result['groups'][domain] = {'finished': len(selected), 'native_scored': len(native),
            'native_task_score_mean': sum(native) / len(native) if native else None,
            'native_fully_passed': sum(s == 1 for s in native), 'experience': experience,
            'experience_errors': sum((r.get('interaction_experience') or {}).get('errors', 0) for r in selected),
            'turns': summarize(turns), 'technical_failed': sum(r['status'] == 'technical_failed' for r in selected),
            'model_failed': sum(r['status'] == 'collection_failed' for r in selected),
            'coverage_incomplete': sum(r['status'] == 'coverage_incomplete' for r in selected)}
    save(root / 'metrics.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['plan', 'preflight', 'work', 'aggregate', 'launch', 'driver'])
    parser.add_argument('--root', type=Path, default=RUN)
    parser.add_argument('--node')
    parser.add_argument('--nodes', nargs=4, default=['node1', 'node2', 'node3', 'node4'])
    parser.add_argument('--node-ip', default='10.20.6.13')
    parser.add_argument('--refresh-unstarted-plan', action='store_true')
    args = parser.parse_args()
    if args.command == 'plan':
        value = make_plan(args.root, args.node_ip, args.nodes, args.refresh_unstarted_plan)
        print(json.dumps({k: value[k] for k in ('total', 'active', 'deferred_images')}))
    elif args.command == 'aggregate':
        print(json.dumps(aggregate(args.root), ensure_ascii=False))
    else:
        os.environ['DOCKER_HOST'] = 'unix:///var/docker/proxy/docker-proxy.sock'
        os.environ['PATH'] = str(DOCKER.parent) + os.pathsep + os.environ['PATH']
        if args.command == 'launch':
            print(json.dumps(launch(args.root, args.node)))
        elif args.command == 'driver':
            driver(args.root, args.node)
        elif args.command == 'preflight':
            preflight(args.root, args.node)
        else:
            work(args.root, args.node)

"""Four independent Docker queues for native GPT-Live multi-task evaluation."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from common import BENCH, ROOT, bootstrap, read, save, sha
from evaluation import historical_validation, verify_bindings

BASELINE = ROOT / 'paper-benchamark/gander4744_vllm_20261121'
LIVE_BASE = BENCH / 'paper-benchamark/gpt_live_codex_e2e_20261120'
RUN = ROOT / 'paper-benchamark/gpt_live_native_4docker_20261124'


def plan(root, ip):
    from check_environments import reference
    original = read(BASELINE / 'evaluation_plan.json')
    rows = {r['sample_id']: r for r in read(ROOT / 'manifest.json')['records']}
    nodes = {name: list(ids) for name, ids in original['nodes'].items()}
    inventory = read(root / 'deferred_image_inventory.json')
    archives = read(ROOT / 'runs/shared_image_archives/index.json')
    deferred = []
    for ident in original['deferred_images']:
        available = [n for n in nodes if ident in inventory[n] or reference(rows[ident]) in archives]
        if available:
            nodes[min(available, key=lambda n: len(nodes[n]))].append(ident)
        else:
            deferred.append(ident)
    scheduled = [i for ids in nodes.values() for i in ids]
    if sorted(scheduled + deferred) != sorted(rows) or len(rows) != 119:
        raise ValueError('Queue does not exactly cover the multi-task benchmark')
    bank = ROOT / 'data/chitchat_nodes.json'
    if set(read(bank)['samples']['benchmark_multi']) != set(rows):
        raise ValueError('Incomplete benchmark conversational node bank')
    paths = {ROOT / 'manifest.json', bank, root / 'deferred_image_inventory.json',
             *ROOT.glob('*.py'), *(ROOT / 'prompts').glob('*.md'),
             *(BENCH / 'gpt_live_eval/gpt_live_eval').glob('*.py'),
             BENCH / 'gpt_live_eval/assets/manifest.json', BENCH / 'prompts/turn_based_judge_v2.txt'}
    for row in rows.values():
        paths.update(Path(row['directory']).glob('*.json'))
    urls = [f'http://{ip}:{20210+i}' for i in range(12)]
    conf = dict(model='gpt-live-1', backend='gpt-6-sol', harness='native-codex-app-server',
                user_simulator='qwen3.8-max', input='continuous-TTS-audio',
                public_output='native-audio-and-public-transcript', tts_endpoints=urls,
                tts_output_root=str(LIVE_BASE / ('user_audio_' + root.name)))
    for node in nodes:
        save(root / 'frontend_configs' / (node + '.json'), conf)
    value = dict(model=conf['model'], backend=conf['backend'], harness=conf['harness'],
                 user_simulator=conf['user_simulator'], manifest=str(ROOT / 'manifest.json'),
                 nodes=nodes, total=len(rows), active=len(scheduled), deferred_images=deferred,
                 samples_per_worker=1, main_interaction_metric=False,
                 metrics=['native_task_score', 'interaction_experience', 'all_input_turn_score'],
                 tts_ready=str(LIVE_BASE / 'tts/multi_live_tts12_20261124/SERVICES_READY.json'),
                 bindings={str(p): sha(p) for p in sorted(paths)})
    path = root / 'evaluation_plan.json'
    if path.exists() and read(path) != value:
        raise RuntimeError('An existing Live plan differs; keep its results in their original run')
    save(path, value)
    return value


def image_receipt(root, node, row, daemon_id):
    from check_environments import reference, load_image, execute_probe
    from environment_gate import digest
    ident = row['sample_id']
    job = dict(row=row, reference=reference(row),
               bindings={str(p): sha(p) for p in Path(row['directory']).glob('*.json')})
    folder = root / 'preflight' / node / ident
    folder.mkdir(parents=True, exist_ok=True)
    image = load_image(job['reference'], folder, local_only=True)
    old = read(BASELINE / 'preflight' / node / 'status.json')
    entry = old['receipts'].get(ident)
    if entry and sha(entry['path']) == entry['sha256']:
        proof = read(entry['path'])
        if (proof.get('status') == 'passed' and proof.get('job_digest') == digest(job)
                and proof.get('image_id') == image['Id'] and proof.get('docker_id') == daemon_id):
            save(folder / 'receipt.json', dict(status='passed', image_id=image['Id'], docker_id=daemon_id,
                                              prior_receipt=entry['path'], prior_sha256=entry['sha256']))
            return
    previous = historical_validation(job, image['Id'])
    if previous:
        save(folder / 'receipt.json', dict(status='passed', image_id=image['Id'],
                                          docker_id=daemon_id, original_validation=previous))
        return
    result = execute_probe(job, folder / ('probe-' + str(time.time_ns())))
    save(folder / 'receipt.json', result)
    if result['status'] != 'passed':
        raise RuntimeError('Native environment check failed: ' + ident)


def wait_for_speech(plan, config):
    path = Path(plan['tts_ready'])
    while not path.is_file():
        time.sleep(5)
    workers = read(path)['workers']
    if set(w['url'] for w in workers) != set(config['tts_endpoints']):
        raise RuntimeError('TTS deployment and the evaluation plan have different endpoints')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in config['tts_endpoints']:
        with opener.open(url + '/health', timeout=10) as response:
            info = json.load(response)
        if info.get('status') != 'ready' or info.get('model', {}).get('model') != 'Fun-CosyVoice3-0.5B-2512':
            raise RuntimeError('Unexpected TTS service at ' + url)


def work(root, node):
    from environment import Docker
    bootstrap()
    plan = read(root / 'evaluation_plan.json')
    verify_bindings(plan)
    rows = {r['sample_id']: r for r in read(plan['manifest'])['records']}
    folder = root / 'workers' / node
    folder.mkdir(parents=True, exist_ok=True)
    config_path = root / 'frontend_configs' / (node + '.json')
    config = read(config_path)
    daemon = Docker(folder)('info', '--format', '{{.ID}}').strip()
    def state(phase, **fields):
        save(folder / 'status.json', dict(node=node, state=phase, driver_pid=os.getpid(),
                                         docker_id=daemon, at=time.time(), **fields))
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = False
        for ident in plan['nodes'][node]:
            attempt = root / 'samples' / ident / 'attempt-01'
            if (attempt / 'summary.json').exists():
                continue
            if attempt.exists():
                raise RuntimeError('Unfinished sample retained for recovery: ' + ident)
            state('checking_sample_image', sample_id=ident)
            image_receipt(root, node, rows[ident], daemon)
            if not ready:
                state('waiting_for_tts', sample_id=ident)
                wait_for_speech(plan, config)
                ready = True
            attempt.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, '-u', '-B', str(ROOT / 'collect.py'), '--sample', ident,
                       '--manifest', plan['manifest'], '--output', str(attempt),
                       '--frontend-config', str(config_path), '--score-turns']
            with attempt.with_suffix('.log').open('a') as log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                state('running', sample_id=ident, sample_pid=process.pid)
                code = process.wait()
            if code or not (attempt / 'summary.json').is_file():
                raise RuntimeError('Sample exited without finalized evidence: ' + ident)
            result = read(attempt / 'summary.json')
            if result['status'] == 'technical_failed' and not (attempt / 'public_dialogue.jsonl').is_file():
                raise RuntimeError('Technical failure before any dialogue: ' + ident + ' ' + str(result.get('error')))
        state('complete')
        from evaluation import aggregate
        with (root / 'aggregate.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            aggregate(root)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--node-ip', required=True)
    parser.add_argument('--root', type=Path, default=RUN)
    args = parser.parse_args()
    value = plan(args.root.resolve(), args.node_ip)
    print({n: len(ids) for n, ids in value['nodes'].items()})

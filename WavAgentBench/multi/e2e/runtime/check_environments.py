"""Load every scheduled image, boot every native task, then open the collection gate.

No model interaction occurs in a probe. Only probe-owned containers are removed,
after a native snapshot; images and all evidence stay available. Failed probes
are stopped and retained. The independent real rollout is an additional gate.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
from common import ROOT, BENCH, bootstrap, read, save, sha, Trace
from environment_gate import CONFIG, digest, files_current, gate


def reference(row):
    source = Path(row['directory'])
    if row.get('dataset_role') == 'training':
        return read(source / 'training_record.json')['sandbox_evidence']['image_id']
    env = read(source / 'environment.json')
    if env['kind'] == 'tau3_native':
        from environment import TAU_IMAGE
        return TAU_IMAGE
    if env['kind'] == 'swe_polybench_native':
        return 'ghcr.io/timesler/swe-polybench.eval.x86_64.' + env['instance_id'].lower() + ':v1.1'
    return env['image']


def make_plan(output):
    source_plan = ROOT / 'parallel_plan.json'
    schedule = read(source_plan)
    paths = {source_plan, ROOT / 'training/image_archives.json', ROOT / 'configs/runtime.json'}
    paths.update(ROOT.glob('*.py'))
    paths.update((ROOT / 'prompts').glob('*.md'))
    runtime_digest = digest({str(p): sha(p) for p in sorted(paths)})
    nodes, unique = defaultdict(list), set()
    for phase in schedule['phases']:
        paths.add(Path(phase['manifest']))
        records = {r['sample_id']: r for r in read(phase['manifest'])['records']}
        for node, ids in phase['nodes'].items():
            for sample in ids:
                row = records[sample]
                inputs = {p for p in Path(row['directory']).glob('*.json') if p.is_file()}
                if row.get('source_path'):
                    inputs.add(Path(row['source_path']))
                bindings = {str(p): sha(p) for p in sorted(inputs)}
                paths.update(inputs)
                ref = reference(row)
                unique.add(ref)
                nodes[node].append({'key': phase['name'] + '/' + sample, 'phase': phase['name'],
                    'row': row, 'reference': ref, 'bindings': bindings, 'runtime_digest': runtime_digest})
    plan = {'samples': sum(map(len, nodes.values())), 'unique_images': len(unique),
        'nodes': dict(nodes), 'bindings': {str(p): sha(p) for p in sorted(paths)},
        'scope': 'load image, native initialization, actor tools, native acceptance assets, snapshot',
        'collection_schedule': str(source_plan)}
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'plan.json'
    if path.exists() and read(path) != plan:
        raise ValueError('Preserve the previous plan; choose a new output for changed inputs')
    save(path, plan)
    save(CONFIG, {'plan': str(path), 'plan_digest': digest(plan), 'output': str(output),
        'start_after_pass': True, 'authorized_by': 'Load and check every image/environment before collection',
        'live_validation': str(ROOT / 'runs/revalidation_20261120/live_retail')})
    print(json.dumps({'samples': plan['samples'], 'unique_images': len(unique),
        'per_node': {n: len(jobs) for n, jobs in nodes.items()}, 'output': str(output)}))


def load_image(ref, directory, local_only=False):
    from environment import Docker, image_lock, image, TAU_IMAGE
    docker = Docker(directory)
    with image_lock(ref):
        existing = json.loads(docker('image', 'inspect', ref, check=False) or '[]')
        if existing:
            return existing[0]
        archive_index = ROOT / 'runs/shared_image_archives/index.json'
        archives = read(archive_index) if archive_index.exists() else {}
        if ref in archives:
            archive = archives[ref]
            if Path(archive['path']).stat().st_size != archive['bytes']:
                raise ValueError('Shared Docker archive size changed')
            docker('load', '-i', archive['path'], timeout=1800)
            info = json.loads(docker('image', 'inspect', ref))[0]
            if info['Id'] != archive['image_id']:
                raise ValueError('Shared Docker archive image identity differs')
            return info
        if ref.startswith('sha256:'):
            archive = read(ROOT / 'training/image_archives.json')[ref]
            if Path(archive['path']).stat().st_size != archive['bytes']:
                raise ValueError('Frozen training image archive size changed')
            docker('load', '-i', archive['path'], timeout=1800)
        elif ref == TAU_IMAGE:
            if local_only:
                raise FileNotFoundError('Awaiting local image/archive: ' + ref)
            return image(docker, ref)
        else:
            # Use the already pinned host-side importer: the host registry route
            # can work even when the remote daemon repeatedly stalls on GHCR.
            receipt = read(BENCH / 'environments/helpers/skopeo_receipt.json')
            for name, proof in receipt['artifacts'].items():
                if sha(BENCH / name) != proof['sha256']:
                    raise ValueError('Pinned image importer dependency changed')
            exe = BENCH / receipt['executable']
            if sha(exe) != receipt['sha256']:
                raise ValueError('Pinned image importer changed')
            source = 'docker://' + ref
            expected_id = None
            # Fresh Docker hosts can reuse the original verified registry
            # layers on the shared disk instead of downloading them again.
            for status in sorted((ROOT / 'runs/registry_cache_20261120').glob('node*/*/status.json')):
                cached = read(status)
                layout = status.parent / 'oci'
                if (cached.get('reference') == ref and cached.get('status') in
                        {'downloaded_verified', 'loaded_verified'} and (layout / 'index.json').is_file()):
                    manifest = status.parent / 'original_manifest.json'
                    if 'sha256:' + sha(manifest) != cached['manifest_digest']:
                        raise ValueError('Cached original manifest changed')
                    expected_id = read(manifest)['config']['digest']
                    if expected_id != cached['image_id']:
                        raise ValueError('Cached image identity differs')
                    source = 'oci:' + str(layout) + ':original'
                    save(directory / 'local_registry_source.json', {'receipt': str(status),
                        'manifest_digest': cached['manifest_digest'], 'expected_image_id': expected_id})
                    break
            if local_only and source.startswith('docker://'):
                raise FileNotFoundError('Awaiting local image/archive: ' + ref)
            with (directory / 'image_import.log').open('w') as log:
                result = subprocess.run([str(exe), 'copy', '--retry-times', '3',
                    source, 'docker-daemon:' + ref], stdout=log,
                    stderr=subprocess.STDOUT, timeout=3600)
            if result.returncode:
                raise RuntimeError('Host image import failed: ' + (directory / 'image_import.log').read_text()[-1800:])
            if expected_id and json.loads(docker('image', 'inspect', ref))[0]['Id'] != expected_id:
                raise ValueError('Imported image differs from verified original cached image')
        info = json.loads(docker('image', 'inspect', ref))[0]
        if ref.startswith('sha256:') and info['Id'] != ref:
            raise ValueError('Loaded training image identity differs')
        return info


def check_acceptance(row, env, docker):
    """Check the actual native entry points without solving/running bug tests."""
    source = Path(row['directory'])
    acceptance = read(source / 'native_acceptance.json')
    proof = {'acceptance_sha256': sha(source / 'native_acceptance.json'), 'requirements_changed': False}
    if row.get('dataset_role') == 'training':
        record = read(source / 'training_record.json')
        if record['source'] == 'swe_smith':
            spec = read(source / 'native_swe_evaluation.json')
            commit = record['sandbox_evidence']['verifier_commit']
            git = ('exec', '-w', env['workspace'], env['backend_container'], 'git')
            docker(*git, 'cat-file', '-e', commit + '^{commit}')
            for name in spec['test_files']:
                docker(*git, 'cat-file', '-e', commit + ':' + name)
            script = spec['test_command']
            proof.update(verifier_commit=commit, test_files=len(spec['test_files']),
                         evaluation_spec_sha256=sha(source / 'native_swe_evaluation.json'))
        else:
            # Use the same native acceptance module, without evaluating an
            # unfinished task or asking a language model to grade it.
            engine = env['engine_container']
            code = "import sys;sys.path.insert(0,'/opt/gander-training');import training_engine;print('native evaluator import ok')"
            proof['native_module'] = docker('exec', engine, 'python', '-B', '-c', code).strip()
            return proof
    else:
        declaration = read(source / 'environment.json')
        kind = declaration['kind']
        for path, expected in declaration.get('native_assets_sha256', {}).items():
            if sha(path) != expected:
                raise ValueError('Native evaluator asset changed: ' + path)
        if kind == 'tau3_native':
            # Engine initialization already loads the original task/criteria.
            return proof
        if kind == 'swebench_pro_v2_native':
            tests = Path(declaration['native_task_directory']) / 'tests'
            if not (tests / 'test.sh').is_file():
                raise ValueError('Native verifier test.sh is missing')
            docker('cp', tests, env['backend_container'] + ':/tests', timeout=300)
            docker('exec', env['backend_container'], '/bin/bash', '-n', '/tests/test.sh')
            proof['native_verifier'] = declaration['native_verifier']
            return proof
        script = acceptance['eval_script' if kind == 'swebench_native' else 'test_command']
    path = Path(env['run_dir']) / 'native_verifier_syntax.sh'
    path.write_text(script)
    docker('cp', path, env['backend_container'] + ':/tmp/preflight-native-verifier.sh')
    docker('exec', env['backend_container'], '/bin/bash', '-n', '/tmp/preflight-native-verifier.sh')
    proof['shell_syntax'] = 'passed'
    return proof


def probe(job, directory):
    from environment import Docker, TauBusiness, prepare, snapshot, cleanup, LABEL
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'private_trace').mkdir()
    (directory / 'frozen').mkdir()
    env = business = None
    docker = Docker(directory)
    value = {'status': 'checking', 'job_digest': digest(job), 'sample': job['row']['sample_id'],
        'started': time.time(), 'pid': os.getpid(), 'docker_id': docker('info', '--format', '{{.ID}}').strip()}
    save(directory / 'result.json', value)
    try:
        if not files_current(job['bindings']):
            raise ValueError('Frozen environment/sample input changed')
        env = prepare(job['row'], directory)
        value.update(image_id=env['source_image_id'], containers=env['created_containers'])
        if env['environment_kind'] == 'tau3_native':
            business = TauBusiness(env, Trace(directory))
        elif env['environment_kind'] == 'training_structured':
            from training_runtime import TrainingBusiness
            business = TrainingBusiness(env, Trace(directory))
        if business:
            if not business.schemas or not business.instructions:
                raise ValueError('Native business tools/policy are empty')
            import jsonschema
            for tool in business.schemas:
                jsonschema.Draft202012Validator.check_schema(tool['inputSchema'])
            value.update(business_tools=len(business.schemas), user_tools=len(business.user_schemas))
        helper = env['helper_python']['backend_container']
        code = "import json,sqlite3,ssl,pathlib;print(json.dumps({'helper':'ok','sqlite':sqlite3.sqlite_version}))"
        value['helper'] = json.loads(docker('exec', env['backend_container'], helper, '-c', code))
        value['codex'] = docker('exec', env['backend_container'], env['runtime_root'] + '/codex', '--version').strip()
        if '0.163.0' not in value['codex']:
            raise ValueError('Unexpected actor runtime version')
        value['acceptance'] = check_acceptance(job['row'], env, docker)
        snapshot(env, business)
        if business:
            business.close()
            business = None
        # Explicitly retain preloaded image cache for collection. Only this
        # probe's labeled containers are removed after complete snapshot.
        cleanup({**env, 'image_introduced_by_attempt': False})
        value.update(status='passed', snapshot=str(directory / 'snapshot_complete.json'),
                     images_retained=True, finished=time.time())
    except Exception as exc:
        value.update(status='failed', error_type=type(exc).__name__, error=str(exc), finished=time.time())
        (directory / 'error.log').write_text(traceback.format_exc())
        if business:
            try:
                business.close()
            except Exception:
                pass
        if env is None and (directory / 'environment.json').exists():
            env = read(directory / 'environment.json')
        if env:
            # Preserve failed state; stop only this probe's verified containers.
            stopped = []
            for name in env['created_containers']:
                actual = json.loads(docker('inspect', name, check=False) or '[]')
                if actual and actual[0]['Config'].get('Labels', {}).get(LABEL) == env['container_owner']:
                    docker('stop', '-t', '10', name, check=False)
                    stopped.append(name)
            value['failed_containers_retained'] = stopped
    save(directory / 'result.json', value)
    return value


def execute_probe(job, directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    job_path = directory.with_suffix('.job.json')
    save(job_path, job)
    with directory.with_suffix('.log').open('w') as log:
        child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'check_environments.py'),
            'probe', '--job', str(job_path), '--output', str(directory)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(directory.with_suffix('.process.json'), {'pid': child.pid, 'started': time.time()})
        try:
            code = child.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = 'timeout'
    result_path = directory / 'result.json'
    result = read(result_path) if result_path.exists() else {}
    if result.get('status') not in {'passed', 'failed'}:
        result.update(status='failed', job_digest=digest(job), error='probe process did not finish', returncode=code)
        save(result_path, result)
    return result


def work(node):
    config = read(CONFIG)
    plan = read(config['plan'])
    output = Path(config['output']) / node
    output.mkdir(parents=True, exist_ok=True)
    from environment import Docker
    with (output / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not files_current(plan['bindings']):
            raise ValueError('Preflight plan bindings changed')
        docker = Docker(output)
        host_id = docker('info', '--format', '{{.ID}}').strip()
        state = {'status': 'checking', 'node': node, 'host': socket.gethostname(), 'docker_id': host_id,
            'plan_digest': config['plan_digest'], 'pid': os.getpid(), 'started': time.time(),
            'total': len(plan['nodes'][node]), 'receipts': {}, 'failures': {}, 'image_results': {}}
        save(output / 'status.json', state)
        groups = defaultdict(list)
        for job in plan['nodes'][node]:
            groups[job['reference']].append(job)

        def group(ref, jobs):
            folder = output / 'images' / digest(ref)[:20]
            folder.mkdir(parents=True, exist_ok=True)
            save(folder / 'source.json', {'reference': ref, 'samples': [j['key'] for j in jobs]})
            try:
                info = load_image(ref, folder)
                image_result = {'status': 'loaded', 'id': info['Id'], 'samples': len(jobs)}
            except Exception as exc:
                image_result = {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)}
                save(folder / 'result.json', image_result)
                return ref, image_result, {}, {j['key']: {'stage': 'image_load', **image_result} for j in jobs}
            save(folder / 'result.json', image_result)
            receipts, failures = {}, {}
            for job in jobs:
                parent = output / 'samples' / job['phase'] / job['row']['sample_id']
                previous = sorted(p for p in parent.glob('attempt-*') if p.is_dir())
                result_path = previous[-1] / 'result.json' if previous else None
                result = read(result_path) if result_path and result_path.exists() else {}
                reusable = (result.get('status') == 'passed' and result.get('job_digest') == digest(job)
                            and result.get('docker_id') == host_id and result.get('image_id') == info['Id'])
                if not reusable:
                    directory = parent / ('attempt-%02d' % (len(previous) + 1))
                    result = execute_probe(job, directory)
                    result_path = directory / 'result.json'
                if result.get('status') == 'passed':
                    receipts[job['key']] = {'path': str(result_path), 'sha256': sha(result_path)}
                else:
                    failures[job['key']] = {'stage': 'environment', 'result': str(result_path),
                                             'error': result.get('error')}
                save(folder / 'progress.json', {'passed': len(receipts), 'failed': len(failures), 'total': len(jobs)})
            return ref, image_result, receipts, failures

        # Cache hits first so lengthy registry downloads cannot occupy every
        # slot before any native environment has been checked.
        cached = set(docker('image', 'ls', '--no-trunc', '--format', '{{.ID}} {{.Repository}}:{{.Tag}}').split())
        ordered = sorted(groups.items(), key=lambda pair: (pair[0] not in cached, pair[0].startswith('ghcr.io')))
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = [pool.submit(group, ref, jobs) for ref, jobs in ordered]
            for future in as_completed(pending):
                ref, image_result, receipts, failures = future.result()
                state['receipts'].update(receipts)
                state['failures'].update(failures)
                state['image_results'][ref] = image_result
                state.update(passed=len(state['receipts']), failed=len(state['failures']), updated=time.time())
                save(output / 'status.json', state)
        state.update(status='passed' if len(state['receipts']) == state['total'] else 'failed', finished=time.time())
        save(output / 'status.json', state)
        if state['status'] != 'passed':
            return
        # A node never begins collection early. The final node passing releases
        # all four controllers; a failed node keeps every controller stopped.
        while True:
            ready, reason = gate()
            save(output / 'collection_gate.json', {'ready': ready, 'reason': reason, 'at': time.time()})
            if ready:
                from parallel import launch
                launch(node)
                save(output / 'collection_started.json', {'at': time.time(), 'plan_digest': config['plan_digest']})
                return
            if not files_current(plan['bindings']):
                return
            time.sleep(30)


def launch(node):
    config = read(CONFIG)
    output = Path(config['output']) / node
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'worker.log').open('ab') as log:
        child = subprocess.Popen([sys.executable, '-u', '-B', str(ROOT / 'check_environments.py'), 'work', '--node', node],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    save(output / 'launch.json', {'pid': child.pid, 'at': time.time(), 'scope': 'all environments before collection'})
    print(json.dumps({'node': node, 'pid': child.pid, 'scope': 'environment preflight; collection gated'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['plan', 'launch', 'work', 'probe'])
    parser.add_argument('--node', choices=['node1', 'node2', 'node3', 'node4'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    os.environ['DOCKER_HOST'] = 'unix:///var/docker/proxy/docker-proxy.sock'
    if args.mode == 'plan':
        make_plan(args.output.resolve())
    elif args.mode == 'launch':
        launch(args.node)
    else:
        bootstrap(credentials=False)
        if args.mode == 'probe':
            result = probe(read(args.job), args.output)
            sys.exit(0 if result['status'] == 'passed' else 1)
        else:
            work(args.node)

"""Fresh native task containers, isolated backend, private tau engine, evidence."""
import json
import os
from pathlib import Path
import select
import shlex
import subprocess
import threading
import time
import uuid
import contextlib
import fcntl
import hashlib
from common import ROOT, BENCH, VENDOR, DOCKER, WORKSPACE, read, save, append, sha

LABEL = 'org.gander.multitask.run'
TAU_IMAGE = 'gander-multitask/tau3:20261119-offline'
_STALE_PREFIX = '/cpfs_intern/users/user.lyz'
_LOCAL_PREFIX = '.'


def remap_path(path):
    """Map legacy cluster paths under /cpfs_intern/users/user.lyz to this server."""
    p = Path(path)
    if p.exists():
        return p
    s = str(path)
    if s.startswith(_STALE_PREFIX):
        cand = Path(s.replace(_STALE_PREFIX, _LOCAL_PREFIX, 1))
        if cand.exists():
            return cand
    return p


@contextlib.contextmanager
def image_lock(reference):
    # Local host lock under workspace (never /tmp): shared-image preparation and cache removal cannot race.
    path = ROOT / 'runs/image_locks'
    path.mkdir(parents=True, exist_ok=True)
    with (path / hashlib.sha256(reference.encode()).hexdigest()).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class Docker:
    def __init__(self, directory):
        self.directory = Path(directory)

    def __call__(self, *args, timeout=120, check=True):
        started = time.time()
        try:
            p = subprocess.run([str(DOCKER), *map(str, args)], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            def tail(value):
                return (value.decode(errors='replace') if isinstance(value, bytes) else value or '')[-6000:]
            append(self.directory / 'docker.jsonl', {'arguments': list(map(str, args)), 'at': started,
                'elapsed': time.time() - started, 'status': 'timeout',
                'stdout': tail(exc.stdout), 'stderr': tail(exc.stderr)})
            raise
        append(self.directory / 'docker.jsonl', {'arguments': list(map(str, args)), 'returncode': p.returncode,
            'at': started, 'elapsed': time.time() - started, 'stdout': p.stdout[-6000:], 'stderr': p.stderr[-6000:]})
        if check and p.returncode:
            raise RuntimeError('Docker failed: ' + ' '.join(map(str, args[:3])) + ': ' + p.stderr[-1000:])
        return p.stdout


def image(docker, reference):
    result = docker('image', 'inspect', reference, check=False)
    if not result.strip() or not json.loads(result):
        if reference == TAU_IMAGE:
            docker('build', '-t', reference, '-f', ROOT / 'docker/Tau.Offline.Dockerfile', ROOT / 'docker', timeout=2400)
        else:
            docker('pull', reference, timeout=3600)
        result = docker('image', 'inspect', reference)
    return json.loads(result)[0]


def create(docker, info, name, owner):
    docker('create', '-i', '--name', name, '--label', LABEL + '=' + owner,
           '--label', 'org.gander.snapshot.owner=' + owner,
           info['Id'], '/bin/sh', '-c', 'while :; do sleep 3600; done')
    docker('start', name)
    actual = json.loads(docker('inspect', name))[0]
    if actual.get('Mounts') or actual['HostConfig'].get('Privileged'):
        raise RuntimeError('Unexpected task-container mounts or privilege')
    return actual


def prepare(row, directory):
    if row.get('dataset_role') == 'training':
        from training_runtime import prepare as prepare_training
        return prepare_training(row, directory)
    declaration = read(Path(row['directory']) / 'environment.json')
    reference = (TAU_IMAGE if declaration['kind'] == 'tau3_native' else
        'ghcr.io/timesler/swe-polybench.eval.x86_64.' + declaration['instance_id'].lower() + ':v1.1'
        if declaration['kind'] == 'swe_polybench_native' else declaration['image'])
    with image_lock(reference):
        return _prepare(row, directory)


def _prepare(row, directory):
    from gander_snapshot.backend_adapter import prepare_helper_python
    directory = Path(directory)
    source = Path(row['directory'])
    environment = read(source / 'environment.json')
    if environment['kind'] == 'tau3_native':
        tau_repo = remap_path(environment['repo'])
        for path, expected in environment.get('assets_sha256', {}).items():
            if sha(tau_repo / path) != expected:
                raise ValueError('Native tau asset changed: ' + path)
    docker = Docker(directory)
    suffix = uuid.uuid4().hex[:18]
    backend = 'multitask-backend-' + suffix
    kind = environment['kind']
    if kind == 'swe_polybench_native':
        reference = 'ghcr.io/timesler/swe-polybench.eval.x86_64.' + environment['instance_id'].lower() + ':v1.1'
    else:
        reference = TAU_IMAGE if kind == 'tau3_native' else environment['image']
    existed = json.loads(docker('image', 'inspect', reference, check=False) or '[]')
    info = image(docker, reference)
    config = {'run_dir': str(directory), 'episode_id': 'multitask-' + suffix, 'sample_id': row['sample_id'],
        'docker_bin': str(DOCKER), 'backend_container': backend, 'container_owner': suffix,
        'runtime_root': '/opt/session-runtime-' + suffix, 'container_codex_home': '/tmp/session-home-' + suffix,
        'source_image_id': info['Id'], 'source_reference': reference, 'workspace': '/testbed',
        'created_containers': [], 'image': info, 'environment_kind': kind,
        'image_introduced_by_attempt': not bool(existed)}
    save(directory / 'environment.json', config)
    actual = create(docker, info, backend, suffix)
    config['created_containers'].append(backend)
    save(directory / 'environment.json', config)
    if kind == 'tau3_native':
        engine = 'multitask-engine-' + suffix
        create(docker, info, engine, suffix)
        config['engine_container'] = engine
        config['created_containers'].append(engine)
        save(directory / 'environment.json', config)
        repo = remap_path(environment['repo'])
        docker('exec', engine, 'mkdir', '-p', '/opt/tau')
        # Only the private engine gets the database/source; backend shell is disabled.
        for name in ('src', 'data'):
            docker('cp', str(repo / name), engine + ':/opt/tau/' + name, timeout=600)
        task = {'id': row['source_identity'].rsplit(':', 1)[1], **read(source / 'original_task.json'),
                'initial_state': environment.get('initial_state'),
                'evaluation_criteria': read(source / 'native_acceptance.json')}
        payload = directory / 'private_engine_task.json'
        runtime_options = read(ROOT / 'configs/runtime.json')
        env_kwargs = {}
        if environment['domain'] == 'banking_knowledge':
            variant = runtime_options.get('banking_retrieval_variant')
            if not variant:
                raise RuntimeError('Banking retrieval configuration awaits user choice')
            env_kwargs['retrieval_variant'] = variant
        save(payload, {'domain': environment['domain'], 'task': task, 'env_kwargs': env_kwargs})
        docker('cp', payload, engine + ':/opt/task.json')
        docker('cp', ROOT / 'tau_engine.py', engine + ':/opt/tau_engine.py')
        docker('exec', backend, 'mkdir', '-p', '/testbed')
    else:
        workspace = None
        for candidate in dict.fromkeys([info['Config'].get('WorkingDir'), '/app', '/testbed']):
            if not candidate:
                continue
            found = docker('exec', backend, 'git', '-C', candidate, 'rev-parse', '--show-toplevel', check=False).strip()
            if found.startswith('/'):
                workspace = found
                break
        if not workspace:
            raise RuntimeError('No native repository at image WORKDIR, /app or /testbed')
        config['workspace'] = workspace
        base = docker('exec', '-w', workspace, backend, 'git', 'rev-parse', 'HEAD').strip()
        if base != environment['base_commit']:
            # Checkout only in the brand-new sample container; preserve any failure for review.
            docker('exec', '-w', workspace, backend, 'git', 'checkout', '--detach', environment['base_commit'])
        config['base_head'] = environment['base_commit']
        save(directory / 'baseline.json', {'head': docker('exec', '-w', workspace, backend, 'git', 'rev-parse', 'HEAD').strip(),
              'status': docker('exec', '-w', workspace, backend, 'git', 'status', '--porcelain')})
    runtime, home = config['runtime_root'], config['container_codex_home']
    docker('exec', '-u', '0', backend, 'mkdir', '-p', runtime, home)
    helper, proof = prepare_helper_python(docker, backend, runtime)
    config['helper_python'] = {'backend_container': helper}
    config['helper_proof'] = proof
    docker('cp', BENCH / 'environments/helpers/codex', backend + ':' + runtime + '/codex')
    for name in ('container_response_proxy.py', 'model-catalog.local.json'):
        docker('cp', VENDOR / 'vendor/service' / name, backend + ':' + runtime + '/' + name)
    text = (VENDOR / 'vendor/service/codex.source.toml').read_text()
    text = text.replace('env_key = "QWEN_API_KEY"\n', '').replace('/opt/gander-probe', runtime)
    path = directory / 'backend_config.toml'
    path.write_text(text)
    docker('cp', path, backend + ':' + home + '/config.toml')
    uid = docker('exec', backend, 'id', '-u').strip()
    gid = docker('exec', backend, 'id', '-g').strip()
    docker('exec', '-u', '0', backend, 'chown', '-R', uid + ':' + gid, runtime, home)
    docker('exec', '-u', '0', backend, 'chmod', '555', runtime + '/codex')
    if '0.163.0' not in docker('exec', backend, runtime + '/codex', '--version'):
        raise RuntimeError('Unexpected backend Codex version')
    save(directory / 'environment.json', config)
    return config


class TauBusiness:
    def __init__(self, config, trace):
        self.config, self.trace = config, trace
        self.lock = threading.Lock()
        self.error_log = (Path(config['run_dir']) / 'tau_engine.stderr.log').open('a')
        self.process = subprocess.Popen([str(DOCKER), 'exec', '-i', '-e', 'TAU2_DATA_DIR=/opt/tau/data',
            config['engine_container'], 'python', '-u', '/opt/tau_engine.py'], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.error_log, text=True, bufsize=1)
        initialization = self.rpc({'op': 'initialize'})
        self.instructions = initialization['policy']
        self.schemas = [dict(type='function', name=s['function']['name'],
                             description=s['function'].get('description', ''),
                             inputSchema=s['function']['parameters']) for s in initialization['tools']]
        self.user_schemas = initialization['user_tools']
        save(Path(config['run_dir']) / 'native_initialization.json', initialization)

    def rpc(self, value):
        with self.lock:
            self.process.stdin.write(json.dumps(value) + '\n')
            self.process.stdin.flush()
            while True:
                ready, _, _ = select.select([self.process.stdout], [], [], 240)
                if not ready:
                    raise TimeoutError('tau3 engine no response')
                line = self.process.stdout.readline()
                if not line:
                    raise RuntimeError('tau3 engine exited; inspect stderr')
                result = json.loads(line)
                if 'llm_request' not in result:
                    break
                import asyncio
                from transport import QwenChat
                answer = asyncio.run(QwenChat(self.config['run_dir'], 'native_tau_judge').call(result['llm_request']))
                self.process.stdin.write(json.dumps({'content': answer['content']}) + '\n')
                self.process.stdin.flush()
            if not result['ok']:
                raise RuntimeError(result['error_type'] + ': ' + result['error'])
            return result['result']

    def call(self, name, arguments):
        return self.rpc({'op': 'call', 'id': uuid.uuid4().hex, 'actor': 'assistant',
                         'name': name, 'arguments': arguments})

    def user_call(self, name, arguments):
        return self.rpc({'op': 'call', 'id': uuid.uuid4().hex, 'actor': 'user',
                         'name': name, 'arguments': arguments})

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=15)
        self.error_log.close()


def snapshot(config, business=None):
    directory = Path(config['run_dir'])
    docker = Docker(directory)
    if business:
        save(directory / 'final_environment.json', business.rpc({'op': 'snapshot'}))
    else:
        from snapshot_runtime.repository_runtime import snapshot_repository
        snapshot_repository(docker, config['backend_container'], config['workspace'], config['base_head'],
                            directory / 'final_environment', python_bin=config['helper_python']['backend_container'])
    save(directory / 'snapshot_complete.json', {'completed_at': time.time(), 'container': config['backend_container'],
        'source_image_id': config['source_image_id'], 'method': 'native_repository_snapshot_or_tau_database'})


def cleanup(config):
    """Previously authorized: only this attempt's verified owned Docker cache."""
    directory = Path(config['run_dir'])
    if not (directory / 'snapshot_complete.json').is_file():
        save(directory / 'cleanup.json', {'status': 'retained_snapshot_incomplete'})
        return
    docker, removed = Docker(directory), []
    for name in config['created_containers']:
        actual = json.loads(docker('inspect', name))[0]
        if actual['Config']['Labels'].get(LABEL) != config['container_owner']:
            raise RuntimeError('Container ownership mismatch')
        docker('stop', '-t', '10', name)
        docker('rm', name)
        removed.append(name)
    image_removed = False
    if config.get('image_introduced_by_attempt') and config['source_reference'] != TAU_IMAGE:
        with image_lock(config['source_reference']):
            references = docker('ps', '-aq', '--filter', 'ancestor=' + config['source_image_id']).strip()
            if not references:
                # No force: Docker itself must also confirm the image is unreferenced.
                docker('image', 'rm', config['source_reference'])
                image_removed = True
    save(directory / 'cleanup.json', {'status': 'complete', 'containers': removed,
         'image_cache_removed': image_removed, 'shared_data_deleted': False})

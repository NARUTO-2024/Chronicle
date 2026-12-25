"""Process-local adapter for the pinned native multitask training collector.

The benchmark files are imported unchanged. Only the frontend is replaced by
the frozen RL policy; native scheduling, simulator, acceptance and cleanup stay
in the collector. No reference trajectory is read for generation.
"""
from pathlib import Path
from types import SimpleNamespace
import copy
import importlib
import sys

from .contracts import canonical_hash
from .io import read, rows, sha256_file


def persona_for_task(task):
    root = Path(task['multitask']['directory'])
    return read(root / 'persona.json') if (root / 'persona.json').exists() else read(
        root / 'original_task.json').get('user_scenario', {}).get('persona')


def verify_task(task, config):
    root = Path(task['multitask']['directory'])
    for name, digest in task['multitask']['files_sha256'].items():
        if sha256_file(root / name) != digest:
            raise ValueError('Frozen multitask input changed: ' + name)
    row = task['multitask']['row']
    if row['sample_id'] != task['sample_id'] or sha256_file(row['source_path']) != row['source_sha256']:
        raise ValueError('Native multitask source differs from the approved manifest')
    from .multitask_provenance import verify_runtime
    verify_runtime(config)
    return copy.deepcopy(row)


def cleanup_receipt(branchdir):
    """Never release a Docker slot on an unproven partially-created environment."""
    attempt = Path(branchdir) / 'multitask'
    if (attempt / 'environment.json').exists():
        proof = read(attempt / 'cleanup.json') if (attempt / 'cleanup.json').exists() else {}
        if proof.get('status') != 'complete':
            raise RuntimeError('Multitask environment has not completed native cleanup')
        environment = read(attempt / 'environment.json')
        if set(proof.get('containers', [])) != set(environment['created_containers']):
            raise RuntimeError('Multitask cleanup does not cover all owned containers')
        return len(proof['containers'])
    if (attempt / 'docker.jsonl').exists():
        if any(r.get('arguments', [None])[0] in ('create', 'run') for r in rows(attempt / 'docker.jsonl')):
            raise RuntimeError('Uncertain multitask container creation must be inspected')
    return 0


def _prefer_pinned_benchmark_src(config):
    import os
    judge_src = (config.get('judge') or {}).get('benchmark_source')
    raw_root = config.get('benchmark_root') or (Path(judge_src).resolve().parent if judge_src else None)
    if not raw_root:
        return
    bench_root = Path(raw_root).resolve()
    if not (bench_root / 'src/gander_benchmark').is_dir():
        return
    pinned_src = str(bench_root / 'src')
    pinned_scripts = str(bench_root / 'scripts')
    for entry in (pinned_scripts, pinned_src):
        while entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    os.environ['GANDER_BENCHMARK_ROOT'] = str(bench_root)
    chitchat_bank = Path(__file__).resolve().parents[2] / 'chitchat_sft/task_grounded_v2'
    if chitchat_bank.is_dir():
        os.environ.setdefault('GANDER_CHITCHAT_ROOT', str(chitchat_bank))
    gb = sys.modules.get('gander_benchmark')
    if gb is not None and getattr(gb, '__file__', None):
        if not Path(gb.__file__).resolve().is_relative_to(bench_root / 'src'):
            for mod_name in [k for k in list(sys.modules) if k == 'gander_benchmark' or k.startswith('gander_benchmark.')]:
                sys.modules.pop(mod_name, None)


def bind_output_root(common, native_common, root, config=None):
    """Keep the RL boundary across lazy simulator/transport bootstraps.

    Imported transports capture common.bootstrap at import time, so install
    this before importing the collector. Credentials still get configured;
    native writable() continues rejecting paths outside the RL project.
    """
    from functools import wraps
    original = common.bootstrap
    root = Path(root).resolve()

    @wraps(original)
    def bootstrap(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            native_common.PROJECT_ROOT = root
            if config is not None:
                _prefer_pinned_benchmark_src(config)

    common.bootstrap = bootstrap
    native_common.PROJECT_ROOT = root
    if config is not None:
        _prefer_pinned_benchmark_src(config)


async def run_branch(config, task, branchdir, seed, branch_id):
    from .runtime import claim_branch, atomic, save_native_branch
    row = verify_task(task, config)
    branchdir = Path(branchdir)
    identity = {'sample_id': task['sample_id'], 'branch_id': branch_id, 'seed': seed,
                'policy_version': config['policy_version'], 'config_sha256': canonical_hash(config),
                'script_sha256': task['script_ref']['sha256']}
    existing = claim_branch(branchdir, identity)
    if existing:
        return existing
    root = Path(config['curriculum']['multitask_root'])
    if any(name in sys.modules for name in ('collect', 'environment', 'training_runtime')):
        raise RuntimeError('Multitask rollout requires a new isolated process')
    sys.path.insert(0, str(root))
    common = importlib.import_module('common')
    models = config.get('actor_models')
    if models:
        from functools import partial
        common.bootstrap = partial(common.bootstrap, credentials=False)
    common.bootstrap()
    _prefer_pinned_benchmark_src(config)
    # Native evaluators also import DOCKER from common. Bind before importing
    # them so acceptance uses the selected host containing this trajectory.
    common.DOCKER = Path(config['docker_bin'])
    import gander_snapshot.common as native_common
    bind_output_root(common, native_common, Path(__file__).resolve().parents[1], config=config)
    if models:
        from .openai_multitask import install
        install(config, models)
    environment = importlib.import_module('environment')
    training = importlib.import_module('training_runtime')
    environment.DOCKER = training.DOCKER = Path(config['docker_bin'])
    simulator_module = importlib.import_module('simulator')
    from .fast_simulator import fast_multitask_simulator_type, fast_simulator_enabled
    if fast_simulator_enabled(config):
        simulator_module.Simulator = fast_multitask_simulator_type(simulator_module.Simulator)
    from .simulator_recovery import multitask_simulator_type
    simulator_module.Simulator = multitask_simulator_type(simulator_module.Simulator)
    if config.get('predicate_sibling'):
        base_simulator = simulator_module.Simulator
        class OrderedMultitaskSimulator(base_simulator):
            async def decide(self, *args, **kwargs):
                from .predicate_tape import actors
                result = await super().decide(*args, **kwargs)
                order = getattr(actors, 'order', None)
                if order is not None and not actors.released:
                    idx = actors.offsets.get('user_simulator', 0) - 1
                    await order.step('sim_decide_return', idx)
                return result

            async def generate(self, *args, **kwargs):
                from .predicate_tape import actors
                result = await super().generate(*args, **kwargs)
                order = getattr(actors, 'order', None)
                if order is not None and not actors.released:
                    idx = actors.offsets.get('user_simulator', 0) - 1
                    await order.step('sim_generate_return', idx)
                return result

            async def score(self, *args, **kwargs):
                from .predicate_tape import actors
                result = await super().score(*args, **kwargs)
                order = getattr(actors, 'order', None)
                if order is not None and not actors.released:
                    idx = actors.offsets.get('user_simulator', 0) - 1
                    if not order.child or order.has_kind('sim_score_return'):
                        await order.step('sim_score_return', idx)
                return result

            async def eligible(self, *args, **kwargs):
                from .predicate_tape import actors
                result = await super().eligible(*args, **kwargs)
                order = getattr(actors, 'order', None)
                if order is not None and not actors.released:
                    if not hasattr(self, '_grl_eligible_calls'):
                        self._grl_eligible_calls = 0
                    idx = self._grl_eligible_calls
                    self._grl_eligible_calls += 1
                    if not order.child or order.has_kind('sim_eligible_return'):
                        await order.step('sim_eligible_return', idx)
                return result
        simulator_module.Simulator = OrderedMultitaskSimulator
    collector = importlib.import_module('collect')
    if config.get('training_chitchat'):
        import gander_chitchat
        from .training_chitchat import install_multitask
        install_multitask(gander_chitchat, lambda detail: atomic(branchdir / 'chitchat_policy.json', detail))
    # collect.run invokes bootstrap again. Keep the output path binding local.
    collector.bootstrap = lambda: None
    from snapshot_runtime import qwen_frontend
    native_frontend = qwen_frontend.QwenFrontend
    from .frontend_native import factory, reconcile_decisions

    def frontend(harness, owner, episode, **kwargs):
        context = SimpleNamespace(harness=SimpleNamespace(native=harness), owner_id=owner,
            episode_id=episode, on_public_reply=kwargs['on_public_reply'],
            goal_version=kwargs['goal_version'], system_prompt=kwargs['system_prompt'],
            before_user_delivery=kwargs.get('before_user_delivery'),
            component=SimpleNamespace(trace=kwargs['trace'], options={
                'backend_name': kwargs['provider_name'], 'rl': {
                    'config_path': config['_config_path'], 'branch_dir': str(branchdir),
                    'policy_endpoint': config['policy_endpoint'], 'policy_version': config['policy_version'],
                    'voice_key': task['sample_id'], 'seed': seed, 'branch_id': branch_id}}))
        return factory(context, base_class=native_frontend)
    qwen_frontend.QwenFrontend = frontend
    initial = {}
    old, adapter = training.legacy()
    if config.get('nex'):
        # Restore the packaged helper locators without changing the frozen multi-task runtime.
        from gander_benchmark.runtime.bootstrap import load_resources, resolve_resource
        bench = Path(config['benchmark_root'])
        resources = load_resources(bench)
        previous_read = adapter.read_json
        def helper_receipt(path):
            if str(path).endswith('gander_text_rollout_handoff/reports/codex_install.json'):
                return dict(binary=str(resolve_resource(bench, resources['codex_binary'])),
                            version='0.163.0', sha256=resources['codex_sha256'])
            if Path(path).name=='portable_python_receipt.json':
                receipt=previous_read(resolve_resource(bench,resources['portable_python_receipt']))
                for field in ('archive','python_root','loader'):
                    receipt[field]=str(resolve_resource(bench,receipt[field]))
                return receipt
            return previous_read(path)
        adapter.read_json=helper_receipt
    original_send = old.TrainingBusinessRuntime._send
    def send_with_seed(self, packet):
        if packet.get('op') == 'initialize':
            packet = dict(packet, environment_seed=int(config.get('environment_seed', 20261106)))
            if self.config.get('awm_engine_runtime'):
                packet['awm_initial_state'] = self.config['awm_engine_runtime']['seed']
        return original_send(self, packet)
    old.TrainingBusinessRuntime._send = send_with_seed
    original_prepare = environment.prepare
    def prepare_unlocked(*args, **kwargs):
        from .images import ensure_image
        from .awm_environment import engine_environment
        from .native_dependencies import configure_awm
        record = read(Path(row['directory']) / 'training_record.json')
        record['sample_id'] = task['sample_id']
        destination = Path(args[1])
        ensure_image(adapter, config['docker_bin'], destination,
                     record['sandbox_evidence']['image_id'], config)
        native_docker = training.Docker
        with engine_environment(adapter, config, record, destination) as engine_options:
            class EngineDocker(native_docker):
                def __call__(self, *cmd, **kw):
                    if (engine_options and cmd and cmd[0] == 'create' and '--name' in cmd
                            and cmd[cmd.index('--name') + 1].startswith('multitask-engine-')):
                        cmd = list(cmd)
                        cmd[cmd.index(record['sandbox_evidence']['image_id'])] = engine_options['image_id']
                    return super().__call__(*cmd, **kw)
            training.Docker = EngineDocker
            try:
                env = original_prepare(*args, **kwargs)
            finally:
                training.Docker = native_docker
        if engine_options:
            env['awm_engine_runtime'] = engine_options
        if env.get('engine_container'):
            docker = native_docker(destination)
            for source, name in [('native_engine.py', 'grl_native_engine.py'),
                                 ('awm_initial_state.py', 'awm_initial_state.py'),
                                 ('multitask_engine.py', 'grl_multitask_engine.py')]:
                docker('cp', str(Path(__file__).with_name(source)),
                       env['engine_container'] + ':/opt/gander-training/' + name)
            env['engine_command'] = ['python', '-u', '/opt/gander-training/grl_multitask_engine.py']
            configure_awm(docker, env, record['source'], config, destination)
            atomic(destination / 'environment.json', env)
        state = None
        if env['environment_kind'] == 'repository':
            state = read(Path(env['run_dir']) / 'code_initialization.json')
            state = {k: v for k, v in state.items() if k not in ('at', 'timestamp', 'screened_receipt')}
        initial.update(container_owner=env['container_owner'], containers={
            k: env[k] for k in ('backend_container', 'engine_container') if k in env},
            source_sha256=row['source_sha256'], source_image_id=env['source_image_id'])
        if state is not None:
            initial['initial_state_hash'] = canonical_hash([row['source_sha256'], state])
        return env
    def prepare(*args, **kwargs):
        from .images import preparation_lock
        with preparation_lock(config):
            return prepare_unlocked(*args, **kwargs)
    environment.prepare = prepare
    business = training.TrainingBusiness
    class FingerprintedBusiness(business):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            state = self.rpc({'op': 'snapshot'})['native_tables']
            initial['initial_state_hash'] = canonical_hash([row['source_sha256'], state])
            atomic(branchdir / 'initial_state.json', initial)
    training.TrainingBusiness = FingerprintedBusiness
    native_cleanup = environment.cleanup
    def cleanup(env):
        if not config['docker'].get('cleanup_owned_containers_authorized'):
            raise PermissionError('Native multitask cleanup requires run-scoped authorization')
        if not (Path(env['run_dir']) / 'native_evaluation.json').exists():
            raise RuntimeError('Acceptance evidence must be saved before cleanup')
        return native_cleanup(env)
    environment.cleanup = cleanup
    collected = await collector.run(row, branchdir / 'multitask', turn_scoring=False, teacher=False)
    decisions = list(rows(branchdir / 'decisions.jsonl')) if (branchdir / 'decisions.jsonl').exists() else []
    events = list(rows(branchdir / 'native_delivery_events.jsonl')) if (branchdir / 'native_delivery_events.jsonl').exists() else []
    decisions = reconcile_decisions(decisions, events)
    verdict = collected.get('native_evaluation') or {}
    y = verdict.get('task_score')
    valid = verdict.get('status') in ('ok', 'valid') and type(y) in (int, float) and y in (0, 1)
    normal = collected['status'] in ('record_complete', 'coverage_incomplete')
    result = {'identity': identity, 'sample_id': task['sample_id'], 'branch_id': branch_id,
        'policy_version': config['policy_version'], 'seed': seed,
        'status': 'complete' if normal else collected['status'], 'initial_state': initial,
        'environment_version': canonical_hash([task['multitask']['files_sha256'],
                                               config['curriculum']['multitask_runtime_sha256']]),
        'task_reward': {'status': 'valid' if valid else 'unavailable', 'y': int(y) if valid else None,
                        'e': None, 'evidence': verdict}, 'decisions': decisions,
        'termination': collected.get('termination_reason'), 'collected': collected,
        'public_dialogue': str(branchdir / 'multitask/public_dialogue.jsonl'),
        'attempt_dir': str(branchdir / 'multitask')}
    return save_native_branch(config, branchdir, result)

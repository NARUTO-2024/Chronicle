"""Auditable 100 turn / 25 duplex schedule; data only, no service side effects."""
from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path
import random

from .gander_talker import COLOCATED_COSYVOICE
from .contracts import canonical_hash
from .predicate_curriculum import MODE as PREDICATE_MODE
from .unified_4bucket import MODE as UNIFIED_4BUCKET_MODE
from .io import read, rows, sha256_file
from .task_sampling import GENERAL_SOURCES

MODE = 'turn100_duplex25_7single1multi_v1'
DIRECT_MODE = 'turn100_duplex25_direct25_v1'
NEX_MODE = 'turn_turn_direct_turn_turn_duplex_v1'
DUPLEX_QUOTAS = {'suiji': 3, 'nvidia': 3, 'interact': 2}


def validate_layout(config, trainer):
    if not config.get('curriculum'):
        return
    if config['curriculum'].get('no_signal_batch_policy',
            'halt_without_advancing_optimizer_or_curriculum') not in {
            'halt_without_advancing_optimizer_or_curriculum', 'skip_without_optimizer_update'}:
        raise ValueError('Unknown curriculum no-signal batch policy')
    launch, rollout, docker = trainer['launch'], config['rollout'], config['docker']
    speech = config['speech']
    external = speech.get('placement') == 'gander_talker_per_policy_gpu_external_user_cosyvoice'
    user = speech['cosyvoice']
    if external:
        if (user['gpu_count'] != 2 or user['replicas_per_gpu'] < 1
                or user['workers'] != user['gpu_count'] * user['replicas_per_gpu']
                or user['node_ip'] in launch['ray_node_ips']):
            raise ValueError('User CosyVoice requires two dedicated GPUs with the configured workers per GPU')
    elif speech.get('placement') == COLOCATED_COSYVOICE:
        if (user['gpu_count'], user['replicas_per_gpu'], user['workers']) != (8, 1, 8):
            raise ValueError('Expected one CosyVoice worker per policy GPU')
    elif speech.get('placement') != 'one_vllm_tts_per_policy_gpu' or user['workers'] != 8:
        raise ValueError('Invalid speech topology')
    if config['curriculum']['mode'] == UNIFIED_4BUCKET_MODE:
        u4_steps = (config.get('unified_4bucket') or {}).get('bucket_steps')
        expected_updates = sum(int(v) for v in u4_steps.values()) if isinstance(u4_steps, dict) and u4_steps else 150
    else:
        expected_updates = {MODE:125,DIRECT_MODE:150,NEX_MODE:150,PREDICATE_MODE:150}.get(config['curriculum']['mode'])
    # A plan retains its 8 × 4 branch layout while the sandbox is unbound.
    expected_hosts = 0 if 'nodes_manifest' in docker and docker['nodes_manifest'] is None else 8
    if (expected_updates is None or config['max_optimizer_updates'] != expected_updates
            or rollout['scripts_per_batch'] != 8 or rollout.get('group_size',4) != 4
            or len(launch['ray_node_ips']) != 1 or launch['gpus_per_node'] != 8
            or len(docker['selected_nodes']) != expected_hosts or len(set(docker['selected_nodes'])) != expected_hosts
            or docker['max_processes_per_node'] != 4
            or docker['dispatch_mode'] != 'balanced_branch_slots_v1'
            or not trainer['objective'].get('one_update_per_rollout_batch')):
        raise ValueError('Joint curriculum requires 8 scripts, 8 policy/TTS replicas, 8 Docker hosts × 4 slots and the declared curriculum length')
    init = config.get('initialization', {})
    if predicate_teacher_continuation(config):
        reuse = config['restart_from']['purpose'] == 'predicate_sibling_replay_recovery'
        if (init.get('mode') != 'continue_completed_update' or init.get('import_previous_rollouts') is not reuse
                or init.get('import_previous_optimizer') is not True):
            raise ValueError('Predicate continuation optimizer or rollout reuse differs from its purpose')
    elif init.get('mode') not in {'fresh_sft', 'repair_untrained_sft_batch'}:
        raise ValueError('Joint curriculum requires fresh SFT initialization')


def restored_paths(value, source):
    """Resolve path fields from a relocated release while keeping original files hashable."""
    if not source:
        return value
    if isinstance(value, dict):
        return {k: restored_paths(v, source) for k, v in value.items()}
    if isinstance(value, list):
        return [restored_paths(v, source) for v in value]
    if isinstance(value, str) and value.startswith(source.rstrip('/') + '/'):
        return str(Path(__file__).resolve().parents[3] / Path(value).relative_to(source))
    return value


def load_multitask(path, archived_workspace=None):
    manifest = read(path)
    records = restored_paths(manifest['records'], archived_workspace)
    if len(records) != 100 or len({r['sample_id'] for r in records}) != 100:
        raise ValueError('Expected the exact 100 unique held-out multitask scripts')
    result = []
    root = Path(records[0]['script_directory']).resolve().parents[1]
    native_manifest = root / 'manifest.json'
    native_rows = read(native_manifest)
    if isinstance(native_rows, dict):
        native_rows = native_rows.get('records', native_rows.get('samples', []))
    by_id = {r['sample_id']: restored_paths(r, archived_workspace) for r in native_rows}
    for record in records:
        directory = Path(record['script_directory']).resolve()
        files = {name: sha256_file(directory / name) for name in (
            'script.json', 'collection_script.json', 'original_task.json',
            'training_record.json', 'native_acceptance.json', 'selection.json')}
        native = read(directory / 'training_record.json')
        if (directory / 'persona.json').exists():
            files['persona.json'] = sha256_file(directory / 'persona.json')
        if (directory / 'native_swe_evaluation.json').exists():
            files['native_swe_evaluation.json'] = sha256_file(directory / 'native_swe_evaluation.json')
        row = by_id[record['sample_id']]
        if row['script_sha256'] != files['collection_script.json']:
            raise ValueError('Native multitask manifest differs from current script')
        if sha256_file(row['source_path']) != row['source_sha256']:
            raise ValueError('Native multitask training source changed')
        if native['sample_id'] != record['sample_id'] or native['domain'] != record['domain']:
            raise ValueError('Multitask identity differs from native training record')
        # Reference trajectories are deliberately not copied into the live task.
        result.append({'sample_id': record['sample_id'], 'domain': record['domain'],
            'source': record['source'], 'pipeline': 'multitask',
            'source_ref': {'path': row['source_path'], 'sha256': row['source_sha256']},
            'script_ref': {'path': str(directory / 'script.json'), 'sha256': files['script.json']},
            'original_task_identity': native['id'], 'multitask': {
                'directory': str(directory), 'files_sha256': files,
                'row': row, 'native_manifest_sha256': sha256_file(native_manifest),
                'source_manifest': str(Path(path).resolve()), 'manifest_sha256': sha256_file(path)}})
    return result


class Pool:
    def __init__(self, values, seed):
        self.values = sorted(values, key=lambda t: t['sample_id'])
        if len(self.values) != len({t['sample_id'] for t in self.values}):
            raise ValueError('Duplicate pool sample ID')
        self.rng = random.Random(canonical_hash(seed))
        self.pending, self.cycles = [], 0

    def take(self, count):
        if len(self.values) < count:
            raise ValueError('Not enough distinct examples for the requested quota')
        selected = []
        while len(selected) < count:
            if not self.pending:
                self.pending = list(self.values)
                self.rng.shuffle(self.pending)
                self.cycles += 1
            seen = {t['sample_id'] for t in selected}
            index = next(i for i, t in enumerate(self.pending) if t['sample_id'] not in seen)
            selected.append(self.pending.pop(index))
        return copy.deepcopy(selected)


def make_schedule(single, multi, duplex, *, seed):
    if len(multi) != 100 or len({t['sample_id'] for t in multi}) != 100:
        raise ValueError('One unique held-out multitask script per turn update is required')
    if {t['source'] for t in single if t['domain'] == 'general'} != GENERAL_SOURCES:
        raise ValueError('The single-task general pool must include all three sources')
    pools = {d: Pool([t for t in single if t['domain'] == d], [seed, d]) for d in ('code', 'general')}
    dp = {s: Pool([t for t in duplex if t['duplex']['source'] == s], [seed, s]) for s in DUPLEX_QUOTAS}
    rng = random.Random(canonical_hash([seed, 'slot_order']))
    multi = copy.deepcopy(multi)
    rng.shuffle(multi)
    steps = []
    for turn_index, task in enumerate(multi):
        selected = []
        for domain in pools:
            selected += pools[domain].take(4 - int(task['domain'] == domain))
        rng.shuffle(selected)
        selected.append(task)
        for rank, t in enumerate(selected):
            t['policy_worker'] = rank
            t['training_mode'] = 'turn'
        steps.append({'update_index': len(steps), 'mode': 'turn', 'mode_step': turn_index + 1,
                      'tasks': selected})
        if (turn_index + 1) % 4 == 0:
            selected = [t for source, count in DUPLEX_QUOTAS.items() for t in dp[source].take(count)]
            rng.shuffle(selected)
            for rank, t in enumerate(selected):
                t['policy_worker'] = rank
                t['training_mode'] = 'duplex'
            steps.append({'update_index': len(steps), 'mode': 'duplex',
                          'mode_step': (turn_index + 1) // 4, 'tasks': selected})
    return steps


def predicate_teacher_continuation(config):
    return (config['curriculum']['mode'] == PREDICATE_MODE and
            (config.get('restart_from') or {}).get('purpose') in {
                'predicate_teacher_change', 'predicate_qwen_simulator', 'predicate_shared_multitask_terminal',
                'predicate_qa_grader_recovery', 'predicate_sibling_replay_recovery',
                'predicate_step15_timeout_and_replay_fixes'})


def schedule_for_run(config):
    spec = config['curriculum']
    if spec['mode'] == UNIFIED_4BUCKET_MODE:
        u4_steps = (config.get('unified_4bucket') or {}).get('bucket_steps')
        expected_u4_updates = sum(int(v) for v in u4_steps.values()) if isinstance(u4_steps, dict) and u4_steps else 150
        if config['max_optimizer_updates'] != expected_u4_updates:
            raise ValueError(f'Unified 4-bucket curriculum requires max_optimizer_updates == {expected_u4_updates}')
        if config.get('restart_from') or config.get('recovery'):
            raise ValueError('Unified 4-bucket curriculum must start with fresh SFT rollouts')
        from .multitask_provenance import verify_runtime
        verify_runtime(config)
        for path, digest in spec.get('framework_runtime_sha256', {}).items():
            if sha256_file(path) != digest:
                raise ValueError('Pinned audio serialization framework changed: ' + path)
        from .unified_4bucket import schedule_for_run as unified_schedule_for_run
        return unified_schedule_for_run(config)
    if spec['mode'] not in (MODE,DIRECT_MODE,NEX_MODE,PREDICATE_MODE) or config['max_optimizer_updates'] != (125 if spec['mode']==MODE else 150):
        raise ValueError('Joint curriculum length does not match its mode')
    if (config.get('restart_from') and not predicate_teacher_continuation(config)) or config.get('recovery'):
        raise ValueError('New curriculum must start with fresh SFT rollouts')
    if sha256_file(config['tasks_manifest']) != spec['single_manifest_sha256']:
        raise ValueError('Curriculum single-task manifest changed')
    from .multitask_provenance import verify_runtime
    verify_runtime(config)
    for path, digest in spec['framework_runtime_sha256'].items():
        if sha256_file(path) != digest:
            raise ValueError('Pinned audio serialization framework changed: ' + path)
    source = spec.get('archived_workspace')
    single = [restored_paths(r, source) for r in rows(config['tasks_manifest'])]
    multi = load_multitask(spec['multitask_manifest'], source)
    duplex = [restored_paths(r, source) for r in rows(spec['duplex_manifest'])]
    for name in ('multitask_manifest', 'duplex_manifest'):
        if sha256_file(spec[name]) != spec[name + '_sha256']:
            raise ValueError('Curriculum input changed: ' + name)
    steps = make_schedule(single, multi, duplex, seed=config['seed'])
    if spec['mode'] == PREDICATE_MODE:
        from .predicate_curriculum import make_schedule as mixed_schedule
        steps = mixed_schedule(config,[s for s in steps if s['mode']=='duplex'])
    if spec['mode'] in (DIRECT_MODE, NEX_MODE):
        from .direct_turn import records
        if sha256_file(spec['direct_manifest'])!=spec['direct_manifest_sha256']:
            raise ValueError('Direct training manifest changed')
        public,_=records(spec['direct_manifest'])
        qa=sorted(k for k,v in public.items() if v['task']=='qa')
        tools=sorted(k for k,v in public.items() if v['task']=='tool')
        if len(qa)!=100 or len(tools)!=100:raise ValueError('Expected 100 QA and 100 tool tasks')
        rng=random.Random(canonical_hash([config['seed'],'direct_turn']))
        rng.shuffle(qa);rng.shuffle(tools)
        ordered=[]
        for i in range(25):
            a,b,c,d,duplex_step=steps[i*5:i*5+5]
            ids=qa[4*i:4*i+4]+tools[4*i:4*i+4]
            rng.shuffle(ids)
            direct={'mode':'direct','mode_step':i+1,'tasks':[{'sample_id':sid,'policy_worker':j,
                    'source':'direct','domain':'general','training_mode':'direct','pipeline':'direct'} for j,sid in enumerate(ids)]}
            ordered.extend([a,b,direct,c,d,duplex_step] if spec['mode'] == NEX_MODE
                           else [a,b,duplex_step,c,d,direct])
        steps=[{**step,'update_index':i} for i,step in enumerate(ordered)]
    audit = {'version': spec['mode'], 'steps': steps, 'input_hashes': {
        'single': sha256_file(config['tasks_manifest']),
        'multi': spec['multitask_manifest_sha256'], 'duplex': spec['duplex_manifest_sha256']},
        'schedule_hash': canonical_hash(steps), 'cached_rollouts_reused': bool(config.get('batch_repair')),
        'updates': dict(Counter(s['mode'] for s in steps)),
        'single_general_source_counts': dict(Counter(t['source'] for t in single if t['domain'] == 'general'))}
    return [t for s in steps for t in s['tasks']], audit


def apply_batch_training_mode(trainer, mode):
    trainer['data']['paradigm'] = 'frontbrain' if mode == 'duplex' else 'turn'
    trainer['path']['paradigm'] = trainer['data']['paradigm']
    trainer['model']['train_disable_stream_input'] = mode != 'duplex'
    if mode in ('duplex', 'direct', 'single_step', 'single_step_venus', 'kaiyuan_qa'):
        trainer['objective']['mode'] = 'legacy_combined_v1'
        trainer['objective']['reference_kl_beta'] = 0


def batch_config(config, tasks, directory):
    """Pin a batch's mode without changing the base turn reward or Adam state."""
    from .io import write_new
    if not config.get('curriculum'):
        return config, None
    modes = {t['training_mode'] for t in tasks}
    if config['curriculum']['mode']==PREDICATE_MODE and modes=={'turn','independent'}:
        if [t['training_mode'] for t in tasks] != ['independent']*2+['turn']*6:
            raise ValueError('Mixed batch policy-worker assignment changed')
        modes={'mixed'}
    if len(tasks) != 8 or len(modes) != 1:
        raise ValueError('Each optimizer batch must contain eight tasks of one mode')
    mode = modes.pop()
    result, trainer = copy.deepcopy(config), read(config['training_config'])
    if (config.get('sim_backbrain') or {}).get('enabled'):
        ckpt = trainer.get('checkpointing')
        if isinstance(ckpt, dict) and ckpt.get('enabled'):
            ckpt['periodic_snapshots_only'] = True
            ckpt['retention_mode'] = 'periodic_and_current'
            ckpt['delete_old_rl_checkpoints_authorized'] = True
            ckpt['authorization'] = 'user requested 10-step periodic checkpoints only for simulated training'
    result['active_mode'] = mode
    apply_batch_training_mode(trainer, mode)
    result['model']['train_disable_stream_input'] = mode != 'duplex'
    if mode in ('duplex', 'direct', 'single_step', 'single_step_venus', 'kaiyuan_qa'):
        result['advantages']['mode'] = 'legacy_combined_v1'
    directory = Path(directory)
    for filename, value in [('training_config.json', trainer)]:
        path = directory / filename
        if path.exists():
            if read(path) != value:
                raise ValueError('Immutable per-mode training configuration changed')
        else:
            write_new(path, value)
    result['training_config'] = str(directory / 'training_config.json')
    path = directory / 'runtime_config.json'
    if path.exists():
        if read(path) != result:
            raise ValueError('Immutable per-mode rollout configuration changed')
    else:
        write_new(path, result)
    return result, str(path)

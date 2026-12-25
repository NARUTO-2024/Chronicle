"""Online unequal-advantage RL coordinator. Without --execute: offline plan only."""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .gander_talker import uses_gander_talker, COLOCATED_COSYVOICE
from .advantages import export_training_rows
from .contracts import canonical_hash, validate_batch
from .io import append, post_json, read, require_complete_candidate, rows, sha256_file, write_new


def launch_update(command):
    """A child interpreter does not inherit this driver's sys.path additions."""
    root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (root, env.get('PYTHONPATH'))))
    return subprocess.run(command, check=True, cwd=root, env=env)
from .selection import select_decisions


def skip_empty_updates(config):
    return config.get('curriculum', {}).get('no_signal_batch_policy') == 'skip_without_optimizer_update'


def empty_update_reason(config, batch, result):
    """Skip only an empty export with real rewards, never a whole infrastructure outage.

    Inspect the export, not just terminal y: a turn batch can still have useful
    local advantages when every terminal reward is equal.
    """
    if result['rows']:
        return None
    if not skip_empty_updates(config):
        raise RuntimeError('No nonzero group-relative training signal in curriculum batch; '
                           'halt without advancing its mode or optimizer counter')
    rewards = [branch.get('task_reward', {}) for group in batch['groups'] for branch in group['branches']]
    valid = sum(r.get('native_status', r.get('status')) in ('valid', 'ok')
                and ((type(r.get('native_y', r.get('y'))) in (int, float)
                      and r.get('native_y', r.get('y')) in (0, 1))
                     or (type(r.get('score')) in (int, float) and 0.0 <= float(r['score']) <= 1.0))
                for r in rewards)
    # Local grading is independent of native acceptance in the two-channel mode.
    local_valid = result.get('stats', {}).get('local_valid_groups', 0)
    if not valid and not local_valid:
        sim_cfg = config.get('sim_backbrain') or {}
        if sim_cfg.get('enabled'):
            watchdog_hits = sum(
                1 for r in rewards
                if ((r.get('evidence') or {}).get('error_type') == 'BranchWallClockTimeout'
                    or (r.get('evidence') or {}).get('reason') == 'branch_wall_clock_timeout')
            )
            if watchdog_hits > 0:
                return 'watchdog_timeout_skip'
        raise RuntimeError('No valid reward evidence; infrastructure-only failure is not a zero-advantage step')
    return 'no_effective_advantage_after_sampling'


def branch_wall_clock_for_task(config, task):
    rollout = config.get('rollout') or {}
    by_source = rollout.get('branch_wall_clock_seconds_by_source') or {}
    source = (task or {}).get('source')
    limit = by_source.get(source) if (source and by_source.get(source) is not None) else rollout.get('branch_wall_clock_seconds')
    sim_cfg = config.get('sim_backbrain') or {}
    if sim_cfg.get('enabled'):
        watchdog = float(sim_cfg.get('step_watchdog_seconds', 900))
        return min(float(limit), watchdog) if limit is not None else watchdog
    return limit


def validate_config(config):
    from .openai_actors import PROVIDER
    if config.get('actor_provider') not in (None, PROVIDER):
        raise ValueError('Unknown user simulator/backbrain actor provider')
    training = read(config['training_config'])
    from .run_paths import validate_run_paths
    validate_run_paths(config, training)
    from .curriculum import validate_layout
    validate_layout(config, training)
    initialization = config.get('initialization', {})
    if config.get('batch_repair'):
        if (initialization.get('mode') != 'repair_untrained_sft_batch'
                or initialization.get('import_previous_optimizer') is not False
                or initialization.get('import_previous_rollouts') is not True
                or config.get('restart_from') or config.get('recovery')):
            raise ValueError('Batch repair must retain only the untrained SFT-policy rollouts')
    elif initialization.get('mode') == 'repair_untrained_sft_batch':
        raise ValueError('Repair initialization requires a pinned source batch')
    if initialization.get('mode') == 'fresh_sft':
        if config.get('restart_from') or config.get('recovery'):
            raise ValueError('Fresh SFT initialization cannot import previous rollouts or optimizer state')
        if (Path(initialization['checkpoint']).resolve() != Path(config['initial_checkpoint']).resolve()
                or initialization.get('import_previous_rollouts') is not False
                or initialization.get('import_previous_optimizer') is not False):
            raise ValueError('Fresh SFT initialization contract differs from the controller')
    if config.get('benchmark_binding') == 'direct_current_benchmark_import':
        from .benchmark_bridge import provenance
        if provenance(config['benchmark_root']) != config.get('benchmark_provenance'):
            raise ValueError('Current benchmark changed; prepare a new pinned configuration before sampling')
    from .channels import VERSION
    channel = config.get('advantages', {}).get('mode') == VERSION
    if channel != (training.get('objective', {}).get('mode') == VERSION):
        raise ValueError('Controller/trainer loss version differs')
    if config.get('predicate_sibling'):
        from .predicate_curriculum import MODE, LOSS
        from .unified_4bucket import MODE as UNIFIED_4BUCKET_MODE, release_for_config
        weights=config['predicate_sibling']['weights']
        if (config['curriculum']['mode'] not in {MODE, UNIFIED_4BUCKET_MODE} or config['advantages']['mode']!=LOSS
                or training['objective']['mode']!=LOSS or training['objective']['weights']!=weights):
            raise ValueError('Predicate curriculum, trainer and exported signals differ')
        if config['curriculum']['mode'] == UNIFIED_4BUCKET_MODE:
            if not config.get('unified_4bucket'):
                raise ValueError('Unified 4-bucket mode requires unified_4bucket release config')
            release_for_config(config)
    if channel:
        if config['rollout'].get('max_local_nodes') != 3:
            raise ValueError('Two-channel protocol requires exactly a three-node budget')
        if config['advantages'].get('G_min', 3) != training['objective'].get('G_min', 3):
            raise ValueError('Controller/trainer G_min differs')
        if config['advantages'].get('max_seq_length', 40960) != training['data']['max_seq_length']:
            raise ValueError('Export/training model limit differs')
    for key, default in [('temperature', 1.), ('top_p', 1.), ('top_k', 0), ('repetition_penalty', 1.)]:
        if config['sampling'].get(key, default) != training['sampling'].get(key, default):
            raise ValueError('Sampling and update distributions differ: ' + key)
    if Path(config['initial_checkpoint']).resolve() != Path(training['frozen_checkpoint']).resolve():
        raise ValueError('Rollout and trainer frozen checkpoint differ')
    if training['objective']['reference_kl_beta'] != 0:
        raise ValueError('Online controller currently exports no reference-policy scores; set KL=0')
    if config['speech']['delivery_mode'] not in {'audio_asr', 'text_direct'}:
        raise ValueError('Unknown public delivery mode')
    wall_clock = config.get('rollout', {}).get('branch_wall_clock_seconds')
    if wall_clock is not None and (isinstance(wall_clock, bool) or not isinstance(wall_clock, (int, float)) or wall_clock <= 0):
        raise ValueError('rollout.branch_wall_clock_seconds must be a positive number')
    wall_clock_by_source = config.get('rollout', {}).get('branch_wall_clock_seconds_by_source')
    if wall_clock_by_source is not None:
        if not isinstance(wall_clock_by_source, dict) or any(
                not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
                for k, v in wall_clock_by_source.items()):
            raise ValueError('rollout.branch_wall_clock_seconds_by_source values must be positive numbers')
    sib_err_thresh = config.get('rollout', {}).get('sibling_error_rate_retry_threshold')
    if sib_err_thresh is not None and (isinstance(sib_err_thresh, bool) or not isinstance(sib_err_thresh, (int, float)) or not (0.0 < float(sib_err_thresh) <= 1.0)):
        raise ValueError('rollout.sibling_error_rate_retry_threshold must be in (0, 1]')
    sib_rescue_rounds = config.get('rollout', {}).get('sibling_error_rate_max_rescue_rounds')
    if sib_rescue_rounds is not None and (isinstance(sib_rescue_rounds, bool) or not isinstance(sib_rescue_rounds, int) or sib_rescue_rounds < 0):
        raise ValueError('rollout.sibling_error_rate_max_rescue_rounds must be a non-negative integer')
    if config.get('simulator_protocol'):
        protocol = config['simulator_protocol']
        if (protocol.get('mode') != 'benchmark_e2e_all_tasks'
                or protocol.get('request_extension') != 'user_confirmed_preserve_request_behaviors'):
            raise ValueError('All-task E2E simulation requires the confirmed request behavior extension')
        from .benchmark_episode import provenance as episode_provenance
        from .benchmark_literal_notes import provenance as notes_provenance
        for key, current in [('complete_episode_provenance', episode_provenance),
                             ('literal_notes_provenance', notes_provenance)]:
            if protocol.get(key) != current(config['judge']['benchmark_source']):
                raise ValueError('Full benchmark simulator contract changed: ' + key)
    if config.get('collection_lifecycle'):
        from .benchmark_lifecycle import provenance
        if config['collection_lifecycle'].get('benchmark_provenance') != provenance(
                config.get('judge', {}).get('benchmark_source')):
            raise ValueError('Benchmark collection lifecycle source/prompt contract changed or is unpinned')
    if config.get('reward_protocol'):
        from .judge import validate_judge_config
        metadata = validate_judge_config(config['judge'])
        if metadata['protocol'] != config['reward_protocol']:
            raise ValueError('Controller and judge reward protocols differ')
        from .benchmark_experience import provenance
        current_experience = provenance(Path(config['judge']['benchmark_source']).parent)
        if config.get('experience', {}).get('benchmark_provenance') != current_experience:
            raise ValueError('Benchmark online experience source/prompt contract changed or is unpinned')
        from .policy import sampling_boundary_contract
        generation = sampling_boundary_contract()
        if config.get('sampling_boundary_contract') != generation:
            raise ValueError('Benchmark generation boundary contract changed or is unpinned')
        if (config['sampling'].get('max_new_tokens') != generation['max_new_tokens']
                or config['max_seq_length'] != generation['max_seq_length']):
            raise ValueError('Generation and context budgets must match the pinned single-turn benchmark')
        if config.get('recovery'):
            raise ValueError('A changed reward protocol requires a fresh run, not old scored-batch recovery')


def plan(config, *, smoke=False):
    from .docker_nodes import load_nodes
    validate_config(config)
    launch = read(config['training_config'])['launch']
    from .task_sampling import tasks_for_run
    tasks, schedule = tasks_for_run(config, smoke=smoke)
    max_nodes = int(config['rollout'].get('max_local_nodes', 4))
    if not config['rollout'].get('local_sampling_enabled', True):
        max_nodes = 0
    turn_tasks = sum(t.get('training_mode', 'turn') == 'turn' for t in tasks)
    e2e_tasks = sum(t.get('training_mode', 'turn') in ('turn', 'e2e', 'e2e_venus') for t in tasks)
    return {'execute': False, 'tasks': len(tasks), 'trunks_per_task': 4,
            'max_selected_nodes_per_trunk': max_nodes, 'extra_candidates_per_node': 7,
            **({'sampling_steps': len(schedule['steps']), 'optimizer_update_limit': config['max_optimizer_updates'],
                'independent_groups': sum(t.get('training_mode')=='independent' for t in tasks),
                'independent_candidates_per_group':8,'max_siblings':e2e_tasks*4}
               if config.get('predicate_sibling') else {}),
            **({'curriculum_mode': config['curriculum']['mode'],
                'sampling_policy': schedule.get('sampling_policy'),
                'bucket_weights': schedule.get('bucket_weights'),
                'exclude_exhausted_buckets': schedule.get('exclude_exhausted_buckets'),
                'bucket_step_counts': schedule.get('updates', {}),
                'bucket_exhaustion_step': schedule.get('bucket_exhaustion_step', {}),
                'e2e_scripts': sum(t.get('training_mode') in ('e2e', 'e2e_venus') for t in tasks),
                'e2e_single_scripts': sum(t.get('training_mode') in ('e2e', 'e2e_venus') and not t.get('is_multitask') for t in tasks),
                'e2e_multitask_scripts': sum(t.get('training_mode') in ('e2e', 'e2e_venus') and t.get('is_multitask') for t in tasks),
                'single_step_tasks': sum(t.get('training_mode') in ('single_step', 'single_step_venus') for t in tasks),
                'kaiyuan_qa_tasks': sum(t.get('training_mode') == 'kaiyuan_qa' for t in tasks),
                'e2e_multitask_per_step_histogram': schedule.get('e2e_multitask_per_step_histogram', {}),
                'e2e_system_prompt_prefix': config.get('e2e_system_prompt_prefix'),
                'e2e_system_prompt_sha256': canonical_hash(config['e2e_system_prompt']) if config.get('e2e_system_prompt') else None,
                'e2e_include_task_slate': bool(config.get('e2e_include_task_slate', False))}
               if config.get('unified_4bucket') else {}),
            'max_real_trunks': len(tasks) * 4 + 4*sum(t.get('training_mode')=='independent' for t in tasks), 'max_extra_candidates': e2e_tasks * 4 * max_nodes * 7,
            'turn_scripts': turn_tasks, 'duplex_scripts': sum(t.get('training_mode')=='duplex' for t in tasks),
            'direct_tasks': sum(t.get('training_mode')=='direct' for t in tasks),
            'task_schedule_hash': schedule['schedule_hash'] if schedule else None,
            'docker_nodes': [node['name'] for node in load_nodes(config)],
            **({'nex_instances_per_e2e_step': 0,
                'e2e_backend': 'simulated_backbrain_v1'}
               if (config.get('sim_backbrain') or {}).get('enabled') else
               ({'nex_instances_per_e2e_step': config['nex']['max_instances'],
                 'nex_docker_cpu_per_trajectory': config['nex']['docker_cpu'],
                 'nex_main_cpu_per_trajectory': config['nex']['main_cpu']} if config.get('nex') else {})),
            'initial_checkpoint': config['initial_checkpoint'], 'training_gpus':
                len(launch['ray_node_ips']) * launch['gpus_per_node'],
            'trainable': ['llm', 'audio_projection_layer'], 'frozen_talker': True,
            'task_manifest': config['tasks_manifest'], 'online_data_gate': read(
                str(config['tasks_manifest']) + '.manifest.json').get('online_data_gate_passed', False),
            'probing_or_connections': 0}


def assert_online_data(config):
    path = config['tasks_manifest']
    meta = read(str(path) + '.manifest.json')
    if not meta.get('online_data_gate_passed'):
        raise ValueError('Task/benchmark split is unresolved; see data/benchmark_overlap_audit.json')
    expected = meta.get('output_sha256')
    if not expected or sha256_file(path) != expected:
        raise ValueError('Approved task manifest changed')
    if not config.get('native', {}).get('behavior_applicability_confirmed', False):
        raise ValueError('Refusal/cancellation terminal reward applicability is awaiting user choice')
    if config.get('native', {}).get('goal_applicability_confirmed') is False:
        raise ValueError('Unverified changed-goal terminal applicability is awaiting user choice')


def policy_fingerprint(checkpoint):
    """Hash actual model bytes, never infer a policy version from its pathname."""
    root = Path(checkpoint).resolve()
    weights = sorted(set(root.glob('*.safetensors')) | set(root.glob('pytorch_model*.bin')))
    if not weights:
        raise ValueError('Checkpoint has no model weight files: ' + str(root))
    metadata = sorted(set(root.glob('*.json')) | set(root.glob('*.model')))
    files = {p.name: sha256_file(p) for p in weights + metadata}
    return {'path': str(root), 'files': files, 'sha256': canonical_hash(files)}


def wait_for_task_images(config, tasks):
    from .runtime import manifest_entry
    directory = config.get('docker', {}).get('image_readiness_directory')
    if not directory:
        return
    required = {manifest_entry(task)['image_id'] for task in tasks if task['pipeline'] not in ('multitask','independent')}
    deadline = time.monotonic() + 7200
    while True:
        pending = {}
        for name in config['docker']['selected_nodes']:
            path = Path(directory) / ('images-' + name + '.json')
            status = read(path) if path.exists() else {}
            if status.get('status') == 'failed':
                raise RuntimeError('Original image loading failed on ' + name)
            absent = required - set(status.get('loaded', []))
            if absent:
                pending[name] = len(absent)
        if not pending:
            return
        print(json.dumps({'stage': 'waiting_original_images', 'missing_for_batch': pending}), flush=True)
        if time.monotonic() >= deadline:
            raise TimeoutError('Original image readiness exceeded two hours')
        time.sleep(30)


def validate_live_speech_chain(config, pool, directory, version):
    """One non-executing audio conversation before allocating task sandboxes."""
    receipt = Path(directory) / 'LIVE_SPEECH_CHAIN.json'
    if receipt.exists() or not config.get('rollout', {}).get('validate_live_speech_chain'):
        return
    from .speech import recognize
    from .speech import SpeechClient
    audio = asyncio.run(SpeechClient(config['speech'], voice_key='rl-service-check').user_audio(
        'Hello. Please say hello back.'))
    sample = {'id': 'rl-service-check', 'turns': [
        {'role': 'system', 'text': 'You are a helpful voice assistant. Reply briefly to the user.', 'meta': {'supervise': False}},
        {'role': 'user', 'audio_in': {'path': audio['path'], 'sample_rate': audio['sample_rate']}, 'meta': {'supervise': False}}],
        'tools': [], 'caps': {'has_audio_in': True, 'has_text_out': True}, 'meta': {'paradigm': 'turn'}}
    prefix = post_json(pool.policy_endpoints[0] + '/prefix', {'sample': sample})
    candidate = post_json(pool.policy_endpoints[0] + '/sample', {
        **prefix, 'candidate_id': 'service-check-c0', 'index': 0, 'decision_id': 'service-check',
        'seed': 20261107, 'sampling': config['sampling']})
    require_complete_candidate(candidate, Path(directory) / 'sampling_failures.jsonl',
                               stage='live_service_check', prefix_hash=prefix['prefix_hash'])
    speech = next((i for i, item in enumerate(candidate.get('output', [])) if item.get('type') == 'message'), None)
    if speech is None:
        raise RuntimeError('Live policy check produced no public speech')
    if config['speech']['delivery_mode'] == 'text_direct':
        public = '\n'.join(part.get('text', '') for part in candidate['output'][speech]['content'])
        output_audio = None
        write_new(receipt, {'policy_version': version, 'input_audio': audio, 'candidate': candidate,
                            'output_audio': output_audio, 'public_text': public, 'delivery_mode': 'text_direct',
                            'asr_calls': 0, 'talker_calls': 0, 'tool_executions': 0})
        print(json.dumps({'stage': 'live_audio_input_text_output_passed', 'receipt': str(receipt)}), flush=True)
        return
    output_audio = post_json(pool.policy_endpoints[0] + '/speak', {
        'candidate': candidate, 'prefix': prefix['prefix'], 'part_index': speech,
        'output_dir': str(Path(directory) / 'service_check_audio')})
    transcript = recognize(output_audio, pool.asr_endpoint)
    if not transcript['text'].strip():
        raise RuntimeError('Live public speech ASR was empty')
    write_new(receipt, {'policy_version': version, 'input_audio': audio, 'candidate': candidate,
                        'output_audio': output_audio, 'asr': transcript, 'tool_executions': 0})
    print(json.dumps({'stage': 'live_speech_chain_passed', 'receipt': str(receipt)}), flush=True)


def run_identity(config, *, smoke, train):
    root = Path(__file__).resolve().parents[1]
    result = {'config_hash': canonical_hash(config), 'smoke': smoke, 'train': train,
            'task_manifest_sha256': sha256_file(config['tasks_manifest']),
            'training_config_sha256': sha256_file(config['training_config']),
            'source_sha256': canonical_hash({str(p.relative_to(root)): sha256_file(p)
                for p in sorted((root / 'grl').glob('*.py'))}),
            'specification_sha256': sha256_file(root / 'README.md')}
    if config.get('reward_protocol'):
        from .judge import validate_judge_config
        result['reward_protocol'] = config['reward_protocol']
        result['benchmark_reward_contract'] = validate_judge_config(config['judge'])
        result['benchmark_experience_contract'] = config['experience']['benchmark_provenance']
        result['sampling_boundary_contract'] = config['sampling_boundary_contract']
    if config.get('collection_lifecycle'):
        result['benchmark_lifecycle_contract'] = config['collection_lifecycle']
    if config.get('simulator_protocol'):
        result['benchmark_simulator_contract'] = config['simulator_protocol']
    if config.get('advantages', {}).get('mode') == 'separate_channel_token_mean_v2':
        result['two_channel_specification_sha256'] = sha256_file(root / 'README_REWARD_TWO_CHANNELS.md')
        result['loss_version'] = config['advantages']['mode']
    return result


def branch_placement(config, group_id, branch_id, index, attempt, endpoints, nodes, group_index=None):
    """Balance 32 initial branches; retry routing never changes their random seed."""
    if config.get('docker', {}).get('dispatch_mode') == 'balanced_branch_slots_v1':
        if type(group_index) is not int or group_index < 0:
            raise ValueError('Balanced dispatch requires the batch group index')
        slot = group_index * 4 + index
        worker = group_index if config.get('curriculum') else slot % len(endpoints)
        return endpoints[worker], nodes[(slot + attempt) % len(nodes)]['name']
    return (endpoints[int(canonical_hash(branch_id)[:8], 16) % len(endpoints)],
            nodes[(int(canonical_hash(group_id)[:8], 16) + index + attempt) % len(nodes)]['name'])


async def collect_group(config, config_path, task, group_dir, endpoints, *, policy_version, batch_id,
                        node_gates=None, group_index=None, nex_pool=None, nex_episode=None):
    from .docker_nodes import SevenNodeDispatcher
    if (config['speech'].get('placement') == COLOCATED_COSYVOICE
            and not config['speech'].get('tts_router_endpoint')
            and len(config['speech'].get('tts_endpoints', ())) <= 8
            and config.get('active_mode') not in ('mixed', 'e2e', 'e2e_venus')):
        # Other groups can retire their GPUs as soon as their four samples finish.
        local_tts = config['speech']['tts_endpoints'][group_index]
        config = {**config, 'speech': {**config['speech'], 'tts_endpoint': local_tts, 'tts_endpoints': [local_tts]}}
    group_dir = Path(group_dir)
    group_dir.mkdir(parents=True, exist_ok=True)
    task_path = group_dir / 'task.json'
    if not task_path.exists():
        write_new(task_path, task)
    elif canonical_hash(read(task_path)) != canonical_hash(task):
        raise ValueError('Resume task identity changed')
    group_id = batch_id + '-' + task['sample_id']
    from .openai_actors import PROVIDER, episode_models, task_models
    if config.get('actor_provider') == PROVIDER and nex_pool is None:
        selection = task_models(config['seed'], task['sample_id'])
        receipt = group_dir / 'actor_models.json'
        if not receipt.exists():
            write_new(receipt, selection)
        elif read(receipt) != selection:
            raise ValueError('Saved simulator/backbrain model selection differs for this task')
    scored = group_dir / 'group.scored.json'
    if scored.exists():
        result = read(scored)
        if result['group_id'] != group_id or result.get('policy_version') != policy_version:
            raise ValueError('Persisted group belongs to another batch or policy')
        if result.get('reward_protocol') != config.get('reward_protocol'):
            raise ValueError('Persisted group uses a different reward protocol')
        return result
    sim_enabled = bool((config.get('sim_backbrain') or {}).get('enabled'))
    if not sim_enabled and nex_pool is None and task['source'] == 'agent_world_model' and config['native'].get('awm_engine_image'):
        from .awm_preparation import prepare_group
        from .docker_nodes import require_nodes
        nodes = require_nodes(config)
        preparation_node = nodes[int(canonical_hash(group_id)[:8], 16) % len(nodes)]
        if node_gates is None:
            template = await prepare_group(config, task, policy_version, preparation_node)
        else:
            # Template preparation also occupies this Docker node's capacity.
            async with node_gates[preparation_node['name']]:
                template = await prepare_group(config, task, policy_version, preparation_node)
        config = copy.deepcopy(config)
        config['awm_initial_template'] = template
    branches = []
    from .predicate_replay_restart import recovery_group
    saved_parents, replay_attempts = recovery_group(config, task, group_dir, batch_id, policy_version)

    async def trunk(index):
        if index in saved_parents:
            return saved_parents[index]
        if str(index) in retained:
            return copy.deepcopy(retained[str(index)])
        first_attempt = replay_attempts.get(index, 0)
        import_spec = config.get('parent_import')
        if import_spec and batch_id == f"batch-{import_spec['batch_index']:05d}":
            from .predicate_parent_import import import_parent
            parent = await asyncio.to_thread(import_parent, config, task, group_dir, index,
                                             policy_version=policy_version, batch_id=batch_id,
                                             endpoint=endpoints[group_index])
            if parent is not None:
                return parent
            source_slot = Path(import_spec['source_batch']) / task['sample_id'] / f'branch-{index}'
            previous = sorted(source_slot.glob('attempt-*'), key=lambda p: int(p.name.split('-')[-1]))
            if previous and not (previous[-1] / 'NEX_ACCEPTANCE.json').exists():
                first_attempt = int(previous[-1].name.split('-')[-1])
        logical_id = group_id + '-b' + str(index)
        logical_dir = group_dir / ('branch-' + str(index))
        logical_dir.mkdir(parents=True, exist_ok=True)
        attempts = int(config['rollout'].get('technical_retries', 3)) + 1
        if repair and config.get('maas_http_retry_delays'):
            from .batch_repair import authorized_repair_attempts
            attempts = authorized_repair_attempts(config, logical_dir, logical_id, attempts)
        wall_clock_limit = branch_wall_clock_for_task(config, task)
        branch_started_at = time.monotonic()
        branch_deadline = (branch_started_at + float(wall_clock_limit)) if wall_clock_limit is not None else None
        from .local_docker_transport import BranchWallClockTimeout
        result = None
        for attempt in range(first_attempt, attempts):
            branch_id = logical_id + '-a' + str(attempt)
            branch_dir = logical_dir / ('attempt-' + str(attempt))
            branch_dir.mkdir(parents=True, exist_ok=True)
            seed = int(canonical_hash([config['seed'], branch_id])[:15], 16)
            if branch_deadline is not None and time.monotonic() >= branch_deadline:
                elapsed = round(time.monotonic() - branch_started_at, 3)
                if result is None:
                    result = {'branch_id': branch_id, 'seed': seed, 'status': 'technical_failed',
                              'termination': 'branch_wall_clock_timeout',
                              'task_reward': {'status': 'infrastructure_error', 'y': None, 'e': None,
                                              'evidence': {'error_type': 'BranchWallClockTimeout',
                                                           'reason': 'branch_wall_clock_timeout',
                                                           'wall_clock_limit_seconds': float(wall_clock_limit),
                                                           'elapsed_seconds': elapsed}},
                              'decisions': [], '_branch_directory': str(branch_dir)}
                break
            if sim_enabled:
                endpoint = endpoints[group_index]
            elif nex_pool is not None:
                endpoint = endpoints[group_index]
            else:
                from .docker_nodes import require_nodes
                endpoint, node_name = branch_placement(config, group_id, branch_id, index, attempt,
                                                       endpoints, require_nodes(config), group_index)
            branch_config = copy.deepcopy(config)
            branch_config.update(policy_version=policy_version, policy_endpoint=endpoint,
                                 logical_branch_id=logical_id, reject_terminal_backend_errors=True)
            def _comparable_branch_cfg(c):
                out = copy.deepcopy(c)
                sp = out.get('speech')
                if isinstance(sp, dict):
                    for k in ('tts_endpoint', 'tts_endpoints', 'extra_tts_endpoints',
                              'tts_router_endpoint', 'tts_router_port'):
                        sp.pop(k, None)
                return out

            path = branch_dir / 'config.json'
            if not path.exists():
                write_new(path, branch_config)
            elif canonical_hash(_comparable_branch_cfg(read(path))) != canonical_hash(_comparable_branch_cfg(branch_config)):
                raise ValueError('Resume attempted to change branch policy/environment configuration')
            timed_out_wall_clock = False
            try:
                if sim_enabled:
                    from .predicate_curriculum import data as pred_data
                    from .sim_clock_episode import load_backend_script_for_task, run_sim_parent_episode
                    pred_record = pred_data(branch_config)[3][task['sample_id']]
                    backend_script = await asyncio.to_thread(load_backend_script_for_task, branch_config, task['sample_id'])
                    if branch_deadline is not None:
                        remaining = branch_deadline - time.monotonic()
                        if remaining <= 0:
                            raise BranchWallClockTimeout('Simulated branch exceeded wall-clock watchdog before start')
                        try:
                            async with asyncio.timeout(remaining):
                                result = await run_sim_parent_episode(
                                    config=branch_config,
                                    task=task,
                                    pred_record=pred_record,
                                    backend_script=backend_script,
                                    branch_dir=branch_dir,
                                    branch_id=branch_id,
                                    seed=seed,
                                    policy_version=policy_version,
                                    policy_endpoint=endpoint,
                                )
                        except TimeoutError as error:
                            raise BranchWallClockTimeout('Simulated branch exceeded 15min wall-clock watchdog') from error
                    else:
                        result = await run_sim_parent_episode(
                            config=branch_config,
                            task=task,
                            pred_record=pred_record,
                            backend_script=backend_script,
                            branch_dir=branch_dir,
                            branch_id=branch_id,
                            seed=seed,
                            policy_version=policy_version,
                            policy_endpoint=endpoint,
                        )
                elif nex_pool is not None:
                    from .local_docker_transport import collect_native_branch
                    async def episode(sandbox):
                        models = await asyncio.to_thread(episode_models, branch_config, task)
                        return await nex_episode(sandbox, config=branch_config, task=task,
                            directory=branch_dir, group_directory=group_dir, seed=seed, branch_id=branch_id,
                            actor_models=models)
                    lease_path = branch_dir / 'NEX_INSTANCE.json'
                    acceptance_path = branch_dir / 'NEX_ACCEPTANCE.json'
                    if (lease_path.is_file() and acceptance_path.is_file()
                            and read(lease_path)['cleanup'] == 'confirmed'):
                        lease, receipt = read(lease_path), read(acceptance_path)
                        result = read(branch_dir / 'branch.json')
                        if (receipt['sandbox_id'] != lease['sandbox_id'] or
                                any(x['branch_id'] != branch_id for x in (lease, receipt, result)) or
                                result['policy_version'] != policy_version):
                            raise ValueError('Finalized NEX attempt differs from its policy or lease')
                    elif (lease_path.is_file() and (branch_dir / 'WALL_CLOCK_TIMEOUT.json').is_file()
                            and read(lease_path)['cleanup'] == 'confirmed'):
                        raise BranchWallClockTimeout('Saved NEX attempt exceeded the branch wall-clock timeout')
                    else:
                        result = await collect_native_branch(nex_pool, branch_dir, branch_id, episode,
                            no_progress_seconds=config['rollout']['no_progress_seconds'],
                            docker_memory=config['nex'].get('docker_memory_by_source', {}).get(task['source']),
                            deadline=branch_deadline, wall_clock_limit_seconds=wall_clock_limit)
                else:
                    dispatcher = SevenNodeDispatcher(branch_config, path)
                    if node_gates is not None:
                        dispatcher.semaphores = node_gates
                    if branch_deadline is not None:
                        remaining = branch_deadline - time.monotonic()
                        if remaining <= 0:
                            raise BranchWallClockTimeout('Branch wall-clock timeout exceeded before dispatch')
                        try:
                            async with asyncio.timeout(remaining):
                                result = await dispatcher.run(task_path, branch_dir, seed, branch_id,
                                                              execute=True, node_name=node_name)
                        except TimeoutError as error:
                            raise BranchWallClockTimeout('Branch exceeded wall-clock timeout') from error
                    else:
                        result = await dispatcher.run(task_path, branch_dir, seed, branch_id, execute=True,
                            node_name=node_name)
            except Exception as error:
                timed_out_wall_clock = isinstance(error, BranchWallClockTimeout)
                finished = branch_dir / 'PROCESS_FINISHED.json'
                nex_lease = branch_dir / 'NEX_INSTANCE.json'
                if sim_enabled:
                    clean = True
                elif nex_pool is not None:
                    clean = (read(nex_lease)['cleanup'] == 'confirmed'
                             if nex_lease.is_file() else timed_out_wall_clock)
                else:
                    clean = (finished.exists() and read(finished).get('cleanup_complete')) or (
                        timed_out_wall_clock and not finished.exists() and not (branch_dir / 'STARTED.json').exists()
                    )
                if getattr(error, 'status_code', None) in (401,403) or not clean:
                    # Never replay an ambiguous live process or reuse dirty state.
                    raise RuntimeError('Unfinalized attempt requires inspection: ' + str(branch_dir)) from error
                if timed_out_wall_clock:
                    elapsed = round(time.monotonic() - branch_started_at, 3)
                    result = {'branch_id': branch_id, 'seed': seed, 'status': 'technical_failed',
                              'termination': 'branch_wall_clock_timeout',
                              'task_reward': {'status': 'infrastructure_error', 'y': None, 'e': None,
                                              'evidence': {'error_type': 'BranchWallClockTimeout',
                                                           'reason': 'branch_wall_clock_timeout',
                                                           'wall_clock_limit_seconds': float(wall_clock_limit),
                                                           'elapsed_seconds': elapsed}},
                              'decisions': []}
                else:
                    result = {'branch_id': branch_id, 'seed': seed, 'status': 'technical_failed',
                              'termination': type(error).__name__, 'task_reward': {'status': 'infrastructure_error',
                              'y': None, 'e': None, 'evidence': {'error_type': type(error).__name__}}, 'decisions': []}
            result['_branch_directory'] = str(branch_dir)
            valid = (result.get('status') in {'complete', 'completed', 'succeeded', 'record_complete'}
                     and result.get('task_reward', {}).get('status') in {'valid', 'ok'})
            if not valid and (
                config.get('penalize_incomplete_generation', True)
                or config.get('penalize_context_exhausted', True)
            ):
                decs = result.get('decisions') or []
                if not decs and (branch_dir / 'decisions.jsonl').is_file():
                    decs = list(rows(branch_dir / 'decisions.jsonl'))
                has_incomp = config.get('penalize_incomplete_generation', True) and any(
                    (d.get('candidates') or [{}])[0].get('status') == 'incomplete_generation'
                    and (d.get('candidates') or [{}])[0].get('token_ids')
                    and (d.get('candidates') or [{}])[0].get('old_logprobs')
                    for d in decs
                )
                has_ctx_exhausted = False
                if not has_incomp and config.get('penalize_context_exhausted', True) and decs:
                    has_ctx_exhausted = any(
                        (d.get('candidates') or [{}])[0].get('status') == 'context_exhausted'
                        for d in decs
                    )
                    if not has_ctx_exhausted and (branch_dir / 'sampling_failures.jsonl').is_file():
                        has_ctx_exhausted = any(
                            (sf.get('candidate') or {}).get('status') == 'context_exhausted'
                            for sf in rows(branch_dir / 'sampling_failures.jsonl')
                        )
                if has_incomp or has_ctx_exhausted:
                    pen_reason = (
                        'incomplete_generation_penalized'
                        if has_incomp
                        else 'context_exhausted_penalized'
                    )
                    per_task_zero = {
                        tid: {'status': 'valid', 'y': 0, 'evidence': {'reason': pen_reason}}
                        for tid in (task.get('task_ids') or [])
                    }
                    extra_state = {}
                    if 'initial_state' not in result and (branch_dir / 'initial_state.json').is_file():
                        extra_state['initial_state'] = read(branch_dir / 'initial_state.json')
                    result = {
                        **result,
                        **extra_state,
                        'policy_version': result.get('policy_version') or policy_version,
                        'status': 'complete',
                        pen_reason: True,
                        'decisions': decs,
                        'task_reward': {
                            'status': 'valid',
                            'y': 0,
                            'reason': pen_reason,
                            'evidence': {
                                'reason': pen_reason,
                                **({'per_task': per_task_zero} if per_task_zero else {}),
                            },
                            **({'per_task': per_task_zero} if per_task_zero else {}),
                        },
                    }
                    valid = True
            if valid and retained and config.get('maas_http_retry_delays'):
                expected_states = {b['initial_state']['initial_state_hash'] for b in retained.values()}
                actual_state = result['initial_state']['initial_state_hash']
                if expected_states != {actual_state}:
                    # The native trial is genuine, but its outcome cannot enter this retained group.
                    evidence = {'reason': 'repair_initial_state_mismatch', 'expected': sorted(expected_states),
                                'actual': actual_state}
                    from .recovery import _write_identical
                    _write_identical(branch_dir / 'STATE_MISMATCH.json', evidence)
                    result = {**result, 'status': 'technical_failed', 'termination': evidence['reason'],
                              'task_reward': {'status': 'infrastructure_error', 'y': None, 'evidence': evidence},
                              'decisions': []}
                    valid = False
            if (not repair and config.get('advantages', {}).get('mode') == 'separate_channel_token_mean_v2'
                    and result.get('status') in {'complete', 'completed', 'succeeded', 'record_complete'}):
                # A completed rollout with unavailable native acceptance still
                # supplies independent local8 evidence. Never manufacture y=0.
                return result
            if valid:
                return result
            deadline_reached = timed_out_wall_clock or (
                branch_deadline is not None and time.monotonic() >= branch_deadline
            )
            retry_record = {'attempt': attempt, 'branch_id': branch_id, 'status': result.get('status'),
                            'reward_status': result.get('task_reward', {}).get('status'),
                            'next_attempt': None if deadline_reached else (attempt + 1 if attempt + 1 < attempts else None)}
            if deadline_reached:
                retry_record['reason'] = 'branch_wall_clock_timeout'
                retry_record['elapsed_seconds'] = round(time.monotonic() - branch_started_at, 3)
            retry_log = logical_dir / 'retries.jsonl'
            if not retry_log.exists() or retry_record not in rows(retry_log):
                append(retry_log, retry_record)
            if deadline_reached:
                break
        # Failed attempts remain on disk but must not become training data.
        result['decisions'] = []
        result['public_dialogue'] = None
        return result

    repair_path = group_dir / 'GROUP_REPAIR.json'
    repair = read(repair_path) if repair_path.exists() else None
    retained = repair['retained_scored_branches'] if repair else {}
    if repair and (not config.get('batch_repair') or repair['policy_version'] != policy_version):
        raise ValueError('Unapproved or mismatched group repair')
    gathered = await asyncio.gather(*(trunk(index) for index in range(4)), return_exceptions=True)
    errors = [value for value in gathered if isinstance(value, BaseException)]
    if errors:
        raise errors[0]
    branches = gathered
    if repair and any(b.get('status') not in {'complete', 'completed', 'succeeded', 'record_complete'}
                      or b.get('task_reward', {}).get('status') not in {'valid', 'ok'} for b in branches):
        raise RuntimeError('Repaired branches remain invalid; stop before updating a partial repair batch')
    if config.get('predicate_sibling'):
        from .predicate_episode import grade_parent
        await asyncio.gather(*(asyncio.to_thread(grade_parent, config, task, b)
                               for index, b in enumerate(branches) if index not in saved_parents))
        return dict(group_id=group_id, sample_id=task['sample_id'], mode='turn',
                    reward_protocol=config['reward_protocol'], policy_version=policy_version, branches=branches)
    return await score_group(config, task, group_dir, endpoints, branches,
                              policy_version=policy_version, batch_id=batch_id,
                              pre_scored_branch_ids={b['branch_id'] for b in retained.values()})


async def score_group(config, task, group_dir, endpoints, branches, *, policy_version, batch_id,
                      pre_scored_branch_ids=()):
    """Score original completed branches without executing their environments.

    Online collection and explicit same-policy recovery share this exact path,
    including independent initial-state checks and the original reward gates.
    Callers provide unscored native branch records, never previously invalidated
    experience rewards from group.scored.json.
    """
    from .runtime import validate_group_initial_states
    group_dir = Path(group_dir)
    group_id = batch_id + '-' + task['sample_id']
    if 'policy_worker' in task:
        endpoints = [endpoints[task['policy_worker']]]
    scored = group_dir / 'group.scored.json'
    if scored.exists():
        result = read(scored)
        if result['group_id'] != group_id or result.get('policy_version') != policy_version:
            raise ValueError('Persisted group belongs to another batch or policy')
        if result.get('reward_protocol') != config.get('reward_protocol'):
            raise ValueError('Persisted group uses a different reward protocol')
        return result
    valid_branches = [b for b in branches if b.get('status') in {'complete', 'completed', 'succeeded', 'record_complete'}
                      and b.get('task_reward', {}).get('status') in {'valid', 'ok'}]
    try:
        if valid_branches and pre_scored_branch_ids and config.get('maas_http_retry_delays'):
            from .batch_repair import validate_repaired_states
            state_hash = validate_repaired_states(valid_branches, config)
        else:
            state_hash = validate_group_initial_states(valid_branches, allow_partial=True) if valid_branches else None
    except (KeyError, ValueError, RuntimeError) as error:
        if pre_scored_branch_ids:
            raise RuntimeError('Repaired group initial states differ; preserve retained scores and stop') from error
        state_hash = None
        for branch in branches:
            branch['task_reward'].update(status='initial_state_unverified', y=None,
                                          initial_state_error=type(error).__name__)
    from .judge import backend, build_checklist, score_candidates, experience
    script = read(task['script_ref']['path'])
    if task.get('pipeline') == 'multitask':
        from .multitask_runtime import persona_for_task
        persona = persona_for_task(task)
    else:
        persona = script['persona']
    for branch in branches:
        if branch['branch_id'] in pre_scored_branch_ids:
            continue
        if not branch['decisions']:
            continue
        judge = backend(config['judge'])
        directory = Path(branch['_branch_directory'])
        record_path = directory / 'training_record.json'
        prepared_record = read(record_path) if record_path.exists() else {}
        main_rules = prepared_record.get('rules')
        if main_rules:
            main_rules = {'source': 'authored_e2e_checklist',
                          'frontend_checklist': main_rules.get('frontend_checklist', main_rules)}
        else:
            # The current single authoring schema deliberately has no rules
            # artifact. Instantiate the four criteria from its behavior spec;
            # never falsely label these as pre-existing four checklist rules.
            from .runtime import main_node_ids
            main_ids = main_node_ids(script)
            main_rules = {'source': 'authored_single_behavior_specification',
                'behavior_id': script.get('behavior_id'),
                'main_interactions': [n for n in script.get('agenda', []) if n.get('node_id', n.get('id')) in main_ids],
                'response_policy': script.get('response_policy'),
                'target_request_spec': script.get('target_request_spec'),
                'permission_policy': prepared_record.get('permission_policy')}
        # Label only the evaluator's copy after rollout, using accepted host receipts.
        # Frontend instructions, input IDs, and native model history stay blind.
        idle_ids, idle_references = set(), {}
        if branch.get('attempt_dir') and config.get('training_chitchat'):
            from .training_chitchat import accepted_references
            idle_references = accepted_references(directory, branch['attempt_dir'],
                                                   multitask=task.get('pipeline') == 'multitask')
            idle_ids = set(idle_references)
        elif branch.get('attempt_dir'):
            attempt = Path(branch['attempt_dir'])
            if (attempt/'state.json').is_file():
                receipts = read(attempt/'state.json').get('receipts', {})
                idle_ids.update(k for k,v in receipts.items() if v.get('purpose') == 'chitchat')
            if (attempt/'public_dialogue.jsonl').is_file():
                with (attempt/'public_dialogue.jsonl').open() as events:
                    for line in events:
                        message = json.loads(line)
                        if message.get('role') == 'user' and message.get('speech_kind') == 'chitchat':
                            idle_ids.add(message['id'])
        eligible_decisions = branch['decisions']
        for decision in eligible_decisions:
            event = decision.get('input_event', {})
            if event.get('source') == 'user' and event.get('input_id') in idle_ids:
                event['delivered_behavior_id'] = 'CHITCHAT'
                if event['input_id'] in idle_references:
                    decision['chitchat_reference_evaluator_only'] = idle_references[event['input_id']]
            elif event.get('source') == 'user' and 'main_interaction' in event.get('tags', []):
                # Evaluator-only actual delivery metadata; never expose agenda
                # to the policy or apply a future QUERY_REASON to initial input.
                event['delivered_behavior_id'] = script.get('behavior_id') or task.get('behavior_id')
        if config.get('reward_protocol') == 'benchmark_single_turn_snapshot':
            from .benchmark_boundaries import input_owned_decisions
            eligible_decisions, boundary_audit = input_owned_decisions(
                branch['decisions'], benchmark_source=config['judge']['benchmark_source'])
            branch['benchmark_boundary_audit'] = boundary_audit
            # Scoring uses only the actual visible prefix and evaluator persona.
            # A future authored main interaction is never a rule for this input.
            main_rules = None
        selection = select_decisions(eligible_decisions if config['rollout'].get('local_sampling_enabled', True) else [], seed=branch['seed'],
                                     max_nodes=int(config['rollout'].get('max_local_nodes', 4)),
                                     strategy=config['rollout'].get('local_node_selection', 'priority'))
        branch['selection'] = selection
        selected = set(selection['selected_ids'])
        for decision in branch['decisions']:
            decision['selected'] = decision['decision_id'] in selected
            if not decision['selected']:
                continue
            node_dir = directory / 'nodes' / decision['decision_id']
            node_dir.mkdir(parents=True, exist_ok=True)
            for attempt in range(config['judge']['retries'] + 1):
                try:
                    if (task.get('pipeline') != 'multitask' and
                            config.get('simulator_protocol', {}).get('mode') == 'benchmark_e2e_all_tasks'):
                        from .benchmark_literal_notes import attach_evaluator_context
                        decision.update(attach_evaluator_context(decision, Path(branch['attempt_dir']),
                            task['sample_id'], root=config['judge']['benchmark_source']))
                    decision['checklist'] = await asyncio.to_thread(build_checklist, decision, persona=persona,
                                                                   main_rules=main_rules, judge=judge, directory=node_dir)
                    break
                except Exception as error:
                    append(node_dir / 'errors.jsonl', {'stage': 'checklist', 'attempt': attempt,
                                                      'error_type': type(error).__name__})
            if 'checklist' not in decision:
                continue
            async def collect_candidate(index):
                candidate_id = decision['decision_id'] + '-c' + str(index)
                destination = node_dir / (candidate_id + '.json')
                if destination.exists():
                    candidate = read(destination)
                else:
                    seed = int(canonical_hash([branch['seed'], decision['decision_id'], index])[:15], 16)
                    request = {'candidate_id': candidate_id, 'index': index, 'seed': seed,
                               'decision_id': decision['decision_id'], 'prefix': decision['prefix'],
                               'prefix_hash': decision['prefix_hash'], 'policy_version': policy_version,
                               'sampling': config['sampling']}
                    endpoint = endpoints[index % len(endpoints)]
                    candidate = None
                    for attempt in range(config['rollout'].get('candidate_retries', 2) + 1):
                        try:
                            # Immutable prefix and seed. This path has no executor.
                            candidate = await asyncio.to_thread(post_json, endpoint + '/sample', request)
                            require_complete_candidate(candidate, node_dir / 'incomplete_candidates.jsonl',
                                                       index=index, attempt=attempt)
                            write_new(destination, candidate)
                            break
                        except Exception as error:
                            candidate = None
                            append(node_dir / 'errors.jsonl', {'stage': 'candidate', 'index': index,
                                'attempt': attempt, 'error_type': type(error).__name__})
                    if candidate is None:
                        return None
                if candidate['prefix_hash'] != decision['prefix_hash'] or candidate['policy_version'] != policy_version:
                    raise ValueError('Resumed candidate belongs to a different prefix or policy')
                return candidate
            # Independent side proposals share one immutable prefix and never
            # execute tools. Submit them together so vLLM can batch decoding;
            # preserve candidate order/seeds and the existing judging sequence.
            if config.get('policy_backend') == 'native_vllm_turn':
                side_candidates = await asyncio.gather(*(collect_candidate(index) for index in range(1, 8)))
            else:
                side_candidates = [await collect_candidate(index) for index in range(1, 8)]
            decision['candidates'].extend(candidate for candidate in side_candidates if candidate is not None)
            if config['judge'].get('evidence_mode') == 'snapshot_receipt_window':
                from .local_window import complete_window, generation, prepare_window_state
                state, state_error = None, None
                if (decision['input_event']['source'] == 'user' and
                        any(generation(c).tool_first for c in decision['candidates'])):
                    try:
                        state = await asyncio.to_thread(prepare_window_state, decision, node_dir)
                    except Exception as error:
                        state_error = type(error).__name__
                        append(node_dir / 'errors.jsonl', {'stage': 'window_state', 'error_type': state_error})
                async def window_for(candidate):
                    try:
                        candidate['local_window'] = await asyncio.to_thread(complete_window,
                            decision, candidate, config=config,
                            directory=node_dir / ('window-' + candidate['candidate_id']),
                            endpoint=endpoints[candidate['index'] % len(endpoints)], state=state)
                    except Exception as error:
                        candidate['local_window'] = {'status': 'failed', 'error_type': type(error).__name__,
                                                     'state_error': state_error}
                        append(node_dir / 'errors.jsonl', {'stage': 'candidate_window',
                            'index': candidate['index'], 'error_type': type(error).__name__})
                await asyncio.gather(*(window_for(c) for c in decision['candidates']))
            await asyncio.to_thread(score_candidates, decision, persona=persona, judge=judge,
                                    directory=node_dir, seed=branch['seed'], retries=config['judge']['retries'])
        if branch.get('public_dialogue'):
            reward = branch['task_reward']
            reward.setdefault('native_status', reward.get('status'))
            reward.setdefault('native_y', reward.get('y'))
            try:
                value = await asyncio.to_thread(experience, branch, persona=persona, judge=judge, directory=directory)
                reward.update(e=value['e'], experience_status='ok', experience_evidence=value)
            except Exception as error:
                # Native acceptance and local judging are separate benchmark
                # metrics. A missing experience score is not a model failure.
                reward.update(e=None, experience_status='judge_error',
                              experience_error=type(error).__name__)
    result = {'group_id': group_id, 'policy_version': policy_version, 'sample_id': task['sample_id'], 'original_task_identity': task['original_task_identity'],
              'initial_state_hash': state_hash, 'branches': branches}
    if config.get('reward_protocol'):
        result['reward_protocol'] = config['reward_protocol']
    destination = group_dir / 'group.scored.json'
    if not destination.exists():
        write_new(destination, result)
    return result


def execute(config_path, *, smoke=False, train=False, nex_episode=None):
    from .rollout_pool import start_pool
    from .multitask_provenance import verify_runtime
    from .openai_actors import PROVIDER, api_key
    from .docker_nodes import require_nodes
    config = read(config_path)
    validate_config(config)
    sim_enabled = bool((config.get('sim_backbrain') or {}).get('enabled'))
    nex = None if sim_enabled else config.get('nex')
    if sim_enabled:
        from .openai_chat import configure_routing
        configure_routing(config)
        nodes = []
    elif nex:
        from .openai_chat import configure_routing
        configure_routing(config)
        from .training_chitchat import POLICY
        if config.get('training_chitchat') != POLICY:
            raise ValueError('NEX training requires three authored idle nodes and a 5% eligible poll')
        from .unified_4bucket import MODE as UNIFIED_4BUCKET_MODE
        expected_instances = 24 if (config.get('predicate_sibling')
                                    and config.get('curriculum', {}).get('mode') != UNIFIED_4BUCKET_MODE) else 32
        if config['docker']['selected_nodes'] or nex.get('max_instances') != expected_instances or nex.get('cpu_per_trajectory') != 4:
            raise ValueError(f'Expected {expected_instances} isolated four-vCPU NEX trajectories')
        if nex.get('main_cpu') != 1 or nex.get('docker_cpu') != 4:
            raise ValueError('Each trajectory requires one controller CPU and four Docker workload CPUs')
        if nex_episode is None:
            from .local_docker_transport import run_episode as nex_episode
        nex_key = os.environ.pop('NEX_API_KEY', None)
        if not nex_key:
            raise RuntimeError('The NEX scheduler requires NEX_API_KEY')
        nodes = []
    else:
        nodes = require_nodes(config)
    assert_online_data(config)
    verify_runtime(config)
    if config.get('actor_provider') != PROVIDER or config['judge'].get('transport') != 'maas_chat':
        raise ValueError('Online RL requires the MaaS Codex actor and MaaS judge routes')
    api_key()
    if any(not node.get('docker_daemon_id') for node in nodes):
        raise RuntimeError('The selected sandbox has no verified daemon identity')
    from .task_sampling import tasks_for_run
    tasks, schedule = tasks_for_run(config, smoke=smoke)
    if not tasks:
        raise ValueError('No selected training tasks')
    output = Path(config['run_root']).resolve()
    if not output.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError('Online output must stay in the new RL project')
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = run_identity(config, smoke=smoke, train=train)
        if nex:
            import inspect
            identity['nex_native_episode'] = {'module': nex_episode.__module__,
                'source_sha256': sha256_file(inspect.getfile(nex_episode))}
        run_manifest = output / 'RUN_MANIFEST.json'
        if run_manifest.exists():
            original = read(run_manifest)
            if original != identity:
                # A boundary receipt binds precisely one wire-protocol upgrade to a
                # completed batch. Existing batch and optimizer receipts keep their lineage.
                transition = output / 'maas_batch_transition' / 'APPLIED.json'
                if transition.is_file():
                    record = read(transition)
                    cutoff = output / 'batch-00000' / 'COMPLETE.json'
                    allowed_overrides = {
                        'source_sha256': original['source_sha256'],
                        'config_hash': original['config_hash'],
                        'training_config_sha256': original['training_config_sha256'],
                    }
                    if record.get('relocated_pinned_benchmark_root'):
                        for contract_key in ('benchmark_reward_contract', 'benchmark_experience_contract',
                                             'benchmark_lifecycle_contract', 'benchmark_simulator_contract'):
                            if contract_key in original:
                                allowed_overrides[contract_key] = original[contract_key]
                    compatible = (record.get('effective_from_batch') == 1
                        and record.get('original_manifest_sha256') == sha256_file(run_manifest)
                        and cutoff.is_file() and record.get('completed_batch_sha256') == sha256_file(cutoff)
                        and record.get('original_source_sha256') == original.get('source_sha256')
                        and record.get('active_source_sha256') == identity.get('source_sha256')
                        and record.get('original_config_hash') == original.get('config_hash')
                        and record.get('active_config_hash') == identity.get('config_hash')
                        and record.get('original_training_config_sha256', original.get('training_config_sha256')) == original.get('training_config_sha256')
                        and record.get('active_training_config_sha256', original.get('training_config_sha256')) == identity.get('training_config_sha256')
                        and {**identity, **allowed_overrides} == original)
                    if compatible:
                        identity = original
                if original != identity and sim_enabled:
                    sim_upgrade = output / 'SIM_RUNTIME_UPGRADE.json'
                    if sim_upgrade.is_file():
                        up = read(sim_upgrade)
                        if (up.get('original_manifest_sha256') == sha256_file(run_manifest)
                                and up.get('original_source_sha256') == original.get('source_sha256')
                                and up.get('active_source_sha256') == identity.get('source_sha256')
                                and up.get('original_config_hash') == original.get('config_hash')
                                and up.get('active_config_hash') == identity.get('config_hash')
                                and up.get('original_training_config_sha256') == original.get('training_config_sha256')
                                and up.get('active_training_config_sha256') == identity.get('training_config_sha256')):
                            identity = original
                if original != identity:
                    raise ValueError('Run source/config/mode changed; use a new run_root to preserve prior evidence')
        else:
            write_new(run_manifest, identity)
        if schedule is not None:
            schedule_path = output / 'TASK_SCHEDULE.json'
            if schedule_path.exists():
                if read(schedule_path) != schedule:
                    raise ValueError('Persisted random task schedule differs from this run')
            else:
                write_new(schedule_path, schedule)
        from .restart import restart_state
        startup = restart_state(config, tasks, smoke=smoke)
        checkpoint = startup['checkpoint']
        optimizer_checkpoint = startup['optimizer_checkpoint']
        replay = set(startup['replay_prefix_task_ids'])
        tasks = ([task for task in tasks[:startup['start_offset']] if task['sample_id'] in replay]
                 + tasks[startup['start_offset']:])
        if config.get('restart_from'):
            print(json.dumps({'stage': 'continuing_completed_update', **startup,
                              'remaining_tasks': len(tasks)}), flush=True)
        size = config['rollout']['scripts_per_batch']
        max_updates = config.get('max_optimizer_updates')
        completed_updates = 0
        completed_batches = skipped_updates = 0
        planned_batches = (len(tasks) + size - 1) // size
        skip_empty = skip_empty_updates(config)
        speech_chain_validated = False

        def progress(index, *, trained):
            return {'batch_index': index, 'completed_sampling_steps': completed_batches,
                'target_sampling_steps': planned_batches,
                'completed_optimizer_updates': completed_updates,
                'skipped_no_advantage_steps': skipped_updates,
                'target_optimizer_updates': None if skip_empty else max_updates,
                'optimizer_update_limit': max_updates, 'checkpoint': checkpoint,
                'last_batch_trained': trained, 'updated_at': time.time()}

        for offset in range(0, len(tasks), size):
            if max_updates is not None and completed_updates >= max_updates:
                break
            index = startup['start_batch_index'] + offset // size
            hold = output / 'PAUSE_BEFORE_BATCH.json'
            if hold.is_file() and index >= read(hold)['batch_index']:
                from .runtime import atomic
                atomic(output/'PAUSED.json', {'next_batch_index':index, 'completed_updates':completed_updates,
                                              'checkpoint':checkpoint, 'at':time.time()})
                return
            print(json.dumps({'stage': 'rollout_batch', 'index': index,
                              'scripts': len(tasks[offset:offset + size]), 'checkpoint': checkpoint}), flush=True)
            batch_dir = output / ('batch-' + str(index).zfill(5))
            completed = batch_dir / 'COMPLETE.json'
            if completed.exists():
                receipt = read(completed)
                if receipt['run_identity'] != identity:
                    raise ValueError('Completed batch belongs to a different controller configuration')
                if config.get('predicate_sibling'):
                    from .predicate_recovery import release_step
                    release_step(config, batch_dir)
                checkpoint = receipt['checkpoint']
                optimizer_checkpoint = receipt.get('optimizer_checkpoint')
                completed_updates += int(receipt['trained'])
                completed_batches += 1
                skipped_updates += int(receipt.get('skip_reason') is not None)
                continue
            frozen = policy_fingerprint(checkpoint)
            version = 'policy-' + str(index).zfill(5) + '-' + frozen['sha256'][:12]
            batch_dir.mkdir(parents=True, exist_ok=True)
            policy_file = batch_dir / 'policy.json'
            if policy_file.exists() and read(policy_file) != frozen:
                raise ValueError('Behavior checkpoint changed after batch started')
            if not policy_file.exists():
                write_new(policy_file, frozen)
            from .curriculum import batch_config
            step_config, step_config_path = batch_config(config, tasks[offset:offset + size], batch_dir)
            step_config_path = step_config_path or config_path
            mode = step_config.get('active_mode','turn')
            duplex = mode == 'duplex'
            direct = mode == 'direct'
            single_step = mode in ('single_step', 'single_step_venus')
            kaiyuan_qa = mode == 'kaiyuan_qa'
            if mode == 'e2e_venus':
                from .venus_runtime import venus_system_prompt
                step_config['active_harness'] = 'realtime_venus'
                step_config['e2e_system_prompt'] = venus_system_prompt()
                step_config['e2e_include_task_slate'] = False
                Path(step_config_path).write_text(json.dumps(step_config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            rollout_file = batch_dir / 'rollouts.json'
            if rollout_file.exists():
                batch = read(rollout_file)
                if batch['policy_version'] != version:
                    raise ValueError('Saved rollout policy differs from update initializer')
                if batch.get('reward_protocol') != config.get('reward_protocol'):
                    raise ValueError('Saved rollout uses a different reward protocol')
            else:
                recovered = None
                if index == 0 and config.get('batch_repair'):
                    from .batch_repair import prepare
                    prepare(config, tasks[offset:offset + size], batch_dir, frozen, version)
                if index == 0 and config.get('recovery', {}).get('batch0_source'):
                    from .recovery import prepare_batch0
                    recovered = prepare_batch0(config, tasks[offset:offset + size], batch_dir,
                                               policy_version=version, policy_fingerprint=frozen)
                    print(json.dumps({'stage': 'recovering_same_policy_batch0',
                        'source': config['recovery']['batch0_source'],
                        'groups': len(recovered), 'docker_replays': 0}), flush=True)
                verify_runtime(config)
                with start_pool(step_config_path, checkpoint, version) as pool:
                    live_config = read(pool.runtime_config_path)
                    if not duplex and not single_step and not kaiyuan_qa and not speech_chain_validated:
                        validate_live_speech_chain(live_config, pool, batch_dir, version)
                        speech_chain_validated = True
                    if recovered is None and not duplex and not direct and not single_step and not kaiyuan_qa:
                        wait_for_task_images(live_config, tasks[offset:offset + size])
                    async def collect():
                        if single_step:
                            from .unified_4bucket import collect_single_step
                            return await asyncio.gather(*(collect_single_step(live_config, task,
                                batch_dir / task['sample_id'], pool.policy_endpoints,
                                policy_version=version, batch_id=batch_dir.name)
                                for task in tasks[offset:offset + size]))
                        if kaiyuan_qa:
                            from .unified_4bucket import collect_kaiyuan_qa
                            return await asyncio.gather(*(collect_kaiyuan_qa(live_config, task,
                                batch_dir / task['sample_id'], pool.policy_endpoints,
                                policy_version=version, batch_id=batch_dir.name)
                                for task in tasks[offset:offset + size]))
                        if direct:
                            if live_config.get('predicate_sibling'):
                                from .contextual_turn import collect as collect_direct
                            else:
                                from .direct_turn import collect_group as collect_direct
                            return await asyncio.gather(*(collect_direct(live_config,task,batch_dir/task['sample_id'],
                                pool.policy_endpoints,policy_version=version,batch_id=batch_dir.name)
                                for task in tasks[offset:offset+size]))
                        if duplex:
                            from .duplex import collect_group as collect_duplex
                            return await asyncio.gather(*(collect_duplex(live_config, task,
                                batch_dir / task['sample_id'], pool.policy_endpoints,
                                policy_version=version, batch_id=batch_dir.name)
                                for task in tasks[offset:offset + size]))
                        if recovered is not None:
                            collected = await asyncio.gather(*(score_group(live_config, task,
                                batch_dir / task['sample_id'], pool.policy_endpoints,
                                recovered[task['sample_id']], policy_version=version, batch_id=batch_dir.name)
                                for task in tasks[offset:offset + size]), return_exceptions=True)
                            errors = [value for value in collected if isinstance(value, BaseException)]
                            if errors:
                                raise errors[0]
                            return collected
                        from .docker_nodes import load_nodes
                        gates = {} if (nex or sim_enabled) else {n['name']: asyncio.Semaphore(n['rl_max_processes']) for n in load_nodes(live_config)}
                        provider = nex_pool = None
                        if nex:
                            from .local_docker_transport import ContainerProvider, TrajectoryPool
                            provider = ContainerProvider(nex, nex_key, nested=not bool(nex.get('template_id')))
                            nex_pool = TrajectoryPool(provider, parallel=nex['max_instances'])
                        async def collect_script(group_index, task):
                            if task.get('training_mode') == 'independent':
                                from .contextual_turn import collect as independent
                                return await independent(live_config, task, batch_dir/task['sample_id'],
                                    pool.policy_endpoints, policy_version=version, batch_id=batch_dir.name)
                            try:
                                return await collect_group(live_config, pool.runtime_config_path, task,
                                    batch_dir / task['sample_id'], pool.policy_endpoints, policy_version=version,
                                    batch_id=batch_dir.name, node_gates=gates, group_index=group_index,
                                    nex_pool=nex_pool, nex_episode=nex_episode)
                            finally:
                                if (mode not in ('mixed', 'e2e', 'e2e_venus') and uses_gander_talker(live_config['speech'])
                                        and task.get('policy_worker') == group_index):
                                    await asyncio.to_thread(pool.release_policy, group_index)
                        try:
                            collected = await asyncio.gather(*(collect_script(i, task)
                                for i, task in enumerate(tasks[offset:offset + size])), return_exceptions=True)
                            if mode in ('mixed', 'e2e', 'e2e_venus') and not any(isinstance(v, BaseException) for v in collected):
                                sim_ablation = (live_config.get('sim_backbrain') or {}).get('ablation_mode')
                                if sim_ablation not in ('terminal_only', 'no_sibling'):
                                    from .predicate_episode import collect_siblings
                                    await collect_siblings(live_config, collected, tasks[offset:offset+size],
                                        batch_dir, pool.policy_endpoints, nex_pool, nex_episode)
                        finally:
                            if provider:
                                await provider.close()
                        errors = [value for value in collected if isinstance(value, BaseException)]
                        if errors:
                            raise errors[0]
                        return collected
                    groups = asyncio.run(collect())
                batch = {'batch_id': batch_dir.name, 'policy_version': version, 'groups': groups}
                if config.get('reward_protocol'):
                    batch['reward_protocol'] = config['reward_protocol']
            if config.get('sibling_replay', {}).get('batch_index') == index:
                from .predicate_recovery import verify_replayed_step
                verify_replayed_step(batch_dir, batch['groups'], config['sibling_replay'].get('required_native_entries', ()))
            # Refuse an update if a genuine native dependency changed mid-rollout.
            verify_runtime(config)
            # All rollout services are stopped before allocating all selected cards
            # to distributed training. No behavior policy changes mid-batch.
            channel = not (duplex or direct or single_step or kaiyuan_qa) and config.get('advantages', {}).get('mode') == 'separate_channel_token_mean_v2'
            legacy_base_weight = float(config.get('advantages', {}).get('legacy_base_weight', 0.5))
            legacy_g_min = int(config.get('advantages', {}).get('G_min', 3))
            if duplex or direct:
                from .duplex import VERSION as duplex_reward, export_rows
                from .direct_turn import VERSION as direct_reward
                result = export_rows(
                    batch,
                    config['sampling'],
                    reward_version=direct_reward if direct else duplex_reward,
                    base_weight=legacy_base_weight if (config.get('unified_4bucket') or direct) else None,
                    g_min_groups=legacy_g_min,
                )
            elif single_step:
                from .unified_4bucket import SINGLE_STEP_REWARD_VERSION, export_group_relative_rows
                result = export_group_relative_rows(
                    batch,
                    config['sampling'],
                    reward_version=SINGLE_STEP_REWARD_VERSION,
                    base_weight=legacy_base_weight,
                    g_min_groups=legacy_g_min,
                )
            elif kaiyuan_qa:
                from .unified_4bucket import KAIYUAN_QA_REWARD_VERSION, export_group_relative_rows
                result = export_group_relative_rows(
                    batch,
                    config['sampling'],
                    reward_version=KAIYUAN_QA_REWARD_VERSION,
                    base_weight=legacy_base_weight,
                    g_min_groups=legacy_g_min,
                )
            elif mode in ('mixed', 'e2e', 'e2e_venus'):
                from .predicate_curriculum import data
                from .predicate_loss import collect_rows
                result = collect_rows(batch, data(config)[3], config['sampling'],
                    config['predicate_sibling']['weights'], config['max_seq_length'], config=config)
            else:
                validate_batch(batch, verify_media=True, max_nodes=3 if channel else 4,
                               allow_missing_delivery_result=channel, allow_incomplete_local=channel)
                result = export_training_rows(batch, **config['advantages'])
            for name, value in [('rollouts.json', batch), ('advantage_audit.json', result['audit'])]:
                destination = batch_dir / name
                if not destination.exists():
                    write_new(destination, value)
            manifest = batch_dir / 'advantages.jsonl'
            if not manifest.exists():
                with manifest.open('x') as stream:
                    for row in result['rows']:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            if channel:
                from .channels import write_metadata
                write_metadata(manifest, result)
                stats_path = batch_dir / 'channel_stats.json'
                if stats_path.exists():
                    if read(stats_path) != result['stats']:
                        raise ValueError('Saved channel statistics differ from this export')
                else:
                    write_new(stats_path, result['stats'])
            skip_reason = (empty_update_reason(config, batch, result)
                           if train and config.get('curriculum') else None)
            if skip_reason:
                skipped_receipt = {'batch_index': index, 'sampling_step': index + 1,
                    'mode': mode, 'reason': skip_reason,
                    'policy_version': version, 'checkpoint': checkpoint,
                    'optimizer_checkpoint': optimizer_checkpoint,
                    'completed_optimizer_updates': completed_updates,
                    'rollouts_sha256': sha256_file(batch_dir / 'rollouts.json'),
                    'rows_sha256': sha256_file(manifest), 'stats': result['stats']}
                skip_path = batch_dir / 'SKIPPED_UPDATE.json'
                if skip_path.exists():
                    if read(skip_path) != skipped_receipt:
                        raise ValueError('Previously skipped batch evidence changed')
                else:
                    write_new(skip_path, skipped_receipt)
                print(json.dumps({'stage': 'skipped_no_advantage', **skipped_receipt}), flush=True)
            if train and result['rows']:
                update_dir = batch_dir / 'update'
                launcher = 'scripts.shared_cuda_update' if (config.get('nex') or sim_enabled) else 'grl.launch'
                command = [sys.executable, '-m', launcher, '--config', step_config['training_config'],
                           '--rows', str(manifest), '--policy-version', version,
                           '--output-dir', str(update_dir), '--init-checkpoint', str(checkpoint), '--execute']
                update_receipt = update_dir / 'UPDATE_COMPLETE.json'
                if not update_receipt.exists():
                    # Same-batch recovery retains its scheduler and data cursor.
                    from .training import find_resume_checkpoint, load_config
                    managed_resume = find_resume_checkpoint(load_config(step_config['training_config']), update_dir,
                                                            sha256_file(manifest), version)
                    saved = sorted((p for p in update_dir.glob('checkpoint-*') if (p / 'trainer_state.json').exists()),
                                   key=lambda p: int(p.name.split('-')[-1]))
                    if managed_resume or saved:
                        command.extend(['--resume-from-checkpoint', managed_resume or str(saved[-1])])
                    elif optimizer_checkpoint:
                        command.extend(['--optimizer-from', optimizer_checkpoint])
                    launch_update(command)
                updated = read(update_receipt)
                if updated['source_policy_version'] != version or updated['rows_sha256'] != sha256_file(manifest):
                    raise ValueError('Completed update belongs to different rollout data')
                checkpoint = updated['checkpoint']
                optimizer_checkpoint = updated['optimizer_checkpoint']
            write_new(completed, {'checkpoint': checkpoint, 'config_hash': canonical_hash(config),
                                  'optimizer_checkpoint': optimizer_checkpoint, 'run_identity': identity,
                                  'policy_version': version, 'stats': result['stats'],
                                  'skip_reason': skip_reason, 'trained': bool(train and result['rows'])})
            if config.get('predicate_sibling'):
                from .predicate_recovery import release_step
                release_step(config, batch_dir)
            completed_updates += int(bool(train and result['rows']))
            completed_batches += 1
            skipped_updates += int(skip_reason is not None)
            from .runtime import atomic
            atomic(output / 'PROGRESS.json', progress(index, trained=bool(train and result['rows'])))
            if train and result['rows']:
                from .training import load_config, prune_checkpoints
                train_cfg = load_config(config['training_config'])
                if sim_enabled and isinstance(train_cfg.get('checkpointing'), dict) and train_cfg['checkpointing'].get('enabled'):
                    train_cfg['checkpointing'].update(
                        periodic_snapshots_only=True,
                        retention_mode='periodic_and_current',
                        delete_old_rl_checkpoints_authorized=True,
                        authorization='user requested 10-step periodic checkpoints only for simulated training',
                    )
                prune_checkpoints(train_cfg, protected_paths=[checkpoint, optimizer_checkpoint])
        if (train and Path(checkpoint).name.startswith('continuation-')
                and not config.get('periodic_checkpoints_only')):
            # At the end publish the final state, then enforce the configured total limit across final/
            # ten-step checkpoints; no transient state is left in the folder.
            from .runtime import atomic
            from .training import load_config, prune_checkpoints
            source = Path(checkpoint)
            destination = source.with_name(source.name.replace('continuation-', 'checkpoint-', 1))
            if source.exists():
                source.rename(destination)
            elif not destination.exists():
                raise FileNotFoundError('Final RL state is missing')
            receipt = read(completed)
            receipt.update(checkpoint=str(destination), optimizer_checkpoint=str(destination))
            atomic(completed, receipt)
            checkpoint = str(destination)
            prune_checkpoints(load_config(config['training_config']), protected_paths=[destination])
        if train and max_updates is not None and completed_updates < max_updates:
            if not (skip_empty and completed_batches == planned_batches
                    and completed_updates + skipped_updates == planned_batches):
                raise RuntimeError('Task schedule exhausted before target optimizer updates')
        from .runtime import atomic
        atomic(output / 'PROGRESS.json', progress(index, trained=bool(read(completed)['trained'])))
        atomic(output / 'RUN_COMPLETE.json', {**progress(index, trained=bool(read(completed)['trained'])),
            'at': time.time()})


def main_from_config(
    cfg: dict,
    *,
    dataset: dict | None = None,
    provider_pool=None,
    mode: str = "live_docker",
    smoke: bool = False,
    train: bool = True,
    execute_run: bool = True,
):
    """Programmatic entrypoint invoked by `train/rl/train_rl.py`.

    Materializes the resolved RL config (binding the loaded HuggingFace Parquet
    dataset and `ProviderRegistry` pool), then invokes `execute()` or `plan()`.
    """
    from .openai_chat import configure_routing

    resolved = dict(cfg)
    if mode == "simulated_backbrain":
        sim_cfg = dict(resolved.get("sim_backbrain") or {})
        sim_cfg["enabled"] = True
        resolved["sim_backbrain"] = sim_cfg
    if dataset is not None:
        resolved.setdefault("runtime_dataset_summary", {k: len(v) for k, v in dataset.items()})
    configure_routing(resolved, provider_pool=provider_pool)

    work_dir = Path(resolved.get("output_dir") or "./work_rl").resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / "resolved_rl_config.json"
    cfg_path.write_text(json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8")

    if not execute_run:
        return plan(resolved, smoke=smoke)
    return execute(str(cfg_path), smoke=smoke, train=train)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parents[1] / 'configs/stage3_rl_live_docker.json'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--train', action='store_true', help='After real rollout, update on all selected cards')
    parser.add_argument('--episode-module', help='Optional scheduler module exporting async run_episode')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(plan(read(args.config), smoke=args.smoke), ensure_ascii=False, indent=2))
    else:
        episode = None
        if args.episode_module:
            from importlib import import_module
            episode = import_module(args.episode_module).run_episode
        execute(args.config, smoke=args.smoke, train=args.train, nex_episode=episode)


if __name__ == '__main__':
    main()

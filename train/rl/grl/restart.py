"""Read-only, explicit continuation into a new controller source identity.

Only complete updates are imported. Rollouts and scores are never imported;
tasks with no valid branch in the completed prefix are queued for new sampling.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

from .contracts import canonical_hash
from .io import read, rows, sha256_file
from .training import NativeTokenDataset, validate_complete_checkpoint


def _require(condition, message):
    if not condition:
        raise ValueError('Unsafe restart: ' + message)


def _pinned(path, restart, key):
    _require(bool(restart.get(key)), 'missing ' + key)
    _require(sha256_file(path) == restart[key], 'changed ' + str(path))
    return read(path)


def _speech_contract(config):
    """Resource/transport settings do not change the cached speech identity."""
    value = copy.deepcopy(config)
    if value is not None:
        value.pop('request_timeout_seconds', None)
        for key in ('workers', 'gpu_memory_utilization'):
            value.get('cosyvoice', {}).pop(key, None)
    return value


def _verify_predicate_group(group, task, policy_version, batch_name):
    mode = task['training_mode']
    group_id = f"{batch_name}-{task['sample_id']}"
    _require(group.get('sample_id') == task['sample_id'] and group.get('group_id') == group_id
             and group.get('policy_version') == policy_version, 'predicate group identity changed')
    if mode == 'duplex':
        # Native duplex groups carry the hash of the entire scheduled task instead of a mode field.
        expected_hash = canonical_hash(task)
        branches = group['branches']
        _require(group.get('mode', mode) == mode and group.get('task_hash') == expected_hash
                 and len(branches) == 4 and all(
                     b.get('branch_id') == f'{group_id}-b{i}' and b.get('task_hash') == expected_hash
                     and b.get('policy_version') == policy_version for i, b in enumerate(branches)),
                 'duplex group task, policy or branch identity changed')
    else:
        _require(group.get('mode') == mode, 'predicate group mode changed')


def restart_state(config, tasks, smoke=False, *, _seen=()):
    """Return policy/Adam sources and the exact unconsumed task cursor.

    ``restart_from`` pins source_config, source_batch and four evidence hashes:
    source_run_manifest_sha256, batch_complete_sha256,
    update_complete_sha256, checkpoint_complete_sha256. The old configuration
    and complete source prefix remain immutable; the new lifecycle may change.
    """
    default = {'checkpoint': config['initial_checkpoint'], 'optimizer_checkpoint': None,
               'start_offset': 0, 'start_batch_index': 0, 'replay_prefix_task_ids': []}
    restart = config.get('restart_from')
    if not restart:
        return default
    root = str(Path(config['run_root']).resolve())
    _require(root not in _seen, 'cyclic restart ancestry')
    _require(not smoke, 'explicit continuation cannot be used in smoke mode')
    source_batch = Path(restart['source_batch']).resolve()
    match = re.fullmatch(r'batch-([0-9]{5})', source_batch.name)
    _require(match is not None, 'source_batch must name a complete batch-NNNNN directory')
    source_index = int(match.group(1))
    source_root = source_batch.parent
    _require(source_root != Path(config['run_root']).resolve(), 'restart requires a new run_root')
    source = read(restart['source_config'])
    _require(Path(source['run_root']).resolve() == source_root, 'source_config run_root differs')
    identity = _pinned(source_root / 'RUN_MANIFEST.json', restart, 'source_run_manifest_sha256')
    _require(identity['config_hash'] == canonical_hash(source), 'source configuration changed')
    _require(identity.get('train') is True and identity.get('smoke') is False,
             'source must be a real training run')
    _require(sha256_file(source['tasks_manifest']) == identity['task_manifest_sha256'],
             'source task manifest changed')
    _require(sha256_file(config['tasks_manifest']) == identity['task_manifest_sha256'],
             'approved task manifest differs')
    simulator_switch = restart.get('purpose') == 'predicate_qwen_simulator'
    shared_terminal = restart.get('purpose') == 'predicate_shared_multitask_terminal'
    grader_recovery = restart.get('purpose') == 'predicate_qa_grader_recovery'
    sibling_recovery = restart.get('purpose') == 'predicate_sibling_replay_recovery'
    timeout_and_replay = restart.get('purpose') == 'predicate_step15_timeout_and_replay_fixes'
    predicate_change = (
        shared_terminal or simulator_switch or grader_recovery or sibling_recovery
        or timeout_and_replay or restart.get('purpose') == 'predicate_teacher_change'
    )
    if simulator_switch:
        from .openai_chat import QWEN_ONLY, QWEN38
        _require(config.get('maas_role_profile') == QWEN_ONLY and
                 source['judge'] == config['judge'] and config['judge']['model'] == QWEN38 and
                 source.get('predicate_sibling') == config.get('predicate_sibling'),
                 'Qwen simulator continuation changed the teacher or predicate objective')
    if predicate_change:
        from .task_sampling import tasks_for_run
        from .predicate_curriculum import MODE
        _require(source.get('curriculum', {}).get('mode') == MODE and
                 config.get('curriculum') == source['curriculum'], 'predicate curriculum changed')
        original_tasks, schedule = tasks_for_run(source)
        _require(_pinned(source_root / 'TASK_SCHEDULE.json', restart, 'schedule_sha256') == schedule,
                 'committed predicate schedule changed')
        old_pred = copy.deepcopy(source['predicate_sibling'])
        if grader_recovery or sibling_recovery or timeout_and_replay:
            _require(source.get('maas_role_profile') == config.get('maas_role_profile')
                     and source['judge'] == config['judge'], 'recovery changed actor or judge')
        elif shared_terminal:
            _require(source.get('maas_role_profile') == config.get('maas_role_profile')
                     and source['judge'] == config['judge'], 'joint reward continuation changed actor or judge')
            old_pred['multitask_terminal_reward'] = 'shared_joint'
        else:
            old_pred['correction_teacher_model'] = config['judge']['model']
            old_pred['grading_teacher']['model'] = config['judge']['model']
        _require(old_pred == config.get('predicate_sibling'), 'predicate data or objective changed')
    else:
        original_tasks = list(rows(source['tasks_manifest']))
    _require(tasks == original_tasks, 'task order/content differs from the complete source manifest')
    _require(len({task['sample_id'] for task in tasks}) == len(tasks), 'duplicate task sample_id')
    _require(sha256_file(source['training_config']) == identity['training_config_sha256'],
             'source training configuration changed')
    old_training = read(source['training_config'])
    training = read(config['training_config'])
    old_judge = dict(source.get('judge') or {})
    if predicate_change:
        old_judge['model'] = config['judge']['model']
    _require(old_judge == (config.get('judge') or {}), 'changed controller contract: judge')
    for key in ('reward_protocol', 'experience', 'sampling', 'sampling_boundary_contract',
                'advantages', 'native', 'data_decisions', 'max_seq_length'):
        _require(source.get(key) == config.get(key), 'changed controller contract: ' + key)
    old_speech = _speech_contract(source.get('speech'))
    if predicate_change and old_speech:
        for location in (old_speech, old_speech.get('cosyvoice', {})):
            if location.get('audio_root') == str(source_root / 'audio'):
                location['audio_root'] = str(Path(root) / 'audio')
    _require(old_speech == _speech_contract(config.get('speech')),
             'changed controller contract: speech')
    for key in ('model', 'audio', 'freeze', 'objective', 'sampling', 'data', 'deepspeed'):
        _require(old_training.get(key) == training.get(key), 'changed training contract: ' + key)
    old_hyper = {k: v for k, v in old_training['train'].items() if k != 'output_dir'}
    new_hyper = {k: v for k, v in training['train'].items() if k != 'output_dir'}
    _require(old_hyper == new_hyper, 'changed training hyperparameters')
    frozen = Path(training['frozen_checkpoint']).resolve()
    _require(frozen == Path(old_training['frozen_checkpoint']).resolve()
             == Path(config['initial_checkpoint']).resolve()
             == Path(source['initial_checkpoint']).resolve(), 'frozen SFT dependency differs')
    world = len(training['launch']['ray_node_ips']) * training['launch']['gpus_per_node']
    old_world = len(old_training['launch']['ray_node_ips']) * old_training['launch']['gpus_per_node']
    _require(world == old_world == 8, 'continuation requires the same eight optimizer ranks')
    size = config['rollout']['scripts_per_batch']
    _require(size == source['rollout']['scripts_per_batch'], 'scripts_per_batch changed')
    complete = _pinned(source_batch / 'COMPLETE.json', restart, 'batch_complete_sha256')
    update = _pinned(source_batch / 'update/UPDATE_COMPLETE.json', restart, 'update_complete_sha256')
    checkpoint = Path(update['checkpoint']).resolve()
    if predicate_change:
        _require(checkpoint == Path(config['initialization']['checkpoint']).resolve(),
                 'initialization checkpoint differs from committed predicate update')
    _require(checkpoint.parent == source_root / 'checkpoints' and not Path(update['checkpoint']).is_symlink(),
             'checkpoint is outside the source managed checkpoint directory')
    pruned_ancestor_checkpoint = bool(_seen) and not checkpoint.exists()
    _require(complete.get('trained') is True, 'selected source batch has no completed update')
    _require(complete['run_identity'] == identity, 'completed batch source identity differs')
    _require(complete['config_hash'] == identity['config_hash'], 'completed batch config hash differs')
    _require(complete['checkpoint'] == complete['optimizer_checkpoint']
             == update['checkpoint'] == update['optimizer_checkpoint'], 'policy/Adam receipts disagree')
    _require(complete['policy_version'] == update['source_policy_version'],
             'source policy versions disagree')
    _require(update['rows_sha256'] == sha256_file(source_batch / 'advantages.jsonl'),
             'source training rows changed')
    if pruned_ancestor_checkpoint:
        # Superseded ancestor weights may be pruned after later checkpoints are committed.
        # Keep verifying every immutable run/batch/update/row receipt across ancestry.
        _require(bool(restart.get('checkpoint_complete_sha256')), 'missing checkpoint_complete_sha256')
        step = update['optimizer_global_steps']
        _require(step > 0, 'global optimizer step differs')
        _require(checkpoint.name in {f'continuation-{step}', f'checkpoint-{step}'}, 'checkpoint name/step differs')
    else:
        marker = _pinned(checkpoint / 'RL_CHECKPOINT_COMPLETE.json', restart, 'checkpoint_complete_sha256')
        _require(complete['policy_version'] == marker['policy_version'], 'source policy versions disagree')
        _require(marker['run_id'] == source_root.name and marker['world_size'] == world,
                 'checkpoint run/rank identity differs')
        _require(Path(marker['source_update_dir']).resolve() == source_batch / 'update',
                 'checkpoint belongs to another update')
        _require(Path(marker['frozen_checkpoint']).resolve() == frozen, 'checkpoint frozen SFT differs')
        step = marker['global_optimizer_step']
        _require(step == update['optimizer_global_steps'] and step > 0, 'global optimizer step differs')
        _require(marker['local_trainer_step'] == update['global_step'], 'local update cursor differs')
        _require(read(checkpoint / 'trainer_state.json')['global_step'] == update['global_step'],
                 'saved Trainer cursor differs')
        _require(checkpoint.name in {f'continuation-{step}', f'checkpoint-{step}'}, 'checkpoint name/step differs')
        _require(marker['rows_sha256'] == update['rows_sha256'], 'source training rows changed')
        metadata = read(checkpoint / 'rl_checkpoint.json')
        saved_config = copy.deepcopy(old_training)
        if predicate_change:
            from .curriculum import apply_batch_training_mode
            apply_batch_training_mode(saved_config, schedule['steps'][source_index]['mode'])
        if old_training.get('objective', {}).get('one_update_per_rollout_batch'):
            # The trainer derives accumulation and token normalization from each
            # rollout; reproduce these documented fields instead of mistaking them
            # for an unapproved configuration change.
            dataset = NativeTokenDataset(source_batch / 'advantages.jsonl', marker['policy_version'],
                world_size=world, batch_size=old_training['train']['per_device_train_batch_size'],
                reference_kl_beta=old_training['objective']['reference_kl_beta'],
                max_seq_length=old_training['data']['max_seq_length'],
                sampling=old_training['sampling'], require_sampling=True)
            maximum = old_training['data']['max_seq_length']
            count = sum(sum(bool(mask) and float(advantage) != 0 for mask, advantage in zip(
                row['loss_mask'][:max(0, maximum - len(row['prefix']['input_ids']))],
                row['advantages'][:max(0, maximum - len(row['prefix']['input_ids']))]))
                        for row in dataset.rows)
            gas = len(dataset) // (world * old_training['train']['per_device_train_batch_size'])
            if predicate_change:
                from .training import union_mask
                from .predicate_loss import denominators
                count = sum(sum(union_mask(row, max(0, maximum - len(row['prefix']['input_ids']))))
                            for row in dataset.rows)
                from .predicate_curriculum import LOSS
                if saved_config['objective']['mode'] == LOSS:
                    saved_config['objective']['predicate_counts'] = denominators(dataset.rows, maximum)
                if saved_config['objective'].get('single_backward_per_rollout'):
                    saved_config['train']['per_device_train_batch_size'] = len(dataset) // world
                    gas = 1
            saved_config['train'].update(gradient_accumulation_steps=gas, max_steps=1, num_train_epochs=1.0)
            saved_config['objective'].update(rollout_valid_tokens=count, rollout_world_size=world)
            _require(metadata['dataset_audit'] == dataset.audit, 'saved rollout token audit differs')
        _require(metadata['config'] == saved_config, 'saved training configuration differs')
        _require(metadata['rows_sha256'] == marker['rows_sha256']
                 and metadata['policy_version'] == marker['policy_version'], 'checkpoint update metadata differs')
        _require(metadata['world_size'] == world and Path(metadata['frozen_checkpoint']).resolve() == frozen,
                 'checkpoint optimizer/model dependency differs')
        completeness = validate_complete_checkpoint(checkpoint, world_size=world)
        _require(completeness['deepspeed_tag'] == f'global_step{step}', 'DeepSpeed global step differs')
    inherited = restart_state(source, tasks, _seen=(*_seen, root))
    first_index = inherited['start_batch_index']
    offset = inherited['start_offset']
    inherited_replay = set(inherited['replay_prefix_task_ids'])
    prefix_replay = [task for task in tasks[:offset] if task['sample_id'] in inherited_replay]
    worklist = prefix_replay + tasks[offset:]
    _require(source_index >= first_index, 'source batch precedes inherited task cursor')
    consumed = min((source_index - first_index + 1) * size, len(worklist))
    replay = {task['sample_id'] for task in prefix_replay[consumed:]}
    # Validate every consumed batch, not just the last one. Its ordered groups
    # must equal the approved manifest prefix, and scored evidence must agree.
    for index in range(first_index, source_index + 1):
        directory = source_root / f'batch-{index:05d}'
        receipt = read(directory / 'COMPLETE.json')
        _require(receipt['run_identity'] == identity, 'prefix batch source identity differs')
        rollout = read(directory / 'rollouts.json')
        local_index = index - first_index
        expected = worklist[local_index * size:(local_index + 1) * size]
        _require(bool(expected), 'source batch beyond approved task manifest')
        _require([group['sample_id'] for group in rollout['groups']]
                 == [task['sample_id'] for task in expected], 'source prefix task order differs')
        _require(rollout['policy_version'] == receipt['policy_version']
                 and rollout.get('reward_protocol') == config.get('reward_protocol'),
                 'source prefix policy/reward differs')
        for task, group in zip(expected, rollout['groups']):
            scored = read(directory / task['sample_id'] / 'group.scored.json')
            _require(scored == group, 'scored group differs from the committed rollout')
            if predicate_change:
                _verify_predicate_group(group, task, receipt['policy_version'], directory.name)
                continue  # A committed fixed curriculum step consumes exactly its eight slots.
            _require(group['original_task_identity'] == task['original_task_identity'],
                     'scored group original task identity differs')
            valid = any(branch.get('status') in {'complete', 'completed', 'succeeded', 'record_complete'}
                        and branch.get('task_reward', {}).get('status') in {'valid', 'ok'}
                        for branch in group['branches'])
            if not valid:
                replay.add(task['sample_id'])
    return {'checkpoint': str(checkpoint), 'optimizer_checkpoint': str(checkpoint),
            'start_offset': offset + max(0, consumed - len(prefix_replay)),
            'start_batch_index': source_index + 1,
            'replay_prefix_task_ids': [task['sample_id'] for task in tasks if task['sample_id'] in replay]}

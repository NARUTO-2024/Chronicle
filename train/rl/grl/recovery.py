"""Recover batch zero's immutable native rollouts without replaying Docker.

Only an untrained batch at the exact current behavior checkpoint is admissible.
Native records are copied into the new run; media and execution evidence remain
read-only references to the original run so recorded prefix hashes stay intact.
All newly generated candidates, scores and receipts belong to the new run.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

from .contracts import canonical_hash, validate_batch
from .backend_failures import classify_branch
from .io import read, sha256_file, write_new


def _valid_native(branch):
    return (branch.get('status') in {'complete', 'completed', 'succeeded', 'record_complete'}
            and branch.get('task_reward', {}).get('status') in {'valid', 'ok'})


def _write_identical(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Recovery evidence changed: ' + str(path))
    else:
        write_new(path, value)


def _same_behavior(config, previous):
    for key in ('seed', 'initial_checkpoint', 'sampling', 'max_seq_length', 'model',
                'turn_boundary_protocol', 'native', 'data_decisions', 'advantages'):
        if previous.get(key) != config.get(key):
            raise ValueError('Recovery behavior/reward configuration changed: ' + key)
    for key in ('scripts_per_batch', 'max_model_steps', 'technical_retries'):
        if previous['rollout'].get(key) != config['rollout'].get(key):
            raise ValueError('Recovery rollout configuration changed: ' + key)
    if previous['speech']['delivery_mode'] != config['speech']['delivery_mode']:
        raise ValueError('Recovery public delivery mode changed')
    for key in ('seed', 'version', 'worker_script'):
        if previous['speech']['cosyvoice'].get(key) != config['speech']['cosyvoice'].get(key):
            raise ValueError('Recovery user TTS configuration changed: ' + key)


def prepare_batch0(config, tasks, destination, *, policy_version, policy_fingerprint, write=True):
    """Return four original branch slots per task, verified before any service starts.

    ``write=False`` performs the same admission checks without creating files.
    A source group supplies only its chosen attempt identities. Native rewards,
    input prefixes, original outputs and log probabilities come from branch.json.
    In particular, an old experience_error is never relabeled as a valid reward.
    """
    source = Path(config['recovery']['batch0_source']).resolve()
    destination = Path(destination).resolve()
    root = Path(__file__).resolve().parents[1]
    if (source.name != 'batch-00000' or destination.name != 'batch-00000'
            or source == destination or not source.is_relative_to(root / 'runs')
            or not destination.is_relative_to(root / 'runs')):
        raise ValueError('Recovery requires separate RL run roots and batch zero only')
    expected_version = 'policy-00000-' + policy_fingerprint['sha256'][:12]
    if policy_version != expected_version or read(source / 'policy.json') != policy_fingerprint:
        raise ValueError('Recovery behavior checkpoint fingerprint differs')
    if Path(policy_fingerprint['path']).resolve() != Path(config['initial_checkpoint']).resolve():
        raise ValueError('Recovery is restricted to the initial checkpoint')
    completed = read(source / 'COMPLETE.json')
    if (completed.get('trained') is not False or completed.get('optimizer_checkpoint') is not None
            or Path(completed.get('checkpoint', '')).resolve() != Path(config['initial_checkpoint']).resolve()
            or completed.get('policy_version') != policy_version
            or completed.get('stats', {}).get('training_rows') != 0):
        raise ValueError('Recovery source must be an untrained zero-row batch at the initial policy')
    if (source / 'update/UPDATE_COMPLETE.json').exists():
        raise ValueError('Recovery source already has an optimizer update')
    source_manifest = read(source.parent / 'RUN_MANIFEST.json')
    if source_manifest.get('task_manifest_sha256') != sha256_file(config['tasks_manifest']):
        raise ValueError('Recovery approved task manifest changed')
    if len(tasks) != config['rollout']['scripts_per_batch']:
        raise ValueError('Recovery must preserve the full original script batch size')
    source_groups = sorted(source.glob('sample-*/group.scored.json'))
    if {p.parent.name for p in source_groups} != {task['sample_id'] for task in tasks}:
        raise ValueError('Recovery source task membership differs from batch zero')

    evidence = {}
    def remember(path):
        path = Path(path)
        evidence[str(path)] = sha256_file(path)
    for path in (source / 'policy.json', source / 'COMPLETE.json', source.parent / 'RUN_MANIFEST.json'):
        remember(path)
    result, writes = {}, []
    for task in tasks:
        sample = task['sample_id']
        old_group = source / sample
        new_group = destination / sample
        if read(old_group / 'task.json') != task:
            raise ValueError('Recovery task record differs: ' + sample)
        remember(old_group / 'task.json')
        scored = read(old_group / 'group.scored.json')
        remember(old_group / 'group.scored.json')
        group_id = 'batch-00000-' + sample
        if (scored.get('group_id') != group_id or scored.get('policy_version') != policy_version
                or len(scored.get('branches', [])) != 4):
            raise ValueError('Recovery requires four recorded branch slots for ' + sample)
        by_slot = {}
        for chosen in scored['branches']:
            match = re.fullmatch(re.escape(group_id) + r'-b([0-3])-a([0-9]+)', chosen['branch_id'])
            if not match or int(match[1]) in by_slot:
                raise ValueError('Invalid or duplicated recovery branch slot')
            by_slot[int(match[1])] = (int(match[2]), chosen)
        if set(by_slot) != set(range(4)):
            raise ValueError('Missing recovery branch slot')
        branches = []
        for slot in range(4):
            attempt, chosen = by_slot[slot]
            if attempt > int(config['rollout']['technical_retries']):
                raise ValueError('Recovery attempt exceeds the approved retry budget')
            old_dir = old_group / f'branch-{slot}' / f'attempt-{attempt}'
            new_dir = new_group / f'branch-{slot}' / f'attempt-{attempt}'
            if Path(chosen['_branch_directory']).resolve() != old_dir:
                raise ValueError('Recovery branch source escapes its original task slot')
            for index in range(attempt + 1):
                attempted = old_dir.parent / f'attempt-{index}'
                finished = attempted / 'PROCESS_FINISHED.json'
                if not read(finished).get('cleanup_complete'):
                    raise ValueError('Recovery source has unfinalized task containers')
                remember(finished)
                if index < attempt and (attempted / 'branch.json').exists():
                    earlier = classify_branch(read(attempted / 'branch.json'))
                    remember(attempted / 'branch.json')
                    if _valid_native(earlier):
                        raise ValueError('Recovery selected an attempt after an already valid branch')
            original_path = old_dir / 'branch.json'
            original = classify_branch(read(original_path))
            remember(original_path)
            previous = read(old_dir / 'config.json')
            remember(old_dir / 'config.json')
            _same_behavior(config, previous)
            expected_seed = int(canonical_hash([config['seed'], chosen['branch_id']])[:15], 16)
            if (original.get('branch_id') != chosen['branch_id'] or original.get('seed') != expected_seed
                    or original.get('sample_id') != sample or original.get('policy_version') != policy_version):
                raise ValueError('Recovery original branch identity differs')
            if original.get('task_reward', {}).get('e') is not None:
                raise ValueError('Recovery requires unscored native branch rewards')
            branch = copy.deepcopy(original)
            if not _valid_native(branch):
                if attempt != int(config['rollout']['technical_retries']):
                    raise ValueError('Recovery may not skip an unexhausted failed branch')
                branch['decisions'] = []
                branch['public_dialogue'] = None
            else:
                record = old_dir / 'training_record.json'
                remember(record)
                writes.append((new_dir / 'training_record.json', read(record)))
                dialogue = Path(branch['public_dialogue']).resolve()
                if not dialogue.is_relative_to(old_dir):
                    raise ValueError('Recovery public dialogue escapes original attempt')
                remember(dialogue)
                for decision in branch['decisions']:
                    if (len(decision['candidates']) != 1 or decision['candidates'][0].get('index') != 0
                            or decision.get('checklist') or decision['candidates'][0].get('judge')):
                        raise ValueError('Recovery native branch contains derived scoring artifacts')
            branch['_branch_directory'] = str(new_dir)
            writes.append((new_dir / 'branch.json', original))
            writes.append((new_dir / 'RECOVERED_SOURCE.json', {
                'source_branch': str(original_path), 'sha256': evidence[str(original_path)],
                'source_process_finished': str(old_dir / 'PROCESS_FINISHED.json'),
                'new_task_execution': False, 'source_media_and_execution_evidence_read_only': True}))
            branches.append(branch)
        result[sample] = branches
        writes.append((new_group / 'task.json', task))
    validate_batch({'batch_id': 'batch-00000', 'policy_version': policy_version, 'groups': [
        {'group_id': 'batch-00000-' + task['sample_id'], 'sample_id': task['sample_id'],
         'branches': result[task['sample_id']]} for task in tasks]}, verify_media=True)
    receipt = {'source_batch': str(source), 'policy_version': policy_version,
               'policy_fingerprint': policy_fingerprint, 'source_files_sha256': evidence,
               'tasks': [task['sample_id'] for task in tasks], 'branches': sum(map(len, result.values())),
               'valid_native_branches': sum(_valid_native(b) for branches in result.values() for b in branches),
               'docker_replays': 0, 'later_batches_must_sample_updated_policy': True}
    if write:
        _write_identical(destination / 'RECOVERY_MANIFEST.json', receipt)
        for path, value in writes:
            _write_identical(path, value)
    return result

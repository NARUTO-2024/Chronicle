"""Repair explicitly named failed slots before the first optimizer update.

Successful scored branches keep their original evidence and media paths. Only
failed slots are executed in the new run; advantages are exported over the
repaired groups. This is not a checkpoint/optimizer resume mechanism.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

from .contracts import canonical_hash, validate_batch
from .backend_failures import classify_branch
from .io import read, sha256_file
from .recovery import _valid_native, _write_identical
from .run_paths import rebind_run


def prepare(config, tasks, destination, fingerprint, version, *, write=True):
    spec = config['batch_repair']
    source = Path(spec['source_batch']).resolve()
    destination = Path(destination).resolve()
    root = Path(__file__).resolve().parents[1] / 'runs'
    if (source == destination or source.name != 'batch-00000'
            or destination.name != 'batch-00000'
            or not source.is_relative_to(root) or not destination.is_relative_to(root)):
        raise ValueError('Repair requires separate RL run roots and batch zero')
    committed = spec.get('reuse_committed_sft_batch') is True
    if not committed and (any(source.parent.glob('batch-*/COMPLETE.json')) or any(source.parent.glob('batch-*/update/UPDATE_COMPLETE.json'))):
        raise ValueError('Repair source already completed an update')
    if not committed and any(p.is_file() for p in (source / 'update').rglob('*')):
        raise ValueError('Repair source contains training artifacts; inspect before reuse')
    evidence = spec['source_files_sha256']
    required = {source / 'policy.json', source / 'rollouts.json',
                source.parent / 'RUN_MANIFEST.json', source.parent / 'TASK_SCHEDULE.json',
                Path(spec['source_config']).resolve()}
    required.update(source.glob('*/group.scored.json'))
    required.update(source.glob('*/task.json'))
    required.update(source.glob('*/branch-*/attempt-*/PROCESS_FINISHED.json'))
    required.update(source.glob('*/branch-*/attempt-*/branch.json'))
    required.update(source.glob('*/branch-*/attempt-*/config.json'))
    if committed:
        required.update({source / 'COMPLETE.json', source / 'update/UPDATE_COMPLETE.json'})
        required.update(source.glob('*/branch-*/attempt-*/NEX_INSTANCE.json'))
        required.update(source.glob('*/branch-*/retries.jsonl'))
    if not required.issubset({Path(p).resolve() for p in evidence}):
        raise ValueError('Repair source evidence pins are incomplete')
    for path, expected in evidence.items():
        if sha256_file(path) != expected:
            raise ValueError('Repair source evidence changed: ' + path)
    previous = read(spec['source_config'])
    if (read(source.parent / 'RUN_MANIFEST.json')['config_hash'] != canonical_hash(previous)
            or previous['initialization']['mode'] != 'fresh_sft'):
        raise ValueError('Repair source configuration does not match its fresh SFT run')
    rebound, trainer = rebind_run(previous, read(previous['training_config']),
        run_root=config['run_root'], training_config=config['training_config'])
    if committed:
        original_trainer = read(previous['training_config'])
        for field in ('retention_mode', 'delete_old_rl_checkpoints_authorized'):
            trainer['checkpointing'][field] = original_trainer['checkpointing'][field]
        # New workload memory and MaaS routes affect only freshly collected trajectories.
        if 'docker_memory_by_source' in config['nex']:
            rebound['nex']['docker_memory_by_source'] = config['nex']['docker_memory_by_source']
        if 'maas_http_retry_delays' in config:
            from .openai_retry import ATTEMPT_TIMEOUT, DELAYS
            rebound['maas_http_retry_delays'] = list(DELAYS)
            rebound['rollout']['no_progress_seconds'] = 300
            rebound['collection_runtime']['technical_retry']['attempt_timeout_seconds'] = ATTEMPT_TIMEOUT
        saved = read(source/'COMPLETE.json')
        updated = read(source/'update/UPDATE_COMPLETE.json')
        if (not saved['trained'] or saved['policy_version'] != version or updated['source_policy_version'] != version
                or updated['optimizer_global_steps'] != 1 or saved['run_identity'] != read(source.parent/'RUN_MANIFEST.json')):
            raise ValueError('Committed source is not the first update from the original SFT')
    for key in set(config) | set(rebound):
        if key not in {'batch_repair', 'initialization'} and config.get(key) != rebound.get(key):
            raise ValueError('Repair changed behavior/reward configuration: ' + key)
    if read(config['training_config']) != trainer:
        raise ValueError('Repair changed the training objective/configuration')
    if (fingerprint != read(source / 'policy.json')
            or fingerprint['path'] != config['initial_checkpoint']
            or config['initialization']['checkpoint'] != fingerprint['path']
            or version != 'policy-00000-' + fingerprint['sha256'][:12]):
        raise ValueError('Repair must use the identical untrained SFT policy')
    schedule = read(source.parent / 'TASK_SCHEDULE.json')
    if tasks != schedule['steps'][0]['tasks']:
        raise ValueError('Repair may not change first-batch tasks or their GPU placement')
    batch = read(source / 'rollouts.json')
    if batch['policy_version'] != version or batch['reward_protocol'] != config['reward_protocol']:
        raise ValueError('Repair source policy or reward differs')
    validate_batch(batch, verify_media=True, max_nodes=3,
                   allow_missing_delivery_result=True, allow_incomplete_local=True)
    groups = {g['sample_id']: g for g in batch['groups']}
    if set(groups) != {t['sample_id'] for t in tasks}:
        raise ValueError('Repair source batch membership differs')
    retries = spec['retry_slots']
    writes, retained_count, failed = [], 0, {}
    for task in tasks:
        sample = task['sample_id']
        old_group, new_group = source / sample, destination / sample
        group = groups[sample]
        if read(old_group / 'task.json') != task or read(old_group / 'group.scored.json') != group:
            raise ValueError('Repair source task/group differs from immutable batch')
        retained, slots = {}, set()
        for branch in group['branches']:
            match = re.fullmatch(re.escape(group['group_id']) + r'-b([0-3])-a([0-9]+)', branch['branch_id'])
            if not match or int(match[1]) in slots:
                raise ValueError('Repair has invalid or duplicate branch slot')
            slot, attempt = int(match[1]), int(match[2])
            slots.add(slot)
            attempt_dir = old_group / f'branch-{slot}' / f'attempt-{attempt}'
            if Path(branch['_branch_directory']).resolve() != attempt_dir:
                raise ValueError('Repair branch path escapes its original slot')
            for earlier in range(attempt + 1):
                prior = attempt_dir.parent / f'attempt-{earlier}'
                if committed and previous.get('nex'):
                    if read(prior/'NEX_INSTANCE.json')['cleanup'] != 'confirmed':
                        raise ValueError('Repair source has an unconfirmed NEX lease')
                elif not read(prior / 'PROCESS_FINISHED.json')['cleanup_complete']:
                    raise ValueError('Repair source still owns unfinalized containers')
            native_file = attempt_dir / 'branch.json'
            native = classify_branch(read(native_file)) if native_file.is_file() else {}
            branch = classify_branch(branch)
            if native and (native['branch_id'] != branch['branch_id'] or native['policy_version'] != version):
                raise ValueError('Repair native branch identity differs')
            if not native:
                import json
                retry = json.loads((attempt_dir.parent/'retries.jsonl').read_bytes().splitlines()[-1])
                if (not committed or not previous.get('nex') or retry['branch_id'] != branch['branch_id']
                        or retry['next_attempt'] is not None or _valid_native(branch)):
                    raise ValueError('Missing native result for source branch')
            if _valid_native(branch):
                if not _valid_native(native) or native['task_reward']['y'] != branch['task_reward']['y']:
                    raise ValueError('Repair native acceptance differs from scored evidence')
                retained[str(slot)] = copy.deepcopy(branch)
                retained_count += 1
            else:
                if (not committed and task['pipeline'] != 'multitask') or _valid_native(native):
                    raise ValueError('Repair may replace only failed native multitask slots')
                failed.setdefault(sample, []).append(slot)
        if slots != set(range(4)):
            raise ValueError('Repair requires all four original branch slots')
        writes.append((new_group / 'task.json', task))
        if len(retained) == 4:
            writes.append((new_group / 'group.scored.json', group))
        else:
            writes.append((new_group / 'GROUP_REPAIR.json', {
                'policy_version': version, 'source_group': str(old_group / 'group.scored.json'),
                'retained_scored_branches': retained,
                'retry_slots': sorted(set(range(4)) - {int(s) for s in retained})}))
    if {k: sorted(v) for k, v in failed.items()} != retries:
        raise ValueError('Repair retry slots differ from the explicitly approved failures')
    receipt = {'source_batch': str(source), 'source_files_sha256': evidence,
               'policy_version': version, 'retained_scored_branches': retained_count,
               'retry_slots': retries, 'new_main_rollouts': sum(map(len, retries.values())),
               'optimizer_updates_imported': 0, 'source_modified': False,
               'reexport_all_group_advantages': True}
    if write:
        _write_identical(destination / 'REPAIR_MANIFEST.json', receipt)
        for path, value in writes:
            _write_identical(path, value)
    return receipt


def validate_repaired_states(branches, config):
    """Compare the original signed environment contracts, allowing only the changed HTTP waits."""
    from .runtime import fingerprint, validate_group_initial_states
    if len({b.get('environment_version') for b in branches}) <= 1:
        return validate_group_initial_states(branches, allow_partial=True)
    old = Path(config['batch_repair']['source_batch']).resolve()
    new = (Path(config['run_root']) / 'batch-00000').resolve()
    comparable = []
    for branch in branches:
        path = Path(branch['_branch_directory']).resolve()
        manifest = read(path / 'runtime_manifest.json')
        collection = dict(read(path / 'collection_config.json'))
        collection.pop('output_dir', None)
        contract = {key: manifest[key] for key in
                    ('collector_root', 'worker_module', 'collector_manifest', 'environment_seed')}
        contract['collection_config'] = collection
        if fingerprint(contract) != branch['environment_version'] or manifest['environment_version'] != branch['environment_version']:
            raise ValueError('Stored collection contract differs from the sampled branch')
        expected = (1, 2) if path.is_relative_to(old) else (20, 60) if path.is_relative_to(new) else None
        retry = collection['technical_retry']
        if (retry['backoff_seconds'], retry['backoff_max_seconds']) != expected:
            raise ValueError('Unexpected source or backoff in repaired collection contract')
        # Include every other field in the comparison, including the attempt timeout.
        retry.pop('backoff_seconds')
        retry.pop('backoff_max_seconds')
        comparable.append({**branch, 'environment_version': fingerprint(contract)})
    return validate_group_initial_states(comparable, allow_partial=True)


def original_awm_seed(config, group_dir, context):
    """Recover the exact read-only SQLite input used by the original four rollouts."""
    if not (Path(group_dir) / 'GROUP_REPAIR.json').exists():
        return None
    spec = config['batch_repair']
    group = Path(spec['source_batch']) / Path(group_dir).name
    scored = group / 'group.scored.json'
    if sha256_file(scored) != spec['source_files_sha256'][str(scored)]:
        raise ValueError('AWM repair source group changed')
    root = (group / 'native-seed').resolve()
    ready = root / 'READY.json'
    proof = read(ready)
    name = proof['file']
    if (not re.fullmatch(r'initial-[a-f0-9]{32}\.db', name)
            or any(proof['context'].get(k) != v for k, v in context.items())
            or sha256_file(root / name) != proof['sha256']):
        raise ValueError('Original AWM database or task context differs')
    template = dict(host_directory=str(root), prepared_file=name, prepared_sha256=proof['sha256'],
                    receipt_sha256=sha256_file(ready), context=proof['context'])
    for branch in read(scored)['branches']:
        path = Path(branch['_branch_directory']).resolve()
        if not path.is_relative_to(group.resolve()):
            raise ValueError('Unexpected original AWM branch path')
        native = path / 'native_config.json'
        if native.is_file() and read(native).get('awm_initial_template') == template:
            return template
    raise ValueError('No original rollout attests the AWM seed database')


def authorized_repair_attempts(config, directory, logical_id, attempts):
    """A pre-update handoff can recollect exhausted technical slots once, using fresh attempt IDs."""
    root = Path(config['run_root'])
    receipt = root / 'first_step_handoff/handoff.json'
    if not receipt.is_file():
        return attempts
    handoff = read(receipt)
    if handoff.get('optimizer_updates_imported') != 0 or handoff['config_hash'] != read(root / 'RUN_MANIFEST.json')['config_hash']:
        return attempts
    for index in range(attempts):
        slot = directory / f'attempt-{index}'
        lease_path, branch_path = slot / 'NEX_INSTANCE.json', slot / 'branch.json'
        if not lease_path.is_file() or not branch_path.is_file():
            return attempts
        lease, branch = read(lease_path), read(branch_path)
        if (lease.get('cleanup') != 'confirmed' or lease.get('released_at', float('inf')) > handoff['at']
                or lease.get('branch_id') != f'{logical_id}-a{index}' or branch.get('branch_id') != lease['branch_id']
                or branch.get('status') not in ('technical_failed', 'collection_failed')):
            return attempts
    return attempts * 2


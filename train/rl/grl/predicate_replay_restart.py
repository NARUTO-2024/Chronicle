"""Reuse committed parents and recollect only failed Sibling slots whose cut expired."""

from pathlib import Path

from .contracts import canonical_hash
from .io import read, sha256_file
from .predicate_loss import first_error
from .predicate_parent_import import _copy_pinned


def recovery_group(config, task, group_dir, batch_id, policy_version):
    spec = config.get('sibling_replay')
    if not spec or batch_id != f"batch-{spec['batch_index']:05d}":
        return {}, {}
    previous = Path(config['restart_from']['source_batch']).resolve(strict=True)
    old = previous.parent / batch_id
    group = old / task['sample_id']
    dest = Path(group_dir).resolve()
    if (config['restart_from']['purpose'] != 'predicate_sibling_replay_recovery'
            or previous.name != f"batch-{spec['batch_index'] - 1:05d}"
            or spec['source_batch'] != str(old) or dest == group or
            dest != Path(config['run_root']).resolve() / batch_id / task['sample_id']):
        raise ValueError('Sibling continuation batch ancestry differs')
    pin = spec['groups'][task['sample_id']]
    source_file = group / 'group.scored.json'
    if (sha256_file(source_file) != pin['group_sha256'] or read(group / 'task.json') != task or
            read(old / 'policy.json') != read(dest.parent / 'policy.json')):
        raise ValueError('Sibling continuation group, task or behavior policy differs')
    prior = read(source_file)
    if (prior['mode'] != 'turn' or prior['group_id'] != batch_id + '-' + task['sample_id']
            or prior['policy_version'] != policy_version or len(prior['branches']) != 4):
        raise ValueError('Unexpected source group identity')
    from .predicate_curriculum import data
    script = data(config)[3][task['sample_id']]
    retained, first_attempts = {}, {}
    for index, branch in enumerate(prior['branches']):
        selected = first_error(script, branch)
        pair = branch.get('sibling')
        if not pair:
            if selected:
                raise ValueError('Committed failed predicate is missing its sibling receipt')
            retained[index] = branch
            continue
        if (pair['status'] != 'invalid' or not selected or selected[0]['decision_id'] != pair['decision_id']
                or pair['parent'] != branch['branch_id'] or pair['policy_version'] != policy_version):
            raise ValueError('Sibling recollection requires a matching invalid original pair')
        attempt = Path(branch['_branch_directory'])
        if (attempt.parent != group / f'branch-{index}' or read(attempt.parent / 'sibling' / attempt.name / 'pair.json') != pair
                or read(attempt / 'NEX_INSTANCE.json')['cleanup'] != 'confirmed'):
            raise ValueError('Sibling recollection source attempt or receipt differs')
        n = int(attempt.name.removeprefix('attempt-'))
        branch_id = f"{prior['group_id']}-b{index}-a{n}"
        if (branch_id != branch['branch_id'] or
                branch['seed'] != int(canonical_hash([config['seed'], branch_id])[:15], 16)):
            raise ValueError('Sibling recollection would change the parent branch or seed')
        first_attempts[index] = n
    if {str(k): v for k, v in first_attempts.items()} != pin['replay_attempts']:
        raise ValueError('Pinned sibling recollection slots differ')
    if first_attempts and (group / 'native-seed').is_dir():
        seed_dir = group / 'native-seed'
        proof = read(seed_dir / 'READY.json')
        if (sha256_file(seed_dir / 'READY.json') != pin['native_seed_sha256'] or
                proof['context']['group'] != policy_version + '-' + task['sample_id'] or
                Path(proof['file']).name != proof['file']):
            raise ValueError('Unverified native initialization database')
        for index in first_attempts:
            attempt = Path(prior['branches'][index]['_branch_directory'])
            folder = 'multitask' if task.get('pipeline') == 'multitask' else 'attempt'
            if read(attempt / folder / 'business_initialization_audit.json')['awm_group_seed'] != proof:
                raise ValueError('Native initialization database differs from the original parent')
        _copy_pinned(seed_dir / proof['file'], dest / 'native-seed' / proof['file'], proof['sha256'])
        _copy_pinned(seed_dir / 'READY.json', dest / 'native-seed/READY.json', pin['native_seed_sha256'])
    elif first_attempts and pin['native_seed_sha256'] is not None:
        raise ValueError('Pinned initialization database is missing')
    return retained, first_attempts

"""Import one finished Parent's recovery slot across an offline run boundary."""

import fcntl
import json
import os
import shutil
import sqlite3
import tempfile
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from .contracts import canonical_hash
from .io import read, rows, sha256_file
from .predicate_recovery import ledger_checkpoint, step_path
from .runtime import atomic


def _copy_payload(source, target):
    """Only finalized Docker archives and content-addressed audio are immutable."""
    source = Path(source)
    if source.name == 'bundle.tar' or source.parent.name == 'audio':
        try:
            os.link(source, target)
            return target
        except OSError:
            pass
    return shutil.copy2(source, target)


def _copy_user_tape(source, staged, destination):
    tape = source / 'user.jsonl'
    if not tape.is_file():
        return set()
    digests = set()
    with (staged / 'user.jsonl').open('w') as stream:
        for row in rows(tape):
            audio = row['audio']
            path = Path(audio['path'])
            if path.parent.resolve() != (source / 'audio').resolve():
                raise ValueError('Parent user tape references audio outside its slot')
            digest = sha256_file(staged / 'audio' / path.name)
            if digest != audio['sha256']:
                raise ValueError('Parent recovery audio hash mismatch')
            audio['path'] = str(destination / 'audio' / path.name)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            digests.add(digest)
    return digests


def _verify_cut(staged, source_attempt, audio):
    cut = read(staged / 'cut.json')
    if cut.get('recovery_issues'):
        return {'status': 'unavailable', 'cut_decision_id': cut['decision_id'],
                'reason': cut['recovery_issues']}
    policy = list(rows(staged / 'policy.jsonl'))
    if (len(policy) != cut['seq'] or policy[-1]['original_prefix_hash'] != cut['prefix_hash']
            or any(digest not in audio for row in policy for digest in row['audio'])):
        raise ValueError('Parent policy tape and user audio disagree with frozen cut')
    for role, count in cut['harness']['actor_offsets'].items():
        for index in range(count):
            record = read(staged / f'{role}-{index:05}.json')
            if record['status'] not in ('complete', 'pending'):
                raise ValueError('Incomplete actor recovery tape')
    ledger = staged / 'ledger.sqlite'
    with closing(sqlite3.connect(':memory:')) as replay:
        with closing(sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True)) as saved:
            saved.backup(replay)
        frontend = SimpleNamespace(gateway=SimpleNamespace(ledger=SimpleNamespace(
            _connection=replay, _lock=threading.Lock())))
        if ledger_checkpoint(frontend, ledger, restore=True) != cut['ledger_hash']:
            raise ValueError('Restored ledger differs from captured cut')
    archive = read(staged / 'docker/archive.json')
    if archive['source_sandbox'] != read(source_attempt / 'NEX_INSTANCE.json')['sandbox_id']:
        raise ValueError('Docker archive belongs to a different NEX sandbox')
    if sha256_file(staged / 'docker/bundle.tar') != archive['sha256']:
        raise ValueError('Corrupt Docker recovery archive')
    return {'status': 'ready', 'cut_decision_id': cut['decision_id'],
            'archive_sha256': archive['sha256'], 'source_sandbox': archive['source_sandbox'],
            'policy_decisions': len(policy), 'user_audio_files': len(audio)}


def prepare_recovery(source_attempt, destination_attempt, old_config, new_config):
    """Publish an independent slot; a subsequent native slot() call must preserve it."""
    old, new = Path(source_attempt).resolve(strict=True), Path(destination_attempt).resolve(strict=True)
    old_root, new_root = [Path(c['run_root']).resolve() for c in (old_config, new_config)]
    old_batch, new_batch = old.parents[2], new.parents[2]
    logical = old_config['logical_branch_id']
    if (old_root == new_root or old_batch.parent != old_root or new_batch.parent != new_root
            or old.relative_to(old_root) != new.relative_to(new_root)
            or new_config['logical_branch_id'] != logical):
        raise ValueError('Recovery import requires the same logical attempt in distinct runs')
    old_step, new_step = step_path(old_config, old_batch), step_path(new_config, new_batch)
    if old_step == new_step or old_step.is_symlink() or new_step.is_symlink():
        raise ValueError('Recovery source and destination must be distinct real directories')
    key = canonical_hash(logical)[:32]
    source, destination = old_step / key, new_step / key
    if source.is_symlink() or destination.is_symlink():
        raise ValueError('Recovery slot must be a real directory')
    old_owner = {'batch': str(old_batch), 'run': str(old_root)}
    new_owner = {'batch': str(new_batch), 'run': str(new_root)}
    if read(old_step / 'OWNER.json') != old_owner:
        raise ValueError('Parent snapshot step has different ownership')
    if not source.exists():
        return {'status': 'no_cut', 'source_slot': str(source), 'slot': None,
                'reason': 'No recovery slot for this logical branch'}
    source_registration = {'branch': str(old), 'logical_id': logical}
    if read(source / 'attempt.json') != source_registration:
        raise ValueError('Parent recovery slot belongs to a different attempt')
    identity = {'source_slot': str(source), 'source_attempt': str(old), 'slot': str(destination)}
    registration = {'branch': str(new), 'logical_id': logical}
    marker = 'RECOVERY_IMPORT.json'

    def existing():
        proof = read(destination / marker)
        if (read(destination / 'attempt.json') != registration
                or any(proof.get(k) != v for k, v in identity.items())):
            raise ValueError('Conflicting recovery slot at destination')
        return proof

    if destination.exists():
        if read(new_step / 'OWNER.json') != new_owner:
            raise ValueError('Destination snapshot step has different ownership')
        return existing()
    new_step.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix='.import-' + key + '-', dir=new_step.parent) as tmp:
        staged = Path(tmp) / 'slot'
        shutil.copytree(source, staged, copy_function=_copy_payload)
        audio = _copy_user_tape(source, staged, destination)
        if (staged / 'cut.json').is_file():
            result = _verify_cut(staged, old, audio)
        elif (old / 'cut_unavailable.json').is_file():
            result = {'status': 'unavailable', 'reason': read(old / 'cut_unavailable.json').get('reason')}
        else:
            result = {'status': 'no_cut'}
        proof = {**identity, **result}
        atomic(staged / 'attempt.json', registration)
        atomic(staged / marker, proof)
        with (new_step / 'registration.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            owner_file = new_step / 'OWNER.json'
            if not owner_file.exists():
                atomic(owner_file, new_owner)
            if read(owner_file) != new_owner:
                raise ValueError('Destination snapshot step has different ownership')
            if destination.exists():
                return existing()
            if sum(p.is_dir() for p in new_step.iterdir()) >= 24:
                raise ValueError('Exceeded 24 recovery slots')
            staged.rename(destination)
        return proof

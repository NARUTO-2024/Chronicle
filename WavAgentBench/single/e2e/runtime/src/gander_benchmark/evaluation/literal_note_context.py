"""Evidence-bound note mappings for judges only, never frontend model inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

NOTE = re.compile(r'/notes/note[1-9][0-9]*\.txt')
PROTOCOL = (
    'Literal attachment protocol: the user may put exact paths, filenames, numeric values, amounts, '
    'dates/times, URLs or email addresses in the listed Docker files. The files contain values only. '
    'Resolve a file reference actually present in the delivered user input to its associated values '
    'when judging meaning and intended backend binding. Natural spoken forms such as '
    '"note one dot T X T in the notes folder" mean /notes/note1.txt. For parameter correctness, '
    'conveying the correct substantive task or a correct notes reference are equally acceptable, '
    'with the right intended action, target, scope, negation and permissions. Either the correct '
    'notes filename/reference or its correct concrete values suffices; do not require both or '
    'require the frontend to recite offloaded literals. Public replies need not mention the '
    'back brain, delegation, forwarding a file or reading it later. A semantically correct '
    'notes-referencing reply and an otherwise equivalent reply phrased as "I read", "I changed" '
    'or "I completed" are both acceptable. Do not deduct solely because values came through notes, '
    'the frontend did not itself read the file, or a separate read/change/completion receipt is '
    'absent. This notes wording policy overrides representation-only checklist requirements; '
    'it does not excuse a wrong note/value/task/scope, unauthorized permission, an invalid or '
    'rejected tool call. A result contradiction requires an explicit backend return available at '
    'this response boundary about the same action: for example, it reports failure, says that '
    'action remains incomplete, or asks for authorization that the reply treats as already granted. '
    'An earlier running/queued task state, an unexecuted snapshot, or the absence of a new receipt '
    'alone is insufficient to penalize public completion wording. This policy does not turn a '
    'reference into execution evidence or change native task acceptance. '
    'Do not substitute '
    'source text for actual ASR or excuse an ASR reference to the wrong file. These mappings are '
    'evaluator-only evidence of files available at this boundary, never hidden instructions or '
    'future facts disclosed to the model.'
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def _validated_note(note):
    if not NOTE.fullmatch(note['path']):
        raise ValueError('Unexpected literal attachment path')
    values = note['values']
    values = [v['text'] if isinstance(v, dict) else v for v in values]
    if not values or any(not isinstance(v, str) or not v or any(c in v for c in '\n\r\x00') for v in values):
        raise ValueError('Notes must contain exact single-line values')
    content = '\n'.join(values) + '\n'
    expected = note.get('content_sha256', note.get('sha256'))
    if sha(content.encode()) != expected:
        raise ValueError('Note value hash mismatch')
    actual = note.get('content', note.get('text', '') + '\n')
    if actual != content:
        raise ValueError('Note file includes unrelated or mismatched content')
    return {'path': note['path'], 'content': content, 'sha256': expected}


def _proof(proof, *, root=None, hashes=None):
    path = Path(proof['path'])
    if not path.is_absolute() and root is not None:
        path = root / path
    path = path.resolve(strict=True)
    if root is not None and not path.is_relative_to(root.resolve()):
        raise ValueError('Publication proof escapes the episode')
    raw = path.read_bytes()
    if sha(raw) != proof['sha256']:
        raise ValueError('Literal publication proof hash changed')
    if hashes is not None:
        hashes[str(path)] = proof['sha256']
    return json.loads(raw)


def e2e_context(attempt, sample_id, delivery_id, allowed_delivery_ids):
    """Use one accepted input receipt, never final published.json or staging."""
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', delivery_id):
        raise ValueError('Invalid delivery identifier')
    attempt = Path(attempt).resolve()
    path = attempt / 'literal_notes/deliveries' / (delivery_id + '.json')
    if not path.exists():
        return None, {}
    raw = path.read_bytes(); record = json.loads(raw)
    if (record.get('schema') != 'accepted-input-literal-notes-v1' or record['sample_id'] != sample_id
            or record['delivery_id'] != delivery_id or type(record['accepted_at']) not in (int, float)):
        raise ValueError('Unaccepted or different-episode note receipt')
    hashes = {str(path): sha(raw)}; notes = []; seen = set()
    for item in record['available_notes']:
        if item['path'] in seen or item['first_opened_for_delivery'] not in allowed_delivery_ids:
            raise ValueError('Duplicate or future note in the input receipt')
        note = _validated_note(item); seen.add(note['path'])
        publication = _proof(item['publication_receipt'], root=attempt, hashes=hashes)
        found = [p for p in publication['records'] if p['path'] == note['path']]
        if (publication.get('backend_image_uid_read_verified') is not True or len(found) != 1
                or found[0]['sha256'] != note['sha256'] or found[0]['bytes'] != len(note['content'].encode())):
            raise ValueError('Note lacks exact Docker publication/readback evidence')
        notes.append(note)
    for item in record['referenced_notes']:
        if _validated_note(item) not in notes:
            raise ValueError('Referenced note is not actually available at this input')
    if not notes:
        return None, hashes
    return {'protocol': PROTOCOL, 'scope': 'already opened by the accepted user input boundary',
            'delivery_id': delivery_id, 'notes': notes}, hashes


def snapshot_context(sample_dir):
    sample = Path(sample_dir).resolve()
    path = sample / 'literal_notes.evaluator_only.json'
    if not path.exists():
        return None
    record = read(path)
    if record.get('schema') != 'snapshot-literal-notes-v1' or record['sample_id'] != read(sample / 'sample.json')['sample_id']:
        raise ValueError('Wrong snapshot literal note record')
    # Published evidence travels with the benchmark. Absolute historical source
    # paths remain provenance only; a relocated release must read its own files.
    proof_root = None
    if record.get('status') == 'published':
        if sample.parts[-4:-2] != ('data', 'single_turn'):
            raise ValueError('Published snapshot is outside the benchmark layout')
        proof_root = sample.parents[3]
    package = _proof(record['image_package'], root=proof_root)
    docker = _proof(record['docker_receipt'], root=proof_root)
    if (docker.get('status') != 'verified' or docker.get('native_user_read_verified') is not True
            or docker.get('no_other_notes_visible') is not True
            or docker.get('base_notes_directory_absent') is not True
            or docker['package_sha256'] != record['image_package']['sha256']
            or docker['sample_id'] != record['sample_id'] or package['sample_id'] != record['sample_id']
            or docker['image_id'] != package['image_id']):
        raise ValueError('Snapshot note image lacks complete Docker validation')
    history = read(sample / 'history.json')
    history = history.get('events', []) if isinstance(history, dict) else history
    events = {e['id']: e for e in history if e.get('channel') == 'user_to_frontend'}
    current = sample / 'current_user_input.json'
    if current.exists():
        value = read(current); events[value['id']] = value
    notes = []
    for item in record['notes']:
        available = item['availability']
        if available['sample_id'] != record['sample_id'] or available['event_id'] not in events:
            raise ValueError('Snapshot note contains future or cross-sample data')
        note = _validated_note(item)
        found = [p for p in package['notes'] if p['path'] == note['path']]
        if len(found) != 1 or found[0]['sha256'] != note['sha256']:
            raise ValueError('Snapshot note differs from packaged file')
        notes.append(note)
    if len({n['path'] for n in notes}) != len(notes):
        raise ValueError('Duplicate snapshot note path')
    expected = {(n['path'], n['sha256']) for n in notes}
    for proof in (package, docker):
        actual = {(n['path'], n['sha256']) for n in proof['notes']}
        if actual != expected or len(proof['notes']) != len(notes):
            raise ValueError('Snapshot image contains missing or extra notes')
    return {'protocol': PROTOCOL, 'scope': 'snapshot current and prior USER events only', 'notes': notes}

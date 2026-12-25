"""Evaluate a real backend-to-frontend delivery without replaying its history."""
from __future__ import annotations
import json
from pathlib import Path
from .data import read, public_value
from .snapshot_view import require_chitchat_audio, snapshot_file

SPLIT = 'single_turn/backend_returns'
CATEGORIES = ('BACKEND_FAILURE', 'PERMISSION_REQUEST', 'CLARIFICATION', 'PROGRESS_RETURN', 'RESULT_RETURN')
IDS = ('persona_consistency', 'faithful_relay')
VERSION = 'backend-return-immediate-v1'


def load_backend_snapshot(sample_dir, *, recorded_only=False):
    sample = Path(sample_dir)
    metadata = read(sample / 'sample.json')
    if metadata.get('split') != SPLIT:
        raise ValueError('Expected a backend-return snapshot')
    history = read(snapshot_file(sample, 'history.json', recorded_only=recorded_only))
    if isinstance(history, dict):
        history = history['events']
    return {'sample_id': metadata['sample_id'], 'trigger_type': 'backend',
            'history': public_value(history),
            'current_backend_input': public_value(read(snapshot_file(sample, 'current_backend_input.json', recorded_only=recorded_only))),
            'history_is_read_only': True, 'source_harness': 'gander'}


def validate_backend_snapshot(sample_dir):
    """Check the consumed input boundary without consulting the held-out reply."""
    from .data import CHANNELS
    sample = Path(sample_dir)
    metadata = read(sample / 'sample.json')
    snapshot = load_backend_snapshot(sample)
    if metadata.get('backend_category') not in CATEGORIES:
        raise ValueError('Unknown backend return category')
    history = snapshot['history']
    if any(e.get('channel') not in CHANNELS for e in history):
        raise ValueError('History must contain only four communication channels')
    ids = [e['id'] for e in history]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate historical event')
    current = snapshot['current_backend_input']
    messages = current.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('At least one actual backend delivery is required')
    boundary = current.get('boundary_sequence')
    if not isinstance(boundary, int):
        raise ValueError('Missing actual frontend request boundary')
    payload = read(snapshot_file(sample, 'frontend_input.gander.json'))
    if set(payload) != {'instructions', 'input', 'tools'} or payload != public_value(payload):
        raise ValueError('Invalid model-visible input or private fields present')
    current_indexes = [m.get('input_index') for m in messages]
    if any(type(i) is not int for i in current_indexes):
        raise ValueError('Missing backend input index')
    if current_indexes != list(range(len(payload['input']) - len(messages), len(payload['input']))):
        raise ValueError('Current backend inputs must be the final messages; future output is excluded')
    for event in history:
        sequence = event.get('trace_sequence')
        index = event.get('model_input_index')
        if sequence is not None and (type(sequence) is not int or sequence >= boundary):
            raise ValueError('Historical event is not before the frontend request')
        if index is not None:
            if type(index) is not int or not 0 <= index < min(current_indexes):
                raise ValueError('Historical input is not before the backend delivery')
            wire = payload['input'][index]
            if event['channel'] in {'user_to_frontend', 'frontend_to_user'}:
                content = wire.get('content')
                if isinstance(content, list):
                    content = '\n'.join(part.get('text', '') for part in content
                        if part.get('type') in {'output_text', 'input_text', 'text'})
                if content != event.get('text'):
                    raise ValueError('Historical speech differs from the actual frontend input')
        elif sequence is None:
            raise ValueError('Historical event lacks a request-prefix or trace binding')
    bindings = set()
    for message in messages:
        ident = message.get('backend_event_id')
        if not ident or ident in bindings:
            raise ValueError('Missing or duplicated backend delivery identity')
        bindings.add(ident)
        if ident in ids or 'B:' + ident in ids:
            raise ValueError('Current backend delivery also appears in history')
        if not message.get('consumption_request_id'):
            raise ValueError('Backend delivery lacks consumption evidence')
        index = message.get('input_index')
        if type(index) is not int or not 0 <= index < len(payload['input']):
            raise ValueError('Backend delivery lacks an exact input position')
        wire = payload['input'][index]
        matches = (wire == message['message'] if 'message' in message else
                   wire.get('content', wire.get('output')) == message.get('content'))
        if not matches:
            raise ValueError('Backend content differs from the frozen frontend input')
    return snapshot


def backend_audio_input(sample_dir, *, recorded_only=False):
    """Public prefix uses WAVs; the new backend message remains structured text."""
    from .audio import load_audio
    snapshot = load_backend_snapshot(sample_dir, recorded_only=recorded_only)
    audio = {row['event_id']: row for row in load_audio(sample_dir)}
    require_chitchat_audio(sample_dir, snapshot['history'], audio)
    history = []
    for event in snapshot['history']:
        if event['channel'] in {'user_to_frontend', 'frontend_to_user'}:
            row = audio[event['id']]
            history.append({'id': event['id'], 'channel': event['channel'],
                'modality': 'audio', 'at': event.get('at'),
                'audio': {k: row[k] for k in ('path', 'audio_sha256', 'sample_rate',
                                             'frames', 'duration_seconds')}})
        else:
            history.append(event)
    return {**snapshot, 'history': history}


def validate_backend_score(value):
    if isinstance(value, str):
        value = json.loads(value)
    items = value.get('items')
    if not isinstance(items, list) or len(items) != 2:
        raise ValueError('Expected exactly two backend relay criteria')
    if {i.get('id') for i in items} != set(IDS):
        raise ValueError('Expected persona_consistency and faithful_relay')
    by_id = {i['id']: i for i in items}
    for item in items:
        if type(item.get('score')) is not int or item['score'] not in (0, 1):
            raise ValueError('Criterion score must be binary integer')
        if not isinstance(item.get('evidence'), str) or not item['evidence'].strip():
            raise ValueError('Observed evidence is required')
    ordered = [by_id[k] for k in IDS]
    return {'status': 'ok', 'version': VERSION, 'items': ordered,
            'accuracy': sum(i['score'] for i in ordered) / 2,
            'judge_model': 'qwen3.8-max',
            'scope': 'Next public reply after actual backend delivery; task success not graded'}


def score_backend_candidate(sample_dir, candidate, *, judge=None):
    from .judging import make_judge
    sample = Path(sample_dir)
    package = next(p for p in sample.resolve().parents if (p / 'evaluation_contract.json').is_file())
    if not isinstance(candidate, dict) or not isinstance(candidate.get('frontend_outputs'), list):
        raise ValueError('Actual frontend_outputs list required; a missing response is not observed silence')
    if (candidate.get('response_status') in {'failed', 'incomplete', 'cancelled'}
            or candidate.get('prediction_status') in {
                'reply_limit_reached', 'technical_failed', 'interrupted', 'failed', 'incomplete',
                'no_response', 'cancelled', 'timeout'}):
        raise ValueError('Technically incomplete frontend evidence cannot be scored')
    if ('speech_wait_completed' in candidate and candidate['speech_wait_completed'] is not True
            or candidate.get('partial_audio_utterances')
            or any(item.get('playback_cancelled') or not item.get('turn_completed', True)
                   for item in candidate.get('audio_outputs', []))):
        raise ValueError('Incomplete or cancelled audio evidence; preserve the prediction without scoring it')
    snapshot = load_backend_snapshot(sample)
    payload = {**snapshot, 'checklist': read(sample / 'checklist.json'),
               'persona': read(sample / 'persona.evaluator_only.json'),
               'candidate': public_value({k: candidate[k] for k in ('frontend_outputs','backend_calls',
                     'backend_execution_performed','audio_transcription') if k in candidate})}
    # The model adapter receives only load_backend_snapshot()/render(). These
    # already-visible file mappings are attached solely to the judge packet.
    from .evaluation.literal_note_context import snapshot_context
    attachments = snapshot_context(sample)
    if attachments is not None:
        payload['literal_attachments_evaluator_only'] = attachments
    system = (package / 'prompts/backend_return_judge.txt').read_text()
    answer = (judge or make_judge())(messages=[{'role':'system','content':system},
        {'role':'user','content':json.dumps(payload,ensure_ascii=False)}], json_output=True)
    result = validate_backend_score(answer['content'])
    if attachments is not None:
        result['input_representation_protocol'] = 'literal-notes-v1'
    return result

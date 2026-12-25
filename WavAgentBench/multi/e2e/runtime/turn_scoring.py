"""Score all causal frontend inputs using the single-task benchmark rubric.

The evidence projection only translates storage schemas. Native request IDs,
delivery receipts and the reference causal slicer determine output ownership.
No private script nodes or future outcomes are supplied to the judge.
"""
import argparse
import asyncio
import copy
import json
from pathlib import Path

from common import ROOT, BENCH, bootstrap, read, save, sha


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def project(attempt, persona=None):
    attempt = Path(attempt)
    target = attempt / 'turn_evaluation/evidence'
    trace = lines(attempt / 'trace.jsonl')
    public = lines(attempt / 'public_dialogue.jsonl')
    normalized = []
    receipts = {}
    idle_ids = {m["id"] for m in public if m.get("role") == "user" and m.get("speech_kind") == "chitchat"}
    for seq, event in enumerate(trace, 1):
        event = copy.deepcopy(event)
        event['event_type'] = event.pop('event', event.get('event_type', 'unknown'))
        event['sequence'] = seq
        event.setdefault('event_id', 'multitask-event-' + str(seq))
        normalized.append(event)
        if event['event_type'] == 'trusted_turn_bound':
            receipts[event['turn_id']] = {'utterance': event['text'], 'purpose': 'chitchat' if event['turn_id'] in idle_ids else 'ordinary'}
    target.mkdir(parents=True, exist_ok=True)
    (target / 'private_trace').mkdir(exist_ok=True)
    (target / 'private_trace/events.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in normalized))
    (target / 'public_dialogue.jsonl').write_text(''.join(json.dumps({**e,
        'actor': 'frontend' if e['role'] == 'assistant' else 'user'}, ensure_ascii=False) + '\n' for e in public))
    save(target / 'state.json', {'receipts': receipts})
    # This projection deliberately has no primary_interaction or future agenda.
    save(target / 'script.json', {})
    save(target / 'persona.evaluator_only.json', {'persona': persona or {
        'profile_available': False,
        'instruction': 'No authored profile was supplied. Judge only expressed needs and observed communication preferences; do not invent a biography.'}})
    save(target / 'summary.json', read(attempt / 'summary.json') if (attempt / 'summary.json').exists() else {})
    save(target / 'provenance.json', {str(attempt / f): sha(attempt / f)
         for f in ('trace.jsonl', 'public_dialogue.jsonl')})
    return target, normalized


def extract(attempt, persona=None):
    bootstrap(credentials=False)
    from gander_benchmark.evaluation.turn_evidence_v2 import extract_turns
    attempt = Path(attempt)
    target, events = project(attempt, persona)
    evidence = extract_turns(BENCH, target, target, verify_audio=False)
    evidence['sample_id'] = read(attempt / 'frozen/row.json')['sample_id']
    evidence.pop('main_interaction_delivery_ids', None)
    evidence['protocol'] = 'multitaYOUR_API_KEY'
    bounds = {e['turn_id']: e for e in events if e['event_type'] == 'trusted_turn_bound'}
    boundaries = {p.stem: read(p) for p in (attempt / 'input_boundaries').glob('*.json')}
    failures = [e for e in events if e['event_type'] == 'frontend_model_failure']
    for turn in evidence['turns']:
        turn.pop('is_main_interaction', None)
        cutoff = turn['input']['response_boundary']['public_history_cutoff_sequence']
        request_ids = set(turn['input']['response_boundary']['request_ids'])
        model_failures = []
        for failure in failures:
            preceding = [e for e in events if e['event_type'] == 'frontend_request' and e['sequence'] < failure['sequence']]
            if preceding and preceding[-1]['request_id'] in request_ids:
                model_failures.append(failure)
        if model_failures:
            turn['input']['candidate']['model_failures'] = model_failures
            # A fully saved generated format/length failure is model evidence,
            # not an unavailable transport. Keep all unrelated evidence errors.
            reasons = [r for r in turn.get('reason', '').split(';') if r and r != 'frontend_transport_or_runtime_error']
            turn['status'] = 'evidence_error' if reasons else 'ready'
            if reasons:
                turn['reason'] = ';'.join(reasons)
            else:
                turn.pop('reason', None)
        notes = {}
        for ident, bound in bounds.items():
            if bound['sequence'] > cutoff:
                continue
            boundary = boundaries.get(ident, {})
            for note in boundary.get('literal_attachments', []):
                proof = attempt / 'literal_notes' / (ident + '.json')
                if proof.exists():
                    receipt = read(proof)
                    if any(n.get('path') == note['path'] and n.get('sha256') == note.get('sha256')
                           for n in receipt.get('records', [])):
                        notes[note['path']] = note
                        evidence['source_hashes'][str(proof)] = sha(proof)
        if notes:
            turn['input']['literal_attachments_evaluator_only'] = {
                'scope': 'Only notes actually published before this input boundary',
                'notes': list(notes.values())}
    plugged_harness = _resolve_plugged_harness(attempt)
    if plugged_harness is not None:
        evidence['plugged_harness'] = plugged_harness
        for turn in evidence['turns']:
            if isinstance(turn.get('input'), dict):
                turn['input']['plugged_harness'] = plugged_harness
    from collections import Counter
    evidence['counts'] = dict(Counter(t['status'] for t in evidence['turns']))
    save(attempt / 'turn_evaluation/evidence.json', evidence)
    return evidence


def _resolve_plugged_harness(attempt):
    """Resolve the active Naruto HarnessProfile judge_descriptor for an E2E attempt, if recorded."""
    attempt = Path(attempt)
    harness_id = None
    for cfg_path, keys in (
        (attempt / 'frozen/frontend_config.json', ('harness',)),
        (attempt.parent / 'system_under_test.json', ('component_options', 'harness')),
    ):
        if not cfg_path.is_file():
            continue
        try:
            cur = read(cfg_path)
            for k in keys:
                cur = cur.get(k) if isinstance(cur, dict) else None
            if isinstance(cur, str) and cur.strip():
                harness_id = cur.strip()
                break
        except Exception:
            continue
    if not harness_id:
        return None
    try:
        import sys as _sys
        naruto_root = Path(__file__).resolve().parents[2]
        if str(naruto_root) not in _sys.path:
            _sys.path.insert(0, str(naruto_root))
        from naruto import load_harness_profile
        return load_harness_profile(harness_id, naruto_root).judge_descriptor()
    except Exception:
        return {'harness_id': harness_id}


def prompt():
    value = (BENCH / 'prompts/turn_based_judge_v2.txt').read_text()
    value = '\n'.join(line for line in value.splitlines()
                      if not line.startswith('The designated main interaction'))
    return value + '\nThis is a multi-task episode. There is no designated main interaction and no main-node metric. Evaluate the actual input and its entire immediate response chain only. An absent authored persona must not be replaced with invented preferences. Recorded candidate.model_failures (invalid tool protocol or token-limit termination) are model errors, not technical exclusions; grade their actual impact on the required reply and operation.\n'


def summarize(rows):
    result = {}
    for kind in ('ALL', 'USER', 'BACKEND', 'CHITCHAT'):
        selected = [r for r in rows if kind == 'ALL' or r['input_kind'] == kind or (kind == 'USER' and r['input_kind'] == 'CHITCHAT')]
        valid = [r for r in selected if r['status'] == 'ok']
        result[kind] = {'total': len(selected), 'scored': len(valid),
            'errors': len(selected) - len(valid),
            'checklist_mean': sum(r['accuracy'] for r in valid) / len(valid) if valid else None,
            'all_correct_rate': sum(r['all_correct'] for r in valid) / len(valid) if valid else None}
    return result


async def score(attempt, persona=None):
    from transport import QwenChat, parse_json
    from gander_benchmark.evaluation.turn_judging_v2 import validate_turn_result
    attempt = Path(attempt)
    rubric = prompt()
    config = attempt / 'frozen/frontend_config.json'
    if config.is_file() and read(config).get('model') == 'gpt-live-1':
        from live_components import extract as live_extract
        evidence = live_extract(attempt, persona)
        rubric += ('\nGPT-Live uses continuous audio. Judge the public audio transcript and actual native '
                   'delegations in the observed input-to-next-input window. No per-generation request ID exists. '
                   'For CHITCHAT any native delegation is a backend call.\n')
    else:
        evidence = extract(attempt, persona)
    (attempt / 'turn_evaluation/prompt.txt').write_text(rubric)
    client = QwenChat(attempt / 'turn_evaluation', 'turn_judge')
    rows = []
    try:
        for turn in evidence['turns']:
            target = attempt / 'turn_evaluation/turns' / ('%04d.json' % turn['turn_index'])
            binding = {'input': turn, 'prompt': rubric}
            import hashlib
            digest = hashlib.sha256(json.dumps(binding, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if target.exists() and read(target).get('binding_sha256') == digest and read(target)['status'] == 'ok':
                rows.append(read(target))
                continue
            row = {'turn_id': turn['turn_id'], 'input_kind': turn['input_kind'], 'binding_sha256': digest}
            if turn['status'] != 'ready':
                row.update(status='evidence_error', reason=turn.get('reason'), accuracy=None, all_correct=None)
            else:
                messages = [{'role': 'system', 'content': rubric},
                            {'role': 'user', 'content': json.dumps(turn['input'], ensure_ascii=False)}]
                try:
                    for trial in range(4):
                        answer = await client.call(messages, route='fallback' if trial == 3 else 'primary')
                        try:
                            row.update(validate_turn_result(parse_json(answer.get('content') or ''), turn['input_kind'], turn['input']['candidate']))
                            break
                        except (ValueError, KeyError, TypeError) as exc:
                            if trial == 3:
                                raise
                            messages.extend([answer, {'role': 'user', 'content': 'Return only the specified verdict JSON. Schema error: ' + str(exc)}])
                except Exception as exc:
                    row.update(status='judge_error', error_type=type(exc).__name__, error=str(exc), accuracy=None, all_correct=None)
            save(target, row)
            rows.append(row)
            save(attempt / 'turn_evaluation/result.json', {'protocol': evidence['protocol'], 'turns': rows, 'metrics': summarize(rows)})
    finally:
        await client.close()
    result = {'protocol': evidence['protocol'], 'turns': rows, 'metrics': summarize(rows),
              'request_coverage': evidence['request_coverage'], 'audit_errors': evidence['audit_errors']}
    save(attempt / 'turn_evaluation/result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('attempt', type=Path)
    parser.add_argument('--extract-only', action='store_true')
    args = parser.parse_args()
    bootstrap()
    result = extract(args.attempt) if args.extract_only else asyncio.run(score(args.attempt))
    print(json.dumps(result.get('metrics', result.get('counts')), ensure_ascii=False))

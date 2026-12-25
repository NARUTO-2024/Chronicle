"""Classify exhausted backbrain inference separately from native task outcomes."""
import json
from pathlib import Path

from .io import rows


def terminal_errors(attempt):
    attempt = Path(attempt)
    trace = attempt / ('trace.jsonl' if attempt.name == 'multitask' else 'private_trace/events.jsonl')
    relay = attempt / 'private_trace/backend_qwen_relay.jsonl'
    requests, turns, last_error = {}, {}, {}
    if relay.is_file():
        for event in rows(relay):
            ident = event.get('request_id')
            kind = event.get('event')
            if kind == 'upstream_error':
                last_error[ident] = {'last_upstream_error': event.get('error_type'),
                                     'last_http_status': event.get('http_status')}
            elif kind == 'request_error':
                # The relay emits this only when it returns an error or aborts
                # delivery. An upstream_error followed by success is recoverable.
                requests[ident] = {'request_id': ident, 'error_type': event.get('error_type'),
                                   **last_error.get(ident, {})}
            elif kind == 'request_end':
                last_error.pop(ident, None)
    if trace.is_file():
        for event in rows(trace):
            if (event.get('event_type', event.get('event')) != 'backend_appserver_event'
                    or event.get('actor') != 'backend'):
                continue
            msg = event.get('message')
            if not isinstance(msg, dict) or msg.get('method') != 'turn/completed':
                continue
            turn = msg.get('params', {}).get('turn', {})
            error = turn.get('error')
            if turn.get('status') != 'failed' or not isinstance(error, dict):
                continue
            try:
                payload = json.loads(error['message'])
            except (KeyError, TypeError, ValueError):
                continue
            detail = payload.get('error') if isinstance(payload, dict) else None
            if isinstance(detail, dict) and detail.get('type') == 'relay_error' and detail.get('code') in {
                'local_technical_retries_exhausted', 'response_delivery_failed_no_replay',
            }:
                turns[turn.get('id')] = {'turn_id': turn.get('id'), 'code': detail['code']}
    if requests or turns:
        return {'failed_requests': list(requests.values()), 'failed_turns': list(turns.values())}
    return None


def classify_branch(branch):
    if branch.get('status') not in {'complete', 'completed', 'succeeded', 'record_complete'}:
        return branch
    if not branch.get('attempt_dir'):
        return branch
    errors = terminal_errors(branch['attempt_dir'])
    if not errors:
        return branch
    reason = 'backend_transport_failed'
    reward = {'status': 'infrastructure_error', 'y': None, 'e': None,
              'evidence': {'reason': reason, **errors,
                           'original_termination': branch.get('termination'),
                           'original_task_reward': branch.get('task_reward')}}
    return {**branch, 'status': 'technical_failed', 'termination': reason,
            'task_reward': reward, 'decisions': []}

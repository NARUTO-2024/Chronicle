"""Keep synchronous dispatch ACKs in their original benchmark input chain.

Token prefixes and real execution records are immutable. ACK continuations stay
in the trajectory, but never spend a separate local-candidate selection slot.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

def input_owned_decisions(decisions, *, benchmark_source):
    source = str(Path(benchmark_source).resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from gander_benchmark.evaluation.turn_evidence_v2 import _business_sync_result

    eligible, chains, owner, excluded = [], {}, None, {}

    def exclude(decision, reason):
        identifier = decision['decision_id']
        decision['selected'] = False
        decision['benchmark_boundary_status'] = 'local_evidence_excluded'
        decision['benchmark_boundary_error'] = reason
        if owner is not None:
            decision['benchmark_input_owner'] = owner
            excluded.setdefault(owner, []).append({'decision_id': identifier, 'reason': reason})
        else:
            excluded.setdefault(identifier, []).append({'decision_id': identifier, 'reason': reason})

    for decision in sorted(decisions, key=lambda d: d['input_event']['delivery_seq']):
        event = decision['input_event']
        kind = event['source']
        if kind in ('user', 'backend', 'backbrain'):
            owner = decision['decision_id']
            decision['benchmark_input_owner'] = owner
            decision['benchmark_boundary_status'] = 'independent_input'
            eligible.append(decision)
            chains[owner] = [owner]
            continue
        if kind != 'harness' or owner is None:
            exclude(decision, 'cannot_bind_continuation_to_actual_input')
            if kind != 'harness':
                owner = None
            continue
        chains[owner].append(decision['decision_id'])
        history = decision['prefix']['context'].get('public_and_delivered_history', [])
        receipts = []
        for item in reversed(history):
            if item.get('type') != 'function_call_output':
                break
            try:
                value = json.loads(item['output']) if isinstance(item['output'], str) else item['output']
            except (KeyError, ValueError, TypeError):
                exclude(decision, 'missing_or_malformed_synchronous_receipt')
                break
            receipts.append(value)
        if decision.get('benchmark_boundary_status') == 'local_evidence_excluded':
            continue
        if not receipts:
            exclude(decision, 'missing_synchronous_tool_receipt')
            continue
        if any(_business_sync_result(value) for value in receipts):
            # Match the benchmark's evidence exclusion, never relabel substantive
            # business information as a harmless queue acknowledgement.
            exclude(decision, 'unsupported_substantive_synchronous_backend_return')
            continue
        decision['selected'] = False
        decision['benchmark_input_owner'] = owner
        decision['benchmark_boundary_status'] = 'synchronous_ack_continuation'
    # Match benchmark per-input evidence exclusions: one unsupported return
    # must not abort unrelated inputs, branches or the whole optimizer batch.
    for decision in eligible:
        if decision['decision_id'] in excluded:
            decision['selected'] = False
            decision['benchmark_boundary_status'] = 'local_evidence_excluded'
    eligible = [d for d in eligible if d['decision_id'] not in excluded]
    return eligible, {'protocol': 'benchmark_input_ownership_v1', 'chains': chains,
                      'independent_inputs': len(eligible),
                      'ack_continuations': sum(d.get('benchmark_boundary_status') == 'synchronous_ack_continuation'
                                               for d in decisions),
                      'excluded_inputs': excluded,
                      'native_tokens_modified': False}

"""Native-y/local8 channels. No accelerator, network or environment side effects."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .contracts import canonical_hash, validate_batch

VERSION = 'separate_channel_token_mean_v2'
SCHEMA = 'gander_two_channel_tokens_v2'
COVERAGE = 'submitted_coordination_v1'
USER_REPLIES = 'user_input_main_replies_v1'
ALL_REPLIES = 'all_main_replies_v1'
FIELDS = ('task_advantages', 'local_advantages', 'task_loss_mask', 'local_loss_mask')
# Current Gander TaskControlStatus/TaskControlResult, not a guessed list of
# backend failures. "ambiguous" is a clarification, not an explicit rejection.
REJECT_STATUSES = frozenset({'invalid_action', 'no_such_task', 'unsupported'})


def task_coefficient(valid_groups, G_min=3):
    if type(G_min) is not int or G_min < 1:
        raise ValueError('G_min must be a positive integer')
    if type(valid_groups) is not int or valid_groups < 0:
        raise ValueError('G_valid must be a nonnegative integer')
    return 0.5 * min(1.0, valid_groups / G_min)


def native_group(group, epsilon):
    from .advantages import population_z
    eligible, excluded, experience_missing = [], {}, []
    branches = group.get('branches', [])
    independent = (all(type(b.get('seed')) is int for b in branches)
                   and len({b.get('seed') for b in branches}) == len(branches))
    for branch in branches:
        reward = branch.get('task_reward', {})
        y = reward.get('native_y', reward.get('y'))
        reason = None
        if group.get('local_only') or branch.get('local_only'):
            reason = 'local_only'
        elif not independent:
            reason = 'branch_random_streams_not_independent'
        elif branch.get('status') not in {'complete', 'completed', 'succeeded', 'record_complete'}:
            reason = 'technical_or_incomplete_branch'
        elif reward.get('status') == 'initial_state_unverified':
            reason = 'initial_state_unverified'
        elif reward.get('native_status', reward.get('status')) not in {'valid', 'ok'}:
            reason = 'native_acceptance_invalid'
        elif type(y) not in (int, float) or y not in (0, 1):
            reason = 'native_outcome_not_binary'
        elif not reward.get('evidence'):
            reason = 'native_evidence_missing'
        if reason:
            excluded[branch['branch_id']] = reason
        else:
            eligible.append((branch['branch_id'], y))
        e = reward.get('e')
        if (type(e) not in (int, float) or not math.isfinite(e) or not 0 <= e <= 1
                or reward.get('experience_status', 'valid') not in {'valid', 'ok'}):
            experience_missing.append(branch['branch_id'])
    ys = [y for _, y in eligible]
    comparable = len(ys) >= 2
    constant = bool(ys) and min(ys) == max(ys)
    adv = population_z(ys, epsilon) if comparable else [0.] * len(ys)
    return {'advantages': dict(zip((bid for bid, _ in eligible), adv)),
            'outcomes': dict(eligible), 'task_valid': comparable and not constant,
            'task_comparable': comparable, 'constant_y': comparable and constant,
            'excluded_branches': excluded, 'experience_missing': experience_missing}


def action_acceptance(span):
    receipt = span.get('delivery_result')
    value = receipt
    if isinstance(value, dict) and value.get('status') == 'returned':
        value = value.get('result')
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            value = None  # unstructured "rejected" is not a harness receipt
    explicit = isinstance(value, dict) and value.get('status') in REJECT_STATUSES
    # A recorded identity, when supplied, must identify THIS action.
    attached_id = value.get('action_id', value.get('call_id')) if isinstance(value, dict) else None
    if attached_id is not None and attached_id != span['action_id']:
        raise ValueError('Harness receipt belongs to a different action')
    return {'action_id': span['action_id'], 'accepted_k': int(not explicit),
            'receipt': copy.deepcopy(receipt),
            'receipt_status': value.get('status') if isinstance(value, dict) else None,
            'rejection_reason': value.get('reason', value.get('reason_key', value.get('status'))) if explicit else None,
            'receipt_unknown': not isinstance(value, dict) or value.get('status') not in
                (REJECT_STATUSES | {'ok', 'ambiguous'}),
            'masked_span': [span['start'], span['end']] if explicit else None}


def row_mask(row, channel, limit=None):
    masks, advantages = row[channel + '_loss_mask'], row[channel + '_advantages']
    if limit is not None:
        masks, advantages = masks[:limit], advantages[:limit]
    return [bool(m) and a != 0 for m, a in zip(masks, advantages)]


def union_mask(row, limit=None):
    if row.get('loss_version') != VERSION:
        masks, adv = row['loss_mask'], row['advantages']
        if limit is not None:
            masks, adv = masks[:limit], adv[:limit]
        return [bool(m) and a != 0 for m, a in zip(masks, adv)]
    return [a or b for a, b in zip(row_mask(row, 'task', limit), row_mask(row, 'local', limit))]


def actual_counts(rows, max_seq_length):
    result = {'task_valid_tokens': 0, 'local_valid_tokens': 0, 'overlap_valid_tokens': 0,
              'training_tokens': 0}
    for row in rows:
        n = max(0, max_seq_length - len(row['prefix']['input_ids']))
        task, local = row_mask(row, 'task', n), row_mask(row, 'local', n)
        result['task_valid_tokens'] += sum(task)
        result['local_valid_tokens'] += sum(local)
        result['overlap_valid_tokens'] += sum(a and b for a, b in zip(task, local))
        result['training_tokens'] += sum(a or b for a, b in zip(task, local))
    return result


def export_channels(batch, *, discount=.9, epsilon=1e-8, G_min=3,
                    max_seq_length=40960, verify_media=False, reject_mask=True,
                    task_coverage=COVERAGE):
    from .advantages import _local_group
    if task_coverage not in (COVERAGE, USER_REPLIES, ALL_REPLIES):
        raise ValueError('Unknown terminal coverage: ' + task_coverage)
    flat_replies = task_coverage in (USER_REPLIES, ALL_REPLIES)
    if flat_replies and (discount != 1 or reject_mask):
        raise ValueError('Main-reply credit requires flat weights and no acceptance gate')
    task_coefficient(0, G_min)
    if not 0 < discount <= 1 or not math.isfinite(discount) or epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError('Invalid discount/epsilon')
    if type(max_seq_length) is not int or max_seq_length < 2:
        raise ValueError('Invalid model limit')
    # Missing/unknown receipts are permitted in this version and retain task
    # eligibility. Missing local scoring evidence is audited per group below.
    validate_batch(batch, verify_media=verify_media, max_nodes=3,
                   allow_missing_delivery_result=True, allow_incomplete_local=True)
    rows, audit, groups = [], [], []
    stats = {'groups': len(batch['groups']), 'task_valid_groups': 0,
             'task_comparable_groups': 0, 'task_constant_y_groups': 0,
             'local_valid_groups': 0, 'local_invalid_groups': 0,
             'N_task_before_rejection_mask': 0, 'task_rejected_tokens': 0,
             'rejected_actions': 0, 'unknown_receipts': 0, 'experience_missing_branches': 0,
             'excluded_terminal_branches': 0, 'generated_candidates': 0,
             'excluded_rows_no_signal_or_length': 0}
    for group in batch['groups']:
        task = native_group(group, epsilon)
        groups.append({'group_id': group['group_id'], **task})
        stats['task_valid_groups'] += int(task['task_valid'])
        stats['task_comparable_groups'] += int(task['task_comparable'])
        stats['task_constant_y_groups'] += int(task['constant_y'])
        stats['experience_missing_branches'] += len(task['experience_missing'])
        stats['excluded_terminal_branches'] += len(task['excluded_branches'])
        for branch in group['branches']:
            bid = branch['branch_id']
            task_adv = task['advantages'].get(bid, 0.)
            submitted = []
            if not flat_replies:
                for decision in branch['decisions']:
                    original = next(c for c in decision['candidates'] if c['index'] == 0)
                    submitted.extend((decision['input_event']['delivery_seq'], s['start'], s)
                                     for s in original['spans'] if s['kind'] == 'coordination' and s.get('submitted'))
            submitted.sort(key=lambda x: (x[0], x[1]))
            order = {s['action_id']: i + 1 for i, (_, _, s) in enumerate(submitted)}
            K = len(submitted)  # rejected/missing receipts DO NOT renumber
            for decision in branch['decisions']:
                terminal_reply = (task_coverage == ALL_REPLIES or
                                  task_coverage == USER_REPLIES and decision['input_event']['source'] == 'user')
                # Local evidence is independent of native acceptance validity.
                local = _local_group(decision, epsilon)
                if decision.get('selected'):
                    stats['local_valid_groups' if local['valid'] else 'local_invalid_groups'] += 1
                for candidate in sorted(decision['candidates'], key=lambda c: c['index']):
                    stats['generated_candidates'] += 1
                    cid = candidate['candidate_id']; n = len(candidate['token_ids'])
                    la = local['advantages'].get(cid, 0.)
                    ta, lm, tm, base = [0.] * n, [int(la != 0)] * n, [0] * n, [0] * n
                    if terminal_reply and candidate['index'] == 0:
                        ta = [task_adv] * n
                        tm = [int(task_adv != 0)] * n
                        base = tm.copy()
                    spans = []
                    for span in candidate['spans']:
                        s = copy.deepcopy(span)
                        if not flat_replies and candidate['index'] == 0 and s['kind'] == 'coordination' and s.get('submitted'):
                            k = order[s['action_id']]; factor = discount ** (K - k + 1)
                            receipt = action_acceptance(s)
                            stats['rejected_actions'] += int(receipt['accepted_k'] == 0)
                            stats['unknown_receipts'] += int(receipt['receipt_unknown'])
                            accepted = receipt['accepted_k'] if reject_mask else 1
                            for t in range(s['start'], s['end']):
                                ta[t] = factor * task_adv
                                base[t] = int(ta[t] != 0)
                                tm[t] = base[t] * accepted
                            s.update(action_index=k, actions_total=K, reverse_action_index=K-k+1,
                                     discount=factor, task_component=factor*task_adv, **receipt)
                        spans.append(s)
                    identity = {'batch_id': batch['batch_id'], 'policy_version': batch['policy_version'],
                        'group_id': group['group_id'], 'sample_id': group['sample_id'], 'branch_id': bid,
                        'decision_id': decision['decision_id'], 'candidate_id': cid,
                        'candidate_index': candidate['index'], 'loss_version': VERSION}
                    if flat_replies:
                        identity['task_coverage'] = task_coverage
                    row = {**identity, 'id': canonical_hash(identity), 'schema_version': SCHEMA,
                           'prefix': decision['prefix'], 'prefix_hash': decision['prefix_hash'],
                           'token_ids': candidate['token_ids'], 'old_logprobs': candidate['old_logprobs'],
                           'task_advantages': ta, 'local_advantages': [la] * n,
                           'task_loss_mask': tm, 'local_loss_mask': lm, 'spans': spans}
                    for key in ('sampling', 'sampling_config_hash', 'reference_logprobs'):
                        if key in candidate: row[key] = candidate[key]
                    available = max(0, max_seq_length - len(decision['prefix']['input_ids']))
                    counts = actual_counts([row], max_seq_length)
                    before = sum(base[:available])
                    stats['N_task_before_rejection_mask'] += before
                    stats['task_rejected_tokens'] += before - counts['task_valid_tokens']
                    detail = {**identity, 'id': row['id'], 'selected': bool(decision.get('selected')),
                              'task_advantage': task_adv, 'local_advantage': la, 'spans': spans,
                              'native_outcome': task['outcomes'].get(bid),
                              'native_exclusion_reason': task['excluded_branches'].get(bid),
                              'experience': branch.get('task_reward', {}).get('e'),
                              'local_exclusion_reason': local['reason'], 'counts': counts,
                              'N_task_before_rejection_mask': before,
                              'prefix_length': len(decision['prefix']['input_ids']),
                              'completion_length': n, 'available_completion_tokens': available,
                              'skip_reason': None if counts['training_tokens'] else 'no_signal_before_model_limit'}
                    audit.append(detail)
                    if counts['training_tokens']:
                        rows.append(row)
                    else:
                        stats['excluded_rows_no_signal_or_length'] += 1
                    # A receipt window remains ONE of the eight local options.
                    # Its second generation has a distinct exact behavior prefix;
                    # never concatenate a harness receipt into sampled tokens or
                    # award terminal credit for an isolated control-plane replay.
                    for stage in candidate.get('local_window', {}).get('continuations', []):
                        second = stage['candidate']
                        n2 = len(second['token_ids'])
                        identity2 = {**identity, 'candidate_id': second['candidate_id'],
                                     'window_stage': 2, 'window_parent_candidate_id': cid}
                        row2 = {**identity2, 'id': canonical_hash(identity2), 'schema_version': SCHEMA,
                            'prefix': stage['prefix'], 'prefix_hash': stage['prefix_hash'],
                            'token_ids': second['token_ids'], 'old_logprobs': second['old_logprobs'],
                            'task_advantages': [0.] * n2, 'local_advantages': [la] * n2,
                            'task_loss_mask': [0] * n2, 'local_loss_mask': [int(la != 0)] * n2,
                            'spans': copy.deepcopy(second['spans'])}
                        for key in ('sampling', 'sampling_config_hash', 'reference_logprobs'):
                            if key in second: row2[key] = second[key]
                        counts2 = actual_counts([row2], max_seq_length)
                        detail2 = {**detail, **identity2, 'id': row2['id'], 'task_advantage': 0.,
                            'spans': row2['spans'], 'counts': counts2, 'N_task_before_rejection_mask': 0,
                            'prefix_length': len(stage['prefix']['input_ids']), 'completion_length': n2,
                            'available_completion_tokens': max(0, max_seq_length-len(stage['prefix']['input_ids'])),
                            'skip_reason': None if counts2['training_tokens'] else 'no_signal_before_model_limit'}
                        audit.append(detail2)
                        stats['generated_window_continuations'] = stats.get('generated_window_continuations', 0) + 1
                        if counts2['training_tokens']: rows.append(row2)
                        else: stats['excluded_rows_no_signal_or_length'] += 1
    stats.update(actual_counts(rows, max_seq_length))
    stats.update(training_rows=len(rows), G_valid=stats['task_valid_groups'], G_min=G_min,
                 lambda_task_eff=task_coefficient(stats['task_valid_groups'], G_min), local_weight=.5,
                 task_channel_empty=stats['task_valid_tokens'] == 0,
                 local_channel_empty=stats['local_valid_tokens'] == 0)
    stats['N_local_over_N_task'] = (stats['local_valid_tokens'] / stats['task_valid_tokens']
                                    if stats['task_valid_tokens'] else None)
    stats['task_empty_reason'] = ('no_valid_nonconstant_native_groups' if not stats['task_valid_groups']
        else 'coverage_rejection_or_model_limit_removed_all_task_tokens') if stats['task_channel_empty'] else None
    return {'schema_version': SCHEMA, 'loss_version': VERSION, 'batch_id': batch['batch_id'],
            'policy_version': batch['policy_version'], 'batch_hash': canonical_hash(batch),
            'reward_protocol': batch.get('reward_protocol'), 'rows': rows, 'audit': audit,
            'group_audit': groups, 'stats': stats,
            'config': {'mode': VERSION, 'G_min': G_min, 'discount': discount, 'epsilon': epsilon,
                       'max_seq_length': max_seq_length, 'local_max_nodes': 3,
                       'mask_explicitly_rejected_task_actions': reject_mask, 'task_coverage': task_coverage,
                       'reward_mode': 'native_y_and_local_checklist', 'experience_training_weight': 0,
                       'loss_denominator': 'each_channel_all_ranks_all_microbatches_effective_tokens'}}


def write_metadata(rows_path, export):
    from .io import write_new, sha256_file
    metadata = {k: export[k] for k in ('loss_version', 'batch_id', 'policy_version', 'batch_hash',
                                      'stats', 'config', 'group_audit')}
    metadata['rows_sha256'] = sha256_file(rows_path)
    path = Path(str(rows_path) + '.meta.json')
    if path.exists():
        if json.loads(path.read_text()) != metadata: raise ValueError('Channel export metadata changed')
    else:
        write_new(path, metadata)
    return metadata

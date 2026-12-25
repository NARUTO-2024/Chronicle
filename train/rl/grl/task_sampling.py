"""Deterministic random 4-code/4-general schedules, with auditable pool cycles.

Only task order changes: task objects, source eligibility, prompts and prior
trajectories are never modified. A repeated script must be collected anew using
the current policy. No services are started by this module.
"""
from __future__ import annotations

from collections import Counter
import math
import random

from .contracts import canonical_hash

MODE = 'random_4code_4general_v1'
GENERAL_SOURCES = {'agent_world_model', 'webshop', 'nvidia_workplace'}


def balanced_schedule(tasks, settings):
    if settings.get('mode') != MODE:
        raise ValueError('Unsupported task sampling mode')
    if 'seed' not in settings:
        raise ValueError('Task sampling needs an explicit reproducible seed')
    if settings.get('general_source_sampling') != 'pooled_uniform':
        raise ValueError('General scripts must be shuffled together across the three sources')
    ids = [task['sample_id'] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError('The eligible input manifest must contain unique script IDs')
    pools = {domain: sorted((t for t in tasks if t['domain'] == domain),
                            key=lambda t: t['sample_id']) for domain in ('code', 'general')}
    if sum(map(len, pools.values())) != len(tasks) or any(len(p) < 4 for p in pools.values()):
        raise ValueError('Expected at least four scripts per domain and no unknown domains')
    if {t['source'] for t in pools['general']} != GENERAL_SOURCES:
        raise ValueError('The general pool must include exactly the three approved sources')
    count = settings.get('batches')
    if count is None:
        count = math.ceil(max(map(len, pools.values())) / 4)
    if type(count) is not int or count < 1:
        raise ValueError('batches must be a positive integer')
    # Independent random streams: changing one pool does not reorder the other.
    rng = {name: random.Random(canonical_hash([settings['seed'], name]))
           for name in (*pools, 'batch')}
    pending = {name: [] for name in pools}
    cycles = {name: -1 for name in pools}
    cycle_audit, batches, ordered = [], [], []
    for index in range(count):
        chosen = []
        for domain, pool in pools.items():
            selected = []
            while len(selected) < 4:
                if not pending[domain]:
                    if cycles[domain] >= 0 and not settings.get('cycle_pools', False):
                        raise ValueError('Pool exhausted; explicitly configure cycle_pools for repeated sampling')
                    cycles[domain] += 1
                    pending[domain] = list(pool)
                    rng[domain].shuffle(pending[domain])
                    cycle_audit.append({'domain': domain, 'cycle': cycles[domain],
                        'sample_ids': [t['sample_id'] for t in pending[domain]]})
                selected_ids = {t['sample_id'] for t in selected}
                # At a cycle boundary, defer already selected items rather than
                # sampling the same script twice in one optimizer batch.
                position = next((i for i, t in enumerate(pending[domain])
                                 if t['sample_id'] not in selected_ids), None)
                if position is None:
                    raise ValueError('No distinct script available for a complete domain quota')
                selected.append(pending[domain].pop(position))
            chosen.extend(selected)
        rng['batch'].shuffle(chosen)
        batches.append({'batch_index': index, 'sample_ids': [t['sample_id'] for t in chosen],
                        'domains': dict(Counter(t['domain'] for t in chosen)),
                        'sources': dict(Counter(t['source'] for t in chosen))})
        ordered.extend(chosen)
    occurrences = Counter(t['sample_id'] for t in ordered)
    audit = {'version': MODE, 'settings': settings, 'input_hash': canonical_hash(tasks),
             'input_count': len(tasks), 'input_domains': {k: len(v) for k, v in pools.items()},
             'general_source_counts': dict(Counter(t['source'] for t in pools['general'])),
             'general_source_sampling': 'uniform scripts in combined pool, not equal source quotas',
             'scheduled_occurrences': len(ordered), 'unique_scheduled_scripts': len(occurrences),
             'repeated_occurrences': sum(n - 1 for n in occurrences.values()),
             'unseen_sample_ids': sorted(set(ids) - set(occurrences)),
             'cycles': cycle_audit, 'batches': batches,
             'schedule_hash': canonical_hash([t['sample_id'] for t in ordered]),
             'cached_rollouts_reused': False}
    return ordered, audit


def tasks_for_run(config, *, smoke=False):
    from .io import rows
    if config.get('curriculum'):
        if smoke:
            raise ValueError('Use explicit per-mode canaries; curriculum cannot silently drop modes')
        from .curriculum import schedule_for_run
        return schedule_for_run(config)
    tasks = list(rows(config['tasks_manifest']))
    settings = config.get('task_sampling')
    if smoke:
        requested = config['rollout'].get('smoke_sample_id')
        selected = [t for t in tasks if t['sample_id'] == requested] if requested else tasks[:1]
        if not selected:
            raise ValueError('Requested smoke task is not in the approved RL manifest')
        return selected, None
    if not settings:
        return tasks, None
    if config['rollout']['scripts_per_batch'] != 8:
        raise ValueError('Balanced sampling requires eight scripts per batch')
    if config.get('restart_from') or config.get('recovery'):
        raise ValueError('A new sampling schedule needs a fresh run; legacy cursor migration is not implicit')
    return balanced_schedule(tasks, settings)

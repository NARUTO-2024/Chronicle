"""Bind controller and trainer paths before allocating rollout or update workers."""
from __future__ import annotations

import copy
from pathlib import Path


def validate_update_output(training, output_dir):
    policy = training.get('checkpointing', {})
    if policy.get('enabled'):
        root = Path(policy['run_root']).resolve()
        if not Path(output_dir).resolve().is_relative_to(root):
            raise ValueError('Managed RL updates must remain inside their configured run root: '
                             f'output={Path(output_dir).resolve()}, run_root={root}')


def validate_run_paths(config, training):
    policy = training.get('checkpointing', {})
    if not policy:
        return
    root = Path(config['run_root']).resolve()
    if Path(policy['run_root']).resolve() != root:
        raise ValueError('Controller/trainer run_root differs; rebind checkpointing before sampling: '
                         f'controller={root}, trainer={Path(policy["run_root"]).resolve()}')
    if Path(policy['root']).resolve() != root / 'checkpoints' or policy['run_id'] != root.name:
        raise ValueError('Checkpoint directory/run_id differs from the controller run_root')
    for field, value in [('train.output_dir', training['train']['output_dir']),
                         ('launch.log_dir', training['launch']['log_dir'])]:
        if not Path(value).resolve().is_relative_to(root):
            raise ValueError(f'{field} is outside the controller run_root: {value}')
    validate_update_output(training, root / 'batch-00000/update')


def rebind_run(config, training, *, run_root, training_config, checkpoint=None):
    """Return new documents; never mutate historical configs or transfer deletion consent.

    All run-owned paths (including user TTS) are rebound. Shared input manifests,
    archives and service implementations retain their original identities.
    """
    old_roots = {Path(config['run_root']).resolve()}
    if training.get('checkpointing', {}).get('run_root'):
        old_roots.add(Path(training['checkpointing']['run_root']).resolve())
    root = Path(run_root).resolve()
    if root in old_roots:
        raise ValueError('A fresh run requires a new run_root')

    def replace(value):
        if isinstance(value, dict):
            return {k: replace(v) for k, v in value.items()}
        if isinstance(value, list):
            return [replace(v) for v in value]
        if isinstance(value, str) and value.startswith('/'):
            for old in sorted(old_roots, key=lambda p: len(str(p)), reverse=True):
                try:
                    return str(root / Path(value).relative_to(old))
                except ValueError:
                    pass
        return value

    current, trainer = replace(copy.deepcopy(config)), replace(copy.deepcopy(training))
    current.update(run_root=str(root), training_config=str(Path(training_config).resolve()))
    trainer['train']['output_dir'] = str(root / 'updates')
    trainer['launch']['log_dir'] = str(root / 'launcher')
    if current.get('speech'):
        current['speech']['audio_root'] = str(root / 'audio')
        if current['speech'].get('cosyvoice'):
            current['speech']['cosyvoice']['audio_root'] = str(root / 'audio')
    policy = trainer.get('checkpointing', {})
    if policy:
        policy.update(run_root=str(root), root=str(root / 'checkpoints'), run_id=root.name)
        # This utility creates a new scope, never a new authorization to delete.
        # Exact model + Adam publication is independent of deletion permission.
        policy.update(enabled=True, retention_mode='retain_all',
                      delete_old_rl_checkpoints_authorized=False)
        policy.pop('authorization', None)
    trainer['train']['save_total_limit'] = None
    for key in ('restart_from', 'recovery'):
        current.pop(key, None)
    if checkpoint is not None:
        checkpoint = str(Path(checkpoint).resolve())
        current['initial_checkpoint'] = checkpoint
        trainer['frozen_checkpoint'] = checkpoint
    current['initialization'] = {
        'mode': 'fresh_sft', 'checkpoint': current['initial_checkpoint'],
        'import_previous_rollouts': False, 'import_previous_optimizer': False,
    }
    return current, trainer

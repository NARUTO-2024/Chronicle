"""Independent full-batch channel gradients before installing training hooks.

The diagnostic replica has its own parameters and gradients. It never invokes
DeepSpeed/DDP backward or an optimizer step. Disjoint rank data use global token
denominators and gradients are SUM-reduced; replicated parameters are counted
once. This is deliberately not a save/zero/restore of live ZeRO gradients.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random


def rng_state():
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state().clone(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None: torch.cuda.set_rng_state_all(state['cuda'])


def state_hash(value):
    import numpy as np
    import torch
    h = hashlib.sha256()
    def visit(v):
        h.update(str(type(v)).encode())
        if isinstance(v, torch.Tensor):
            x = v.detach().cpu().contiguous()
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str((v.dtype, v.shape)).encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=repr): visit(k); visit(v[k])
        elif isinstance(v, (list, tuple)):
            for x in v: visit(x)
        else: h.update(repr(v).encode())
    visit(value)
    return h.hexdigest()


def training_state_hash(model, optimizer=None, scheduler=None, scaler=None, counters=None):
    return state_hash({'model': model.state_dict(),
        'gradients': {n: p.grad for n, p in model.named_parameters()},
        'requires_grad': {n: p.requires_grad for n, p in model.named_parameters()},
        'modes': {n: m.training for n, m in model.named_modules()},
        'optimizer': optimizer.state_dict() if optimizer is not None else None,
        'scheduler': scheduler.state_dict() if scheduler is not None else None,
        'scaler': scaler.state_dict() if scaler is not None else None,
        'counters': counters, 'rng': rng_state()})


def diagnose_channels(model, batches, loss_fn, *, device=None, optimizer=None,
                      scheduler=None, scaler=None, counters=None):
    """batches() replays the same local shard; loss_fn returns an unweighted mean.

    Call before wrapping the official model in an engine. A live engine is
    explicitly rejected: its partition/backward hooks must never be cloned.
    Only the replica receives forward/autograd calls.
    """
    import torch
    if hasattr(model, 'optimizer') or hasattr(model, 'module'):
        raise ValueError('Pass the unwrapped pre-engine model to isolated diagnostics')
    saved_rng = rng_state()
    before = training_state_hash(model, optimizer, scheduler, scaler, counters)
    result = {'state_before_sha256': before, 'backend': 'isolated_replica_autograd_sum',
              'official_engine_backward_called': False, 'optimizer_steps': 0}
    try:
        replica = copy.deepcopy(model)
        if device is not None: replica.to(device)
        # The approved call site precedes engine construction. Refuse unknown
        # backward hooks rather than allowing a copied closure to touch a live engine.
        if any(m._backward_hooks or m._backward_pre_hooks for m in replica.modules()):
            raise ValueError('Diagnostic model has backward hooks; require an independent hook-free replica')
        params = [p for p in replica.parameters() if p.requires_grad]
        buffers = {n: b.detach().clone() for n, b in replica.named_buffers()}
        modes = {n: m.training for n, m in replica.named_modules()}
        for channel in ('task', 'local'):
            restore_rng(saved_rng)
            for n, b in replica.named_buffers(): b.copy_(buffers[n])
            for n, m in replica.named_modules(): m.training = modes[n]
            sums = [torch.zeros_like(p, dtype=torch.float32) for p in params]
            microbatches = 0
            for batch in batches():
                loss = loss_fn(replica, batch, channel)
                gradients = torch.autograd.grad(loss, params, allow_unused=True)
                for acc, grad in zip(sums, gradients):
                    if grad is not None: acc.add_(grad.detach().float())
                del gradients, loss
                microbatches += 1
            # Every rank uses the same parameter order, including empty ranks.
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                for acc in sums: torch.distributed.all_reduce(acc, op=torch.distributed.ReduceOp.SUM)
            square = sum((g.double().square().sum() for g in sums),
                         torch.zeros((), device=params[0].device, dtype=torch.float64))
            result[channel + '_grad_norm_diagnostic'] = float(square.sqrt().item())
            result[channel + '_local_microbatches'] = microbatches
            del sums
        result.update(device=str(params[0].device), precision=str(params[0].dtype),
                      model=type(model).__name__, parameters_replicated_counted_once=True)
    finally:
        restore_rng(saved_rng)
        after = training_state_hash(model, optimizer, scheduler, scaler, counters)
        result['state_after_sha256'] = after
        if before != after:
            raise RuntimeError('Diagnostic changed official model/gradient/optimizer/RNG/training state')
    result['state_unchanged'] = True
    return result


def next_update_id(args):
    source = args.optimizer_from or args.resume_from_checkpoint
    if not source: return 1
    source = Path(source)
    marker = source / 'RL_CHECKPOINT_COMPLETE.json'
    if marker.is_file():
        return int(json.loads(marker.read_text())['global_optimizer_step']) + 1
    meta = json.loads((source / 'rl_checkpoint.json').read_text())
    if 'global_optimizer_step' not in meta:
        raise ValueError('Diagnostic cadence requires the restored cumulative optimizer step')
    return int(meta['global_optimizer_step']) + 1


def maybe_diagnose_training(wrapper, dataset, collator, config, args, *, device, world_size, rank):
    import torch
    interval = config.get('diagnostics', {}).get('channel_grad_norm_interval', 10)
    if type(interval) is not int or interval < 1: raise ValueError('Invalid diagnostic interval')
    if args.resume_from_checkpoint:
        restored = json.loads((Path(args.resume_from_checkpoint) / 'trainer_state.json').read_text())
        if restored['global_step'] >= config['train']['max_steps']:
            # A crash after saving the sole update but before its receipt does
            # not create a new update or a second diagnostic for that batch.
            return {'status': 'same_batch_already_updated', 'interval': interval}
    step = next_update_id(args)
    if step % interval:
        return {'status': 'not_due', 'global_optimizer_step': step, 'interval': interval}
    # Initialize the target device BEFORE taking RNG snapshots.
    torch.empty(0, device=device)
    stats = config['objective']['rollout_channel_stats']
    def batches():
        for i in range(rank, len(dataset), world_size):
            yield collator([dataset[i]])
    def move(value):
        if isinstance(value, torch.Tensor): return value.to(device)
        if isinstance(value, list): return [move(v) for v in value]
        if isinstance(value, dict): return {k: move(v) for k, v in value.items()}
        return value
    def loss_fn(replica, batch, channel):
        batch = move(batch)
        # Matches Trainer bf16 autocast; dropout is disabled by the RL wrapper.
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                            enabled=bool(config['train'].get('bf16'))):
            return replica(**batch, _diagnostic_channel=channel).loss
    report = diagnose_channels(wrapper, batches, loss_fn, device=device,
        counters={'next_cumulative_optimizer_update': step, 'dataset_rows': len(dataset)})
    report.update(status='completed', global_optimizer_step=step, interval=interval,
        phase='pre_engine_pre_update_same_policy_snapshot',
        optimizer_source_untouched=args.optimizer_from,
        batch_id=dataset.channel_metadata['batch_id'], rows_sha256=dataset.channel_metadata['rows_sha256'],
        N_task=stats['task_valid_tokens'], N_local=stats['local_valid_tokens'],
        lambda_task_eff=stats['lambda_task_eff'], model_training=wrapper.training,
        task_weighted_grad_norm=stats['lambda_task_eff'] * report['task_grad_norm_diagnostic'],
        local_weighted_grad_norm=.5 * report['local_grad_norm_diagnostic'],
        target_backend_validation='native_model_PPU_DeepSpeed_not_exercised_in_offline_delivery')
    if rank == 0:
        Path(args.output_dir, 'channel_gradient_diagnostic.json').write_text(json.dumps(report, indent=2))
    return report

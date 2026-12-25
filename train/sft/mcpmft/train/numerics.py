"""Abort distributed training on nonfinite losses or ZeRO gradient norms."""
from __future__ import annotations

import json
import os
from pathlib import Path

from transformers import TrainerCallback


def abort_nonfinite(trainer, phase, **details):
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get('RANK', 0))
    record = {
        'phase': phase,
        'rank': rank,
        'completed_optimizer_steps': int(trainer.state.global_step),
        'sample_ids': trainer._last_batch_sample_ids,
        **details,
    }
    output = Path(trainer.args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'numerics-failure-rank-{rank}.json'
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    raise FloatingPointError(
        f'Nonfinite {phase} on rank {rank} after step {trainer.state.global_step}; '
        f'samples={trainer._last_batch_sample_ids}; diagnostic={path}'
    )


def check_finite_losses(trainer, outputs, inputs):
    import torch
    import torch.distributed as dist

    names = ('loss', 'text_loss', 'audio_loss')
    values = [getattr(outputs, name, None) for name in names]
    checks = torch.stack([
        torch.isfinite(value.detach()).all() if value is not None
        else torch.ones((), device=outputs.loss.device, dtype=torch.bool)
        for value in values
    ]).to(dtype=torch.float32)
    if dist.is_initialized():
        # All ranks fail together, before any enters backward collectives.
        dist.all_reduce(checks, op=dist.ReduceOp.MIN)
    if checks.min().item() != 1.0:
        labels = inputs.get('labels')
        abort_nonfinite(
            trainer, 'loss',
            local_losses={name: str(value.detach().float().item()) if value is not None else None
                          for name, value in zip(names, values)},
            globally_finite=dict(zip(names, checks.cpu().tolist())),
            supervised_text_tokens=int((labels[:, 1:] != -100).sum().item()) if labels is not None else None,
            speech_segments=len(inputs.get('speech_segments', [])),
        )


class NumericsGuardCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        import torch

        optimizer = getattr(self.trainer.model_wrapped, 'optimizer', None)
        # ZeRO-1/2 turns nonfinite per-group norms into -1. Catch that sentinel
        # before scaled_global_norm combines six -1 values into a finite sqrt(6).
        original = getattr(optimizer, 'get_grad_norm_direct', None)
        if original is None or getattr(optimizer, '_mcpmft_norm_guard', False):
            return

        def checked_norm(*norm_args, **norm_kwargs):
            norm = original(*norm_args, **norm_kwargs)
            if not bool((torch.isfinite(norm) & (norm >= 0)).all().item()):
                abort_nonfinite(self.trainer, 'gradient', group_norm=str(norm.item()))
            return norm

        optimizer.get_grad_norm_direct = checked_norm
        optimizer._mcpmft_norm_guard = True

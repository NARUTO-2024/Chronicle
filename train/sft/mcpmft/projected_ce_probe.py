"""PPU checks for chunked projection: gradients, ZeRO-2, and 32k peak memory.

Run with torchrun under the same device reservation/environment as training.
Failure aborts the launcher before loading the full training model.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from mcpmft.modeling.omni_forward import _cross_entropy_fp32, _projected_cross_entropy_fp32


def native_comparison(device):
    torch.manual_seed(31)
    head = nn.Linear(128, 1025, bias=False, device=device, dtype=torch.bfloat16)
    other = copy.deepcopy(head)
    hidden = torch.randn(1057, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    ref_hidden = hidden.detach().clone().requires_grad_(True)
    labels = torch.arange(1057, device=device) % 1025
    labels[:128] = -100
    weights = torch.linspace(.2, 1.5, 1057, device=device) * labels.ne(-100)
    weights /= weights.sum()
    expected = F.cross_entropy(other(ref_hidden).float(), labels, reduction='none')
    actual = _projected_cross_entropy_fp32(hidden, head, labels, chunk_size=128)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    (expected * weights).sum().backward()
    (actual * weights).sum().backward()
    for a, b in ((hidden.grad, ref_hidden.grad), (head.weight.grad, other.weight.grad)):
        torch.testing.assert_close(a, b, rtol=.03, atol=.002)
        assert torch.isfinite(a).all()
    return {'loss': float((actual * weights).sum()), 'native_gradients_match': True}


class TinyProjectedModel(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.trunk = nn.Linear(128, 128, bias=False, device=device, dtype=torch.bfloat16)
        self.head = nn.Linear(128, 1025, bias=False, device=device, dtype=torch.bfloat16)
        self.talker = nn.Sequential(nn.Linear(128, 96), nn.GELU(), nn.Linear(96, 17)).to(device=device, dtype=torch.bfloat16)

    def forward(self, hidden, labels, speech=True, projected=True):
        from torch.utils.checkpoint import checkpoint

        features = checkpoint(self.trunk, hidden, use_reentrant=False)
        if projected:
            losses = _projected_cross_entropy_fp32(features, self.head, labels, chunk_size=128)
        else:
            losses = F.cross_entropy(self.head(features).float(), labels, reduction='none')
        text_loss = losses.sum() / labels.ne(-100).sum().clamp_min(1)
        if speech:
            audio_loss = F.cross_entropy(self.talker(features).float(), labels.clamp_min(0) % 17)
        else:
            audio_loss = features.sum() * 0.
            for parameter in self.talker.parameters():
                audio_loss = audio_loss + parameter.reshape(-1)[0] * 0.
        return text_loss + audio_loss


def zero_comparison(device, rank, world, zero_stage):
    import deepspeed

    torch.manual_seed(31)
    model = TinyProjectedModel(device)
    reference = copy.deepcopy(model)
    config = {
        'bf16': {'enabled': True},
        'zero_optimization': {'stage': zero_stage, 'overlap_comm': False, 'contiguous_gradients': True,
                              'reduce_bucket_size': 4096, 'allgather_bucket_size': 4096},
        'train_micro_batch_size_per_gpu': 1, 'gradient_accumulation_steps': 2,
        'train_batch_size': 2 * world, 'gradient_clipping': 1.0,
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-6)
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
    expected_grads = {name: torch.zeros_like(parameter, dtype=torch.float32)
                      for name, parameter in reference.named_parameters()}
    for micro in range(4):
        torch.manual_seed(100 + rank * 10 + micro)
        length = 257 + 137 * rank
        hidden = torch.randn(length, 128, device=device, dtype=torch.bfloat16)
        labels = torch.arange(length, device=device) % 1025
        labels[:128] = -100
        if rank == world - 1 and micro == 0:
            labels.fill_(-100)
        speech = (rank + micro) % 2 == 0
        expected_loss = reference(hidden, labels, speech=speech, projected=False)
        (expected_loss / 2).backward()
        for name, parameter in reference.named_parameters():
            expected_grads[name].add_(parameter.grad.float())
        reference.zero_grad(set_to_none=True)
        loss = engine(hidden, labels, speech=speech)
        assert torch.isfinite(loss)
        engine.backward(loss)
        if micro % 2 == 1:
            from deepspeed.utils import safe_get_full_grad

            for name, parameter in engine.module.named_parameters():
                expected = expected_grads[name]
                torch.distributed.all_reduce(expected)
                expected /= world
                actual = safe_get_full_grad(parameter)
                torch.testing.assert_close(actual.float(), expected, rtol=.03, atol=.002,
                                           msg=lambda msg: f'{name}: {msg}')
                expected.zero_()
        engine.step()
        if micro % 2 == 1:
            reference.load_state_dict(engine.module.state_dict())
    assert engine.global_steps == 2
    for parameter, state in engine.optimizer.optimizer.state.items():
        assert torch.isfinite(parameter).all()
        for name in ('exp_avg', 'exp_avg_sq'):
            assert torch.isfinite(state[name]).all(), name
        assert int(state['step']) == 2
    result = {'zero_stage': zero_stage, 'world_size': world, 'gas': 2,
              'optimizer_steps': engine.global_steps, 'optimizer_states_finite': True,
              'mixed_speech_graphs': True, 'varying_sequence_lengths': True,
              'all_reduced_gradients_match_native_reference': True}
    engine.destroy()
    return result


def memory_comparison(device):
    torch.manual_seed(131)
    head = nn.Linear(4096, 151749, bias=False, device=device, dtype=torch.bfloat16)
    hidden = torch.randn(32768, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.arange(32768, device=device) % 151749
    labels[::5] = -100
    samples = torch.arange(0, head.weight.numel(), head.weight.numel() // 4096, device=device)
    results = {}
    reference = None
    for mode in ('full_logits', 'projected_chunks'):
        head.zero_grad(set_to_none=True)
        hidden.grad = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        if mode == 'full_logits':
            losses = _cross_entropy_fp32(head(hidden), labels, ignore_index=-100, reduction='none')
        else:
            losses = _projected_cross_entropy_fp32(hidden, head, labels)
        loss = losses.sum() / labels.ne(-100).sum()
        loss.backward()
        torch.cuda.synchronize(device)
        results[mode] = {'loss': float(loss),
                         'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                         'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
        assert torch.isfinite(hidden.grad).all() and torch.isfinite(head.weight.grad).all()
        observed = (loss.detach().cpu(), hidden.grad[::257].cpu(), head.weight.grad.reshape(-1)[samples].cpu())
        if reference is None:
            reference = observed
        else:
            torch.testing.assert_close(observed[0], reference[0], rtol=2e-4, atol=2e-4)
            for actual, expected in zip(observed[1:], reference[1:]):
                torch.testing.assert_close(actual, expected, rtol=.04, atol=.002)
        del loss, losses
        print(f'[preflight] {mode}: {results[mode]}', flush=True)
    ratio = results['projected_chunks']['peak_allocated_bytes'] / results['full_logits']['peak_allocated_bytes']
    assert ratio < .75, f'Expected substantial memory reduction, got ratio={ratio}'
    results['peak_allocated_ratio'] = ratio
    results['dimensions'] = [32768, 4096, 151749]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--zero-stage', type=int, choices=[1, 2], default=2)
    parser.add_argument('--skip-memory', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    torch.distributed.init_process_group('nccl')
    native = native_comparison(device)
    zero = zero_comparison(device, rank, world, args.zero_stage)
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    memory = memory_comparison(device) if rank == 0 and not args.skip_memory else None
    torch.distributed.barrier()
    checks = [None] * world
    torch.distributed.all_gather_object(checks, {'rank': rank, 'native': native, 'distributed': zero})
    if rank == 0:
        report = {'passed': True, 'checks': checks, 'memory': memory,
                  'torch': torch.__version__, 'torch_path': torch.__file__,
                  'checked_at_utc': datetime.now(timezone.utc).isoformat()}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2), flush=True)
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()

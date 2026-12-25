"""Small two-node BF16/SDPA/ZeRO-2 check before the authorized training run."""
import json
import os

import deepspeed
import torch
from torch import nn
from torch.nn import functional as F


class AttentionProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(128, 128)

    def forward(self, value):
        q = self.projection(value).reshape(1, 32, 4, 32).transpose(1, 2)
        mask = torch.ones(32, 32, device=q.device, dtype=torch.bool).tril()[None, None]
        result = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
        return result.float().square().mean()


def main():
    torch.set_num_threads(2)
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend='nccl')
    torch.manual_seed(42)
    model = AttentionProbe().to(device='cuda', dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config={
        'train_micro_batch_size_per_gpu': 1, 'gradient_accumulation_steps': 2,
        'bf16': {'enabled': True}, 'zero_optimization': {'stage': 2},
        'zero_allow_untested_optimizer': True, 'gradient_clipping': 1.0,
    })
    before = model.projection.weight.detach().float().sum().item()
    for _ in range(2):
        value = torch.randn(1, 32, 128, device='cuda', dtype=torch.bfloat16)
        loss = engine(value)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite BF16 attention loss')
        engine.backward(loss)
        engine.step()
    value = torch.ones(1, device='cuda')
    torch.distributed.all_reduce(value)
    assert value.item() == 8, value
    print(json.dumps({'rank': torch.distributed.get_rank(), 'status':'passed',
        'loss': loss.item(), 'world_size': torch.distributed.get_world_size(),
        'torch':torch.__version__, 'deepspeed':deepspeed.__version__,
        'weight_sum_before': before, 'weight_sum_after':model.projection.weight.float().sum().item()}), flush=True)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()

"""Resume iterable manifests without recomputing discarded audio features."""
from __future__ import annotations


def reanchor_extended_schedule(scheduler, optimizer, global_step):
    """Keep Adam state and schedule position; apply the newly extended horizon.

    Loading a finished run restores zero optimizer LR. Recompute its current
    value before the first continuation update, rather than wasting that update.
    Only a LambdaLR-style linear schedule is supported by this opt-in path.
    """
    if not hasattr(scheduler, 'lr_lambdas') or scheduler.last_epoch != global_step:
        raise ValueError('Extended continuation requires LambdaLR at the saved global step; '
                         f'got {type(scheduler).__name__}, last_epoch='
                         f'{getattr(scheduler, "last_epoch", None)}, expected={global_step}')
    rates = [base * function(global_step)
             for base, function in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
    if len(rates) != len(optimizer.param_groups) or not all(rate > 0 for rate in rates):
        raise ValueError('Invalid extended learning rates')
    for group, rate in zip(optimizer.param_groups, rates):
        group['lr'] = rate
    scheduler._last_lr = rates
    return rates


def migration_rng_seed(checkpoint, world_size: int, rank: int):
    """A world-size change has no exact mapping of distributed RNG streams."""
    import json
    from pathlib import Path

    if not checkpoint:
        return None
    path = Path(checkpoint) / 'world_size_migration.json'
    if not path.is_file():
        return None
    migration = json.loads(path.read_text())
    if world_size != migration['target_world_size']:
        raise ValueError('Checkpoint migration target differs from training world size')
    if not 0 <= rank < world_size:
        raise ValueError('Invalid rank for migrated checkpoint')
    return int(migration['seed_base']) + rank


class _SkipCollation:
    def __init__(self, collator, batches: int):
        self.collator = collator
        self.remaining = batches

    def __call__(self, samples):
        if self.remaining:
            self.remaining -= 1
            # Accelerate discards these batches before yielding to Trainer.
            return {}
        return self.collator(samples)


def skip_resume_batches(dataloader, num_batches: int, *, skip_impl):
    from accelerate.data_loader import DataLoaderShard
    from mcpmft.data.dataset import ManifestDataset
    from mcpmft.data.step_bucket import StepBucketManifestDataset

    epoch = getattr(dataloader, "iteration", None)
    skipped = skip_impl(dataloader, num_batches)
    # Accelerate reconstructs DataLoaderShard with iteration=0. Restore the
    # selected epoch before __iter__ forwards it to the shuffled manifest.
    if epoch is not None and hasattr(skipped, "set_epoch"):
        skipped.set_epoch(epoch)

    dataset = dataloader.dataset
    while not isinstance(dataset, (ManifestDataset, StepBucketManifestDataset)) and hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    if (
        num_batches > 0
        and isinstance(dataset, (ManifestDataset, StepBucketManifestDataset))
        and isinstance(skipped, DataLoaderShard)
        and skipped.num_workers == 0
        and skipped.skip_batches == num_batches
    ):
        # Keep Accelerate's exact rank sharding, batch count and lookahead.
        # Only bypass expensive feature extraction for batches it discards.
        # A shared counter is valid only with the synchronous data loader.
        skipped.base_dataloader.collate_fn = _SkipCollation(
            skipped.collate_fn, num_batches
        )
        print(
            f"[resume] epoch={epoch} skip_microbatches={num_batches}; "
            "discarded batches bypass audio collation",
            flush=True,
        )
    return skipped

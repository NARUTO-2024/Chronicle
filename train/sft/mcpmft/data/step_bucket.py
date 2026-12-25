"""Homogeneous-bucket-per-step distributed sampling for unified SFT."""
from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Iterable, Sequence

from mcpmft.data.dataset import (
    ManifestDataset,
    _iter_shuffled_jsonl_blocks,
    _stable_source_seed,
)
from mcpmft.data.fixed_rank import MIXED_MODES, TURN_DEFAULTS
from mcpmft.utils.io import read_jsonl


def step_bucket_turn_options(config) -> dict:
    overrides = config.data.step_bucket_turn_overrides
    allowed = set(TURN_DEFAULTS) | {"max_seq_length"}
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unknown step-bucket turn override(s): {sorted(unknown)}")
    options = {**TURN_DEFAULTS, "max_seq_length": config.data.max_seq_length, **overrides}
    required = {key: value for key, value in TURN_DEFAULTS.items() if key != "truncate_in_model"}
    invalid = {key: options[key] for key, value in required.items() if options[key] != value}
    if invalid:
        raise ValueError(f"Step-bucket turn serialization contract mismatch: {invalid}")
    if options["max_seq_length"] <= 0 or not isinstance(options["truncate_in_model"], bool):
        raise ValueError(
            "Step-bucket turn max_seq_length must be positive and truncate_in_model must be boolean"
        )
    return options


def resolve_step_bucket_total_steps(config) -> int:
    quantum = (
        int(config.data.step_bucket_world_size)
        * int(config.train.per_device_train_batch_size)
        * int(config.train.gradient_accumulation_steps)
    )
    if quantum <= 0:
        raise ValueError(f"Invalid step_bucket quantum: {quantum}")
    if int(config.data.step_bucket_total_steps) > 0:
        return int(config.data.step_bucket_total_steps)
    if int(config.train.max_steps) > 0:
        return int(config.train.max_steps)
    if config.data.manifest_row_counts:
        total_rows = sum(int(c) for c in config.data.manifest_row_counts)
    else:
        total_rows = sum(sum(1 for _ in read_jsonl(Path(p))) for p in config.data.manifest_paths)
    if total_rows <= 0:
        raise ValueError("Step-bucket manifests have no rows")
    return math.ceil(total_rows / quantum)


def validate_step_bucket_config(config) -> None:
    if not config.data.step_bucket_sampling:
        if config.data.step_bucket_turn_overrides:
            raise ValueError("step_bucket_turn_overrides requires step_bucket_sampling=true")
        return
    if config.data.mixed_fixed_rank:
        raise ValueError("step_bucket_sampling and mixed_fixed_rank are mutually exclusive")

    names = list(config.data.step_bucket_names)
    paradigms = list(config.data.step_bucket_paradigms)
    weights = [float(w) for w in config.data.step_bucket_weights]
    paths = list(config.data.manifest_paths)

    checks = {
        "path.paradigm=frontbrain": config.path.paradigm == "frontbrain",
        "train.mode=thinker": config.train.mode == "thinker",
        "dataloader_num_workers=0": config.train.dataloader_num_workers == 0,
        "data.shuffle=false": config.data.shuffle is False,
        "max_audio_seconds=null": config.data.max_audio_seconds is None,
        "no global forward truncation": config.data.truncate_in_model is False,
        "step_bucket_world_size>0": int(config.data.step_bucket_world_size) > 0,
        "at least 2 buckets": len(paths) >= 2,
        "bucket names match manifests": len(names) == len(paths) and len(set(names)) == len(names),
        "bucket paradigms match manifests": (
            len(paradigms) == len(paths) and all(p in MIXED_MODES for p in paradigms)
        ),
        "bucket weights positive finite": (
            len(weights) == len(paths)
            and all(math.isfinite(w) and w > 0.0 for w in weights)
        ),
    }
    if "WORLD_SIZE" in os.environ:
        checks["WORLD_SIZE matches step_bucket_world_size"] = (
            int(os.environ["WORLD_SIZE"]) == int(config.data.step_bucket_world_size)
        )
    invalid = [key for key, ok in checks.items() if not ok]
    if invalid:
        raise ValueError(f"Step-bucket training contract mismatch: {invalid}")
    step_bucket_turn_options(config)
    total_steps = resolve_step_bucket_total_steps(config)
    if total_steps <= 0:
        raise ValueError(f"Resolved step_bucket total_steps must be positive, got {total_steps}")


def build_step_bucket_schedule(
    bucket_names: Sequence[str],
    bucket_weights: Sequence[float],
    total_steps: int,
    *,
    seed: int,
    epoch: int = 0,
) -> list[str]:
    """Deterministically sample one bucket per optimizer step according to weights."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if len(bucket_names) != len(bucket_weights) or not bucket_names:
        raise ValueError("bucket_names and bucket_weights must be non-empty and equal length")
    if any(not math.isfinite(float(w)) or float(w) <= 0.0 for w in bucket_weights):
        raise ValueError(f"bucket_weights must be positive finite numbers: {bucket_weights!r}")
    mixed_seed = (int(seed) + int(epoch) * 0x9E3779B97F4A7C15 + 0x517CC1B727220A95) & ((1 << 64) - 1)
    rng = random.Random(mixed_seed)
    return rng.choices(list(bucket_names), weights=[float(w) for w in bucket_weights], k=int(total_steps))


class StepBucketManifestDataset(ManifestDataset):
    """Emit homogeneous optimizer-step blocks where all ranks train on the same bucket."""

    def __init__(
        self,
        manifest_paths: Sequence[str | Path],
        *,
        bucket_names: Sequence[str],
        bucket_paradigms: Sequence[str],
        bucket_weights: Sequence[float],
        world_size: int = 8,
        per_device_batch_size: int = 1,
        accumulation_steps: int = 2,
        total_steps: int,
        shuffle_within_bucket: bool = True,
        **kwargs,
    ) -> None:
        kwargs["shuffle"] = False
        kwargs["mix_strategy"] = "concat"
        kwargs["mix_weights"] = None
        super().__init__(manifest_paths, **kwargs)
        if self.shard_by_rank or self.max_audio_seconds is not None:
            raise ValueError(
                "StepBucketManifestDataset requires shard_by_rank=False and max_audio_seconds=None"
            )
        if len(bucket_names) != len(self.manifest_paths):
            raise ValueError("bucket_names length must match manifest_paths")
        if len(bucket_paradigms) != len(self.manifest_paths):
            raise ValueError("bucket_paradigms length must match manifest_paths")
        if len(bucket_weights) != len(self.manifest_paths):
            raise ValueError("bucket_weights length must match manifest_paths")
        if any(p not in MIXED_MODES for p in bucket_paradigms):
            raise ValueError(f"Invalid bucket_paradigms: {bucket_paradigms!r}")
        self.bucket_names = tuple(bucket_names)
        self.bucket_paradigms = tuple(bucket_paradigms)
        self.bucket_weights = tuple(float(w) for w in bucket_weights)
        self.world_size = int(world_size)
        self.per_device_batch_size = int(per_device_batch_size)
        self.accumulation_steps = int(accumulation_steps)
        self.step_quantum = self.world_size * self.per_device_batch_size * self.accumulation_steps
        self.total_steps = int(total_steps)
        self.shuffle_within_bucket = bool(shuffle_within_bucket)
        if self.step_quantum <= 0 or self.total_steps <= 0:
            raise ValueError(
                f"step_quantum ({self.step_quantum}) and total_steps ({self.total_steps}) must be positive"
            )
        self._name_to_idx = {name: idx for idx, name in enumerate(self.bucket_names)}

    def __len__(self) -> int:
        return self.total_steps * self.step_quantum

    def get_step_schedule(self, epoch: int | None = None) -> list[str]:
        ep = self.epoch if epoch is None else int(epoch)
        return build_step_bucket_schedule(
            self.bucket_names,
            self.bucket_weights,
            self.total_steps,
            seed=self.seed,
            epoch=ep,
        )

    def _iter_bucket_forever(self, bucket_index: int, path: Path) -> Iterable[dict]:
        cycle = 0
        while True:
            emitted_in_cycle = 0
            if self.shuffle_within_bucket:
                cycle_seed = _stable_source_seed(
                    self.seed,
                    self.epoch * 100003 + cycle,
                    bucket_index,
                    path,
                )
                rows = _iter_shuffled_jsonl_blocks(
                    path,
                    seed=cycle_seed,
                    block_bytes=self.shuffle_block_bytes,
                )
            else:
                rows = read_jsonl(path)
            for row in rows:
                emitted_in_cycle += 1
                yield row
            if emitted_in_cycle == 0:
                raise ValueError(f"Step-bucket manifest is empty: {path}")
            cycle += 1

    def _iter_raw_rows(self) -> Iterable[dict]:
        schedule = self.get_step_schedule(self.epoch)
        iterators = [
            iter(self._iter_bucket_forever(idx, path))
            for idx, path in enumerate(self.manifest_paths)
        ]
        for step_index, bucket_name in enumerate(schedule):
            bucket_index = self._name_to_idx[bucket_name]
            expected_paradigm = self.bucket_paradigms[bucket_index]
            bucket_iter = iterators[bucket_index]
            for slot in range(self.step_quantum):
                row = next(bucket_iter)
                meta = row.get("meta")
                if not isinstance(meta, dict):
                    meta = {}
                    row["meta"] = meta
                mode = meta.get("training_paradigm")
                if mode != expected_paradigm:
                    raise ValueError(
                        f"Step {step_index} bucket {bucket_name!r} slot {slot} "
                        f"({row.get('id')!r}) expects training_paradigm={expected_paradigm!r}, got {mode!r}"
                    )
                meta["step_bucket"] = bucket_name
                meta["step_bucket_id"] = bucket_index
                meta["step_schedule_index"] = step_index
                yield row

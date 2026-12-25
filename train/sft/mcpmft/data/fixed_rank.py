"""Fixed-rank turn/frontbrain routing without a second distributed shard."""
from __future__ import annotations

import math
import os

from mcpmft.data.dataset import ManifestDataset


FIXED_RANK_MODES = ("turn", "turn") + ("frontbrain",) * 6
MIXED_MODES = ("turn", "frontbrain")
TURN_DEFAULTS = {
    "turn_boundary_protocol": "single_assistant_per_input_v1",
    "sliding_window_training": "off",
    "kv_delete_mask": False,
    "strict_no_truncation": True,
    "truncate_in_model": True,
    "include_duplex_system_prompt": False,
    "idle_gap_augmentation": False,
    "frontbrain_tool_protocol": "none",
}


def mixed_turn_options(config):
    overrides = config.data.mixed_turn_overrides
    allowed = set(TURN_DEFAULTS) | {"max_seq_length"}
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unknown mixed turn override(s): {sorted(unknown)}")
    options = {**TURN_DEFAULTS, "max_seq_length": config.data.max_seq_length, **overrides}
    # A turn slot is a complete native trajectory, never a duplex window.
    required = {key: value for key, value in TURN_DEFAULTS.items() if key != "truncate_in_model"}
    invalid = {key: options[key] for key, value in required.items() if options[key] != value}
    if invalid:
        raise ValueError(f"Mixed turn serialization contract mismatch: {invalid}")
    if options["max_seq_length"] <= 0 or not isinstance(options["truncate_in_model"], bool):
        raise ValueError("Mixed turn max_seq_length must be positive and truncate_in_model must be boolean")
    return options


def validate_mixed_fixed_rank_config(config):
    if not config.data.mixed_fixed_rank:
        if config.data.mixed_turn_overrides:
            raise ValueError("mixed_turn_overrides requires mixed_fixed_rank=true")
        return
    checks = {
        "path.paradigm=frontbrain": config.path.paradigm == "frontbrain",
        "train.mode=thinker": config.train.mode == "thinker",
        "per_device_train_batch_size=1": config.train.per_device_train_batch_size == 1,
        "gradient_accumulation_steps=2": config.train.gradient_accumulation_steps == 2,
        "dataloader_num_workers=0": config.train.dataloader_num_workers == 0,
        "shuffle=false": config.data.shuffle is False,
        "exactly one ordered manifest": len(config.data.manifest_paths) == 1,
        "manifest_mix_strategy=concat": config.data.manifest_mix_strategy == "concat",
        "no manifest mix weights": not config.data.manifest_mix_weights,
        "max_audio_seconds=null": config.data.max_audio_seconds is None,
        "fixed [turn,turn,frontbrain*6] rank slots": tuple(config.data.mixed_rank_modes) == FIXED_RANK_MODES,
        "no global forward truncation": config.data.truncate_in_model is False,
        "control_loss_weight=1.5": config.train.control_loss_weight == 1.5,
    }
    if "WORLD_SIZE" in os.environ:
        checks["WORLD_SIZE=8"] = int(os.environ["WORLD_SIZE"]) == len(FIXED_RANK_MODES)
    invalid = [key for key, valid in checks.items() if not valid]
    if invalid:
        raise ValueError(f"Mixed fixed-rank training contract mismatch: {invalid}")
    weights = config.data.mixed_loss_weights
    if (set(weights) != set(MIXED_MODES)
            or any(not math.isfinite(float(value)) or value <= 0 for value in weights.values())
            or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12)):
        raise ValueError("mixed_loss_weights must have positive turn/frontbrain coefficients summing to one")
    mixed_turn_options(config)


def check_rank_mode(mode, rank_modes):
    """Check actual distributed identity, including torchrun before init."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if world_size != len(rank_modes):
        raise ValueError(f"Mixed fixed-rank training needs world_size={len(rank_modes)}, got {world_size}")
    expected = rank_modes[rank]
    if mode != expected:
        raise ValueError(f"Rank {rank} expected {expected!r}, got {mode!r}; check manifest order and sharding")


class FixedRankManifestDataset(ManifestDataset):
    """Validate the global stream while Accelerate selects one slot per rank."""

    def __init__(self, *args, rank_modes=FIXED_RANK_MODES, accumulation_steps=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.rank_modes = tuple(rank_modes)
        if self.shard_by_rank or self.shuffle or self.max_audio_seconds is not None:
            raise ValueError("Fixed-rank manifest requires no internal rank sharding, shuffle, or duration filtering")
        count = len(self)
        quantum = len(self.rank_modes) * accumulation_steps
        if count <= 0 or count % quantum:
            raise ValueError(f"Fixed-rank manifest row count {count} must be a positive multiple of {quantum}")

    def _iter_raw_rows(self):
        count = 0
        for index, row in enumerate(super()._iter_raw_rows()):
            expected = self.rank_modes[index % len(self.rank_modes)]
            mode = row.get("meta", {}).get("training_paradigm")
            if mode != expected:
                raise ValueError(f"Global manifest row {index} ({row.get('id')!r}) expects {expected!r}, got {mode!r}")
            count += 1
            yield row
        if count != len(self):
            raise ValueError(f"Fixed-rank manifest count mismatch: emitted {count}, declared {len(self)}")

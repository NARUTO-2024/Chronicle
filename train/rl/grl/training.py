"""Explicit-token-advantage RL on the same MiniCPM SFT Trainer/audio frontend.

Importing this module does not import torch, Ray, or any accelerator runtime.
One invocation updates a fixed on-policy rollout batch; the controller must
collect the next batch from the newly published checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any
from .channels import VERSION as CHANNEL_VERSION, FIELDS as CHANNEL_FIELDS, union_mask, actual_counts, task_coefficient


ROOT = Path(__file__).resolve().parents[1]
from .predicate_curriculum import LOSS as PREDICATE_LOSS
from .predicate_loss import CHANNELS as PRED_CHANNELS, FIELDS as PRED_FIELDS

DEFAULT_CONFIG = ROOT / "configs/train_16ppu.json"


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text())
    if config.get('objective', {}).get('mode') == CHANNEL_VERSION:
        objective = config['objective']
        if not objective.get('one_update_per_rollout_batch'):
            raise ValueError('Two channels require one_update_per_rollout_batch')
        task_coefficient(0, objective.get('G_min', 3))
        if objective.get('task_weight', .5) != .5 or objective.get('local_weight', .5) != .5:
            raise ValueError('This protocol fixes channel base weights at 0.5')
        if objective.get('reference_kl_beta', 0) != 0:
            raise ValueError('Two-channel protocol has no extra KL reward')
    if (config["train"].get("gradient_accumulation_steps", 1) != 1
            and not config.get('objective', {}).get('one_update_per_rollout_batch')):
        raise ValueError("Exact global-token normalization currently requires gradient_accumulation_steps=1")
    retention = config.get("checkpointing", {})
    if retention.get('retention_mode', 'bounded') not in {'bounded', 'retain_all', 'periodic_and_current'}:
        raise ValueError('Unknown checkpoint retention mode')
    if retention.get('retention_mode') == 'retain_all' and config['train'].get('save_total_limit') is not None:
        raise ValueError('retain_all forbids trainer checkpoint rotation')
    if config["train"].get("save_total_limit") is not None:
        if not retention.get("enabled") or not retention.get("delete_old_rl_checkpoints_authorized"):
            raise ValueError("Checkpoint deletion requires explicit run-scoped user authorization")
        if config["train"]["save_total_limit"] != retention.get("keep_latest"):
            raise ValueError("save_total_limit must equal the authorized global checkpoint retention limit")
    if retention.get("enabled"):
        checkpoint_root(config)
    sampling = config["sampling"]
    top_p = sampling.get("top_p", 1.0)
    if (sampling.get("temperature", 1.0) <= 0 or not (0.0 < float(top_p) <= 1.0)
            or sampling.get("top_k", 0) != 0 or sampling.get("repetition_penalty", 1.0) != 1.0):
        raise ValueError("Training logprobs support temperature + top_p nucleus sampling without penalties only")
    if not 0 < config["objective"]["clip_epsilon"] < 1:
        raise ValueError("clip_epsilon must lie in (0,1)")
    dual_clip_c = config["objective"].get("dual_clip_c")
    if dual_clip_c is not None:
        if not math.isfinite(float(dual_clip_c)) or float(dual_clip_c) <= 1.0 + float(config["objective"]["clip_epsilon"]):
            raise ValueError("objective.dual_clip_c must be finite and greater than 1 + clip_epsilon")
    max_grad_norm = config["train"].get("max_grad_norm")
    if max_grad_norm is None or not math.isfinite(float(max_grad_norm)) or float(max_grad_norm) <= 0:
        raise ValueError("RL training requires positive finite train.max_grad_norm gradient clipping")
    ds_clip = config.get("deepspeed", {}).get("gradient_clipping")
    if ds_clip is not None and ds_clip != "auto":
        if not math.isfinite(float(ds_clip)) or not math.isclose(float(ds_clip), float(max_grad_norm), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("deepspeed.gradient_clipping must be 'auto' or equal to train.max_grad_norm")
    if config["objective"]["reference_kl_beta"] < 0:
        raise ValueError("reference_kl_beta cannot be negative")
    required_freeze = {"tune_vision": False, "tune_resampler": False, "tune_audio_encoder": False,
                       "tune_audio_proj": True, "tune_llm": True, "tune_tts_proj": False,
                       "tune_tts_decoder": False}
    if config["freeze"] != required_freeze:
        raise ValueError("This approved run may train only LLM + audio projection; Talker/encoders remain frozen")
    return config


def checkpoint_root(config):
    """Resolve the exact user-authorized RL-only checkpoint deletion scope."""
    policy = config["checkpointing"]
    run_root = Path(policy["run_root"]).resolve()
    root = Path(policy["root"]).resolve()
    if not run_root.is_relative_to((ROOT / "runs").resolve()) or root != run_root / "checkpoints":
        raise ValueError("Managed checkpoint scope must be THIS RL project's runs/<run>/checkpoints")
    if (not policy.get("run_id") or run_root.name != policy["run_id"]
            or int(policy["keep_latest"]) < 1 or int(policy["save_every_global_steps"]) < 1):
        raise ValueError("Checkpoint run identity, save cadence and retention count must be explicit")
    frozen = Path(config["frozen_checkpoint"]).resolve()
    if frozen == root or frozen.is_relative_to(root):
        raise ValueError("Frozen SFT checkpoint cannot be inside the RL retention scope")
    return root


def _checkpoint_event(root, event):
    from .io import append
    append(root / "checkpoint_events.jsonl", {"time": time.time(), **event})


def _complete_checkpoints(config):
    root = checkpoint_root(config)
    result = []
    if not root.exists():
        return result
    for path in root.iterdir():
        if path.is_symlink() or not path.is_dir() or not re.fullmatch(r"(?:checkpoint|continuation)-[0-9]+", path.name):
            continue
        marker = path / "RL_CHECKPOINT_COMPLETE.json"
        if not marker.is_file():
            continue
        metadata = json.loads(marker.read_text())
        if metadata.get("run_id") != config["checkpointing"]["run_id"]:
            continue
        step = int(path.name.split("-")[-1])
        if metadata.get("global_optimizer_step") != step:
            raise ValueError(f"Managed checkpoint identity disagrees with its directory: {path}")
        result.append((step, path, metadata))
    return sorted(result, key=lambda item: item[0])


def prune_checkpoints(config, protected_paths=()):
    """Delete only old COMPLETE checkpoints in this explicitly authorized run.

    The configured limit counts periodic snapshots and the rolling continuation
    together. Always preserve the latest state and active initialization/resume
    sources, then fill remaining slots with the newest periodic snapshots.
    Unknown directories, symlinks, incomplete saves, other runs, and SFT remain.
    """
    policy = config.get("checkpointing", {})
    if not policy.get("enabled"):
        return []
    if policy.get('retention_mode') == 'retain_all':
        checkpoint_root(config)
        return []
    if not policy.get("delete_old_rl_checkpoints_authorized"):
        raise ValueError("Old RL checkpoint deletion has not been authorized")
    root = checkpoint_root(config)
    items = _complete_checkpoints(config)
    managed = {path for _, path, _ in items}
    protected = {Path(path).resolve() for path in protected_paths if path} & managed
    keep = set(protected)
    if items:
        keep.add(items[-1][1])  # Never discard the newly published on-policy state.
    periodic = [item for item in items if item[1].name.startswith('checkpoint-')]
    limit = (len(items) if policy.get('retention_mode') == 'periodic_and_current'
             else int(policy["keep_latest"]))
    if len(keep) > limit:
        raise ValueError("Active RL checkpoint states exceed the total retention limit; refusing to delete them")
    for _, path, _ in reversed(periodic):
        if len(keep) >= limit:
            break
        keep.add(path)
    removed = []
    for step, path, marker in items:
        if path in keep:
            continue
        # Recheck immediately before the destructive operation. Never follow a
        # replaced directory symlink or touch a path outside this exact scope.
        if path.is_symlink() or path.parent.resolve() != root or path.resolve() != path:
            raise ValueError(f"Checkpoint changed during retention validation: {path}")
        _checkpoint_event(root, {"action": "delete_authorized_old_rl_checkpoint", "path": str(path),
                                  "global_optimizer_step": step, "run_id": policy["run_id"],
                                  "authorization": policy.get("authorization", "user requested latest checkpoints only")})
        shutil.rmtree(path)
        removed.append(str(path))
    return removed


def validate_complete_checkpoint(path, *, world_size):
    """Require model, scheduler, every optimizer shard, every rank RNG and cursor."""
    path = Path(path)
    for name in ("config.json", "tokenizer_config.json", "trainer_state.json", "scheduler.pt",
                 "rl_checkpoint.json", "latest"):
        if not (path / name).is_file() or not (path / name).stat().st_size:
            raise ValueError(f"Incomplete checkpoint file: {path / name}")
    index = path / "model.safetensors.index.json"
    if index.exists():
        weights = set(json.loads(index.read_text())["weight_map"].values())
    else:
        weights = {p.name for p in path.glob("*.safetensors")} | {p.name for p in path.glob("pytorch_model*.bin")}
    if not weights or any(not (path / name).is_file() or not (path / name).stat().st_size for name in weights):
        raise ValueError(f"Incomplete model weight shards: {path}")
    tag = (path / "latest").read_text().strip()
    if not re.fullmatch(r"global_step[0-9]+", tag):
        raise ValueError(f"Unexpected DeepSpeed tag: {tag!r}")
    state_root = path / tag
    ranks = set()
    for state in state_root.glob("*optim_states.pt"):
        match = re.search(r"zero_pp_rank_([0-9]+)_mp_rank_", state.name)
        if match and state.stat().st_size:
            ranks.add(int(match.group(1)))
    if ranks != set(range(world_size)):
        raise ValueError(f"Incomplete optimizer rank shards: {sorted(ranks)}/{world_size}")
    if not any(state_root.glob("*model_states.pt")):
        raise ValueError("DeepSpeed model/counter state is missing")
    rng = [path / f"rng_state_{rank}.pth" for rank in range(world_size)]
    if world_size == 1 and (path / "rng_state.pth").is_file():
        rng = [path / "rng_state.pth"]
    if any(not file.is_file() or not file.stat().st_size for file in rng):
        raise ValueError("Some distributed RNG state files are missing")
    return {"weight_shards": sorted(weights), "optimizer_ranks": sorted(ranks), "deepspeed_tag": tag,
            "rng_files": [file.name for file in rng]}


def checkpoint_destination(config, global_step):
    policy = config['checkpointing']
    name = 'checkpoint'
    if policy.get('periodic_snapshots_only') and int(global_step) % int(policy['save_every_global_steps']):
        name = 'continuation'
    return checkpoint_root(config) / f'{name}-{int(global_step)}'


def publish_checkpoint(config, source, *, global_step, local_step, source_update_dir,
                       rows_sha256, policy_version, world_size, protected_paths=()):
    root = checkpoint_root(config)
    source = Path(source).resolve()
    if source != Path(source_update_dir).resolve() / f"checkpoint-{int(local_step)}":
        raise ValueError("Publication source must be this update's newly saved local-step checkpoint")
    destination = checkpoint_destination(config, global_step)
    if int(global_step) < 1:
        raise ValueError("RL publication starts after the first RL optimizer update, independent of SFT steps")
    root.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        marker = json.loads((destination / "RL_CHECKPOINT_COMPLETE.json").read_text())
        if (marker["source_update_dir"] != str(Path(source_update_dir).resolve()) or
                marker["local_trainer_step"] != int(local_step) or marker["rows_sha256"] != rows_sha256):
            raise FileExistsError(f"Global checkpoint step already belongs to another update: {destination}")
        return str(destination)
    completeness = validate_complete_checkpoint(source, world_size=world_size)
    if completeness["deepspeed_tag"] != f"global_step{int(global_step)}":
        raise ValueError("DeepSpeed checkpoint counter differs from global publication step")
    marker = {"run_id": config["checkpointing"]["run_id"], "global_optimizer_step": int(global_step),
              "local_trainer_step": int(local_step), "source_update_dir": str(Path(source_update_dir).resolve()),
              "rows_sha256": rows_sha256, "policy_version": policy_version,
              "frozen_checkpoint": config["frozen_checkpoint"], "world_size": int(world_size),
              "complete_at": time.time(), **completeness}
    from .io import write_new
    write_new(source / "RL_CHECKPOINT_COMPLETE.json", marker)
    metadata_path = source / "rl_checkpoint.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update(global_optimizer_step=int(global_step), local_trainer_step=int(local_step),
                    source_update_dir=marker["source_update_dir"], checkpoint_run_id=marker["run_id"])
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    # Same filesystem rename publishes the complete directory without copying
    # hundreds of GB, and leaves no duplicate checkpoint in each update folder.
    source.rename(destination)
    _checkpoint_event(root, {"action": "publish_complete_checkpoint", "path": str(destination), **marker})
    prune_checkpoints(config, protected_paths=protected_paths)
    return str(destination)


def find_resume_checkpoint(config, output_dir, rows_sha256=None, policy_version=None):
    if not config.get("checkpointing", {}).get("enabled"):
        return None
    output = str(Path(output_dir).resolve())
    candidates = [str(path) for _, path, marker in _complete_checkpoints(config)
                  if marker["source_update_dir"] == output
                  and (rows_sha256 is None or marker["rows_sha256"] == rows_sha256)
                  and (policy_version is None or marker["policy_version"] == policy_version)]
    return candidates[-1] if candidates else None


def should_save_global_step(global_step, every):
    return int(global_step) > 0 and int(global_step) % int(every) == 0


def add_framework_path(config):
    path = str(Path(config["framework_root"]).resolve())
    if path not in sys.path:
        sys.path.insert(0, path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def disable_policy_dropout(model):
    """Match train-mode policy probabilities to dropout-free online sampling."""
    import torch
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()
        if hasattr(module, "attention_dropout"):
            module.attention_dropout = 0.0
    llm = getattr(model, "llm", None)
    if llm is not None and hasattr(llm, "config"):
        llm.config.attention_dropout = 0.0


def clipped_token_objective(current_logprobs, old_logprobs, advantages, loss_mask,
                            *, clip_epsilon=0.2, dual_clip_c=3.0, reference_logprobs=None,
                            reference_kl_beta=0.0):
    """Return local SUM and valid count, never recompute/normalize advantages.

    Caller normalizes once across distributed ranks. Mask before exponentiation
    so invalid padding values (even NaN) cannot contaminate the gradient.
    Applies PPO ratio clipping plus optional Dual-Clip PPO on negative advantages
    (Ye et al., 2020) so vLLM/HF logprob outliers cannot produce unbounded gradients.
    """
    import torch

    if current_logprobs.shape != old_logprobs.shape or current_logprobs.shape != advantages.shape:
        raise ValueError("Logprobs and explicit advantages must have the same shape")
    if loss_mask.shape != advantages.shape:
        raise ValueError("loss_mask shape differs from advantages")
    if dual_clip_c is not None and float(dual_clip_c) <= 1.0 + float(clip_epsilon):
        raise ValueError("dual_clip_c must exceed 1 + clip_epsilon")
    valid = loss_mask.bool() & (advantages != 0)
    current = current_logprobs[valid].float()
    old = old_logprobs[valid].float().detach()
    advantage = advantages[valid].float().detach()
    if not (torch.isfinite(current).all() and torch.isfinite(old).all() and torch.isfinite(advantage).all()):
        raise ValueError("Non-finite active policy logprob/advantage")
    log_ratio = (current - old).clamp(-20.0, 20.0) if dual_clip_c is not None else (current - old)
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantage
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage
    surrogate = torch.minimum(unclipped, clipped)
    if dual_clip_c is not None:
        dual_floor = float(dual_clip_c) * advantage
        dual_clipped = (advantage < 0) & (surrogate < dual_floor)
        surrogate = torch.where(advantage < 0, torch.maximum(surrogate, dual_floor), surrogate)
    else:
        dual_clipped = torch.zeros_like(current, dtype=torch.bool)
    token_loss = -surrogate
    kl_sum = current.sum() * 0.0
    if reference_kl_beta:
        if reference_logprobs is None or reference_logprobs.shape != advantages.shape:
            raise ValueError("Positive reference KL requires aligned reference_logprobs on every row")
        reference = reference_logprobs[valid].float().detach()
        if not torch.isfinite(reference).all():
            raise ValueError("Non-finite reference logprobs")
        # Nonnegative sampled reverse-ratio estimator, zero at the reference.
        difference = reference - current
        kl = torch.exp(difference) - difference - 1
        kl_sum = kl.sum()
        token_loss = token_loss + reference_kl_beta * kl
    if not torch.isfinite(token_loss).all():
        raise FloatingPointError("Non-finite RL loss; refusing to clamp a divergent importance ratio")
    outside = (ratio < 1 - clip_epsilon) | (ratio > 1 + clip_epsilon)
    ratio_max = ratio.detach().max() if ratio.numel() else torch.ones((), device=current.device, dtype=torch.float32)
    return token_loss.sum(), valid.sum(), {"kl_sum": kl_sum, "policy_sum": -surrogate.sum(),
                                          "clipped_count": outside.sum(),
                                          "dual_clipped_count": dual_clipped.sum(),
                                          "ratio_max": ratio_max}


def channel_objective(current, old, batch, *, clip_epsilon, task_tokens, local_tokens,
                      lambda_task_eff, world_size=1, accumulation_steps=1, dual_clip_c=3.0):
    """Whole-update denominators; compensation is applied exactly once.

    The Trainer divides by GAS and DDP/ZeRO averages by world size. Diagnostic
    callers use both equal to one and explicitly SUM their disjoint rank data.
    """
    pieces, metrics = {}, {}
    for channel, count in [('task', task_tokens), ('local', local_tokens)]:
        total, actual, info = clipped_token_objective(current, old,
            batch[channel + '_advantages'], batch[channel + '_loss_mask'],
            clip_epsilon=clip_epsilon, dual_clip_c=dual_clip_c)
        if count == 0:
            if actual.item(): raise ValueError('Nonempty microbatch with empty global channel denominator')
            pieces[channel] = total * 0.
        else:
            pieces[channel] = rollout_normalized_loss(total, valid_tokens=count,
                world_size=world_size, accumulation_steps=accumulation_steps)
        metrics[channel + '_loss_sum'] = total.detach()
        metrics[channel + '_count'] = actual.detach()
        metrics[channel + '_clipped_count'] = info['clipped_count'].detach()
    return lambda_task_eff * pieces['task'] + .5 * pieces['local'], metrics, pieces


def globally_normalized_loss(local_sum, valid_count):
    """Compensate DDP's gradient average with world_size/global_valid_tokens."""
    import torch

    denominator = torch.as_tensor(valid_count, device=local_sum.device, dtype=torch.float32).detach().clone()
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(denominator, op=torch.distributed.ReduceOp.SUM)
        world_size = torch.distributed.get_world_size()
    return local_sum.float() * world_size / denominator.clamp_min(1.0)


def rollout_normalized_loss(local_sum, *, valid_tokens, world_size, accumulation_steps):
    if valid_tokens < 1 or world_size < 1 or accumulation_steps < 1:
        raise ValueError('Invalid full-rollout normalization dimensions')
    return local_sum.float() * (world_size * accumulation_steps / valid_tokens)


def selected_logprobs(hidden, weight, bias, token_ids, *, temperature=1.0, top_p=1.0,
                      chunk_size=64, checkpoint_projection=True):
    """Project only supervised causal positions, never B x context x vocab.

    Projection checkpointing recomputes bounded vocabulary chunks at backward;
    gradients still reach hidden states, LM head and the audio projector.
    Supports exact temperature + top_p nucleus logprobs matching vLLM processed_logprobs.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if chunk_size < 1 or temperature <= 0 or not (0.0 < float(top_p) <= 1.0):
        raise ValueError("Projection chunk size, temperature, and top_p must be valid")
    if len(hidden) != len(token_ids):
        raise ValueError("One selected target is required per hidden state")
    if not len(hidden):
        return hidden.sum(dim=-1).float()

    top_p_val = float(top_p)

    def project(h, w, b, ids):
        logits = F.linear(h, w, b).float() / temperature
        if top_p_val < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_sorted = (cum_probs - sorted_probs) >= top_p_val
            remove_sorted[..., 0] = False
            remove = torch.zeros_like(remove_sorted).scatter_(-1, sorted_indices, remove_sorted)
            # Never mask the sampled target token itself (guards BF16 nucleus boundary ties).
            remove.scatter_(-1, ids[:, None], False)
            logits = logits.masked_fill(remove, float("-inf"))
        return logits.gather(-1, ids[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)

    pieces = []
    for start in range(0, len(hidden), chunk_size):
        args = (hidden[start:start + chunk_size], weight, bias, token_ids[start:start + chunk_size])
        if checkpoint_projection and torch.is_grad_enabled():
            part = checkpoint(project, *args, use_reentrant=False)
        else:
            part = project(*args)
        pieces.append(part)
    return torch.cat(pieces)


def validate_row(row, policy_version, *, reference_kl_beta=0.0,
                 sampling=None, require_sampling=False):
    if row.get("policy_version") != policy_version:
        raise ValueError(f"Mixed/stale policy version in row {row.get('id')!r}")
    if not row.get("id"):
        raise ValueError("Every training row needs a stable id")
    recorded_sampling = row.get("sampling")
    if require_sampling and (not isinstance(recorded_sampling, dict) or not row.get("sampling_config_hash")):
        raise ValueError(f"Missing recorded behavior-policy sampling distribution: {row['id']}")
    if recorded_sampling is not None:
        from .contracts import canonical_hash
        if row.get("sampling_config_hash") != canonical_hash(recorded_sampling):
            raise ValueError(f"Behavior-policy sampling hash changed: {row['id']}")
        defaults = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}
        if sampling is not None and any(recorded_sampling.get(key, default) != sampling.get(key, default)
                                        for key, default in defaults.items()):
            raise ValueError(f"Current/old policy probability distributions differ: {row['id']}")
    prefix = row.get("prefix", {})
    if not prefix.get("input_ids"):
        raise ValueError(f"Missing native prefix token IDs: {row['id']}")
    if "prefix_hash" in row:
        from .contracts import prefix_fingerprint
        if row["prefix_hash"] != prefix_fingerprint(prefix):
            raise ValueError(f"Recorded native prefix hash changed: {row['id']}")
    tokens = row.get("token_ids", [])
    if not tokens:
        raise ValueError(f"Empty generated answer: {row['id']}")
    predicate = row.get('loss_version') == PREDICATE_LOSS
    bc = predicate and 'signal_bc' in row
    if predicate:
        signals = {k:row[k] for k in PRED_FIELDS if k in row}
        if not signals or any(len(v)!=len(tokens) or any(not math.isfinite(x) for x in v) for v in signals.values()):
            raise ValueError('Invalid predicate signals')
        if bc and (set(signals)!={'signal_bc'} or 'old_logprobs' in row or any(v not in (0,1) for v in row['signal_bc'])):
            raise ValueError('Teacher labels must be separate from behavior policy probabilities')
        if row['loss_mask']!=[int(any(v[i]!=0 for v in signals.values())) for i in range(len(tokens))]:
            raise ValueError('Loss mask differs from channel union')
    channel = row.get('loss_version') == CHANNEL_VERSION
    if row.get('loss_version') not in (None, 'legacy_combined_v1', CHANNEL_VERSION, PREDICATE_LOSS):
        raise ValueError('Unknown loss schema')
    for field in (("old_logprobs", *CHANNEL_FIELDS) if channel else ("old_logprobs", "advantages", "loss_mask")):
        if field=="old_logprobs" and bc:continue
        if len(row.get(field, [])) != len(tokens):
            raise ValueError(f"{field} not aligned to native generated tokens: {row['id']}")
    if reference_kl_beta and len(row.get("reference_logprobs", [])) != len(tokens):
        raise ValueError(f"Missing reference logprobs with reference_kl_beta > 0: {row['id']}")
    for field in (('task_loss_mask', 'local_loss_mask') if channel else ('loss_mask',)):
        if any(value not in (0, 1, False, True) for value in row[field]):
            raise ValueError(f"{field} must be binary: {row['id']}")
    if any(type(token) is not int or token < 0 for token in prefix["input_ids"] + tokens):
        raise ValueError(f"Invalid token ID in row {row['id']}")
    for name in ("old_logprobs", "advantages", "task_advantages", "local_advantages", "reference_logprobs"):
        if name in row and any(not math.isfinite(float(x)) for x in row[name]):
            raise ValueError(f"Non-finite {name}: {row['id']}")
    if any(float(value) > 1e-5 for value in row.get("old_logprobs", [])):
        raise ValueError(f"Positive old log probability: {row['id']}")
    if "legacy_loss_scale" in row and row["legacy_loss_scale"] is not None:
        scale = float(row["legacy_loss_scale"])
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Invalid legacy_loss_scale in row {row['id']}: {row['legacy_loss_scale']}")
    refs, bounds = prefix.get("audio_inputs", []), prefix.get("audio_bounds", [])
    if len(refs) != len(bounds):
        raise ValueError(f"Audio reference/bounds mismatch: {row['id']}")
    for begin, end in bounds:
        if not 0 <= begin < end <= len(prefix["input_ids"]):
            raise ValueError(f"Audio placeholder outside prefix: {row['id']}")


class NativeTokenDataset:
    """Validate fixed-version rows; pad ranks with explicit ZERO-signal records.

    Retained rows are complete. Whole rows with no possible loss before the
    context limit are explicitly excluded and audited; completion cropping is
    handled only in forward. This avoids AdamW-only updates on all-zero batches.
    """
    def __init__(self, rows_path, policy_version, *, world_size=1, batch_size=1,
                 reference_kl_beta=0.0, max_seq_length=40960, sampling=None,
                 require_sampling=False):
        self.rows = []
        self.loss_version = None
        self.channel_metadata = None
        self.legacy_loss_scale = None
        self.audit = {"rows": 0, "exported_rows": 0, "dummy_padding_rows": 0,
                      "prefix_at_or_over_limit": [], "completion_crosses_limit": [],
                      "no_signal_rows": [], "no_surviving_signal_before_limit": []}
        seen = set()
        with Path(rows_path).open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                version = row.get('loss_version', 'legacy_combined_v1')
                if self.loss_version is not None and version != self.loss_version:
                    raise ValueError('Cannot mix legacy and two-channel rows')
                self.loss_version = version
                validate_row(row, policy_version, reference_kl_beta=reference_kl_beta,
                             sampling=sampling, require_sampling=require_sampling)
                if row["id"] in seen:
                    raise ValueError(f"Duplicate training record: {row['id']}")
                seen.add(row["id"])
                self.audit["exported_rows"] += 1
                length = len(row["prefix"]["input_ids"])
                if length >= max_seq_length:
                    self.audit["prefix_at_or_over_limit"].append(row["id"])
                    continue
                elif length + len(row["token_ids"]) > max_seq_length:
                    self.audit["completion_crosses_limit"].append(row["id"])
                if not any(union_mask(row)):
                    self.audit["no_signal_rows"].append(row["id"])
                    continue
                available = max_seq_length - length
                if not any(union_mask(row, available)):
                    self.audit["no_surviving_signal_before_limit"].append(row["id"])
                    continue
                row_scale = float(row["legacy_loss_scale"]) if row.get("legacy_loss_scale") is not None else 1.0
                if self.legacy_loss_scale is None:
                    self.legacy_loss_scale = row_scale
                elif not math.isclose(self.legacy_loss_scale, row_scale, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"Inconsistent legacy_loss_scale across rows: {self.legacy_loss_scale} vs {row_scale}")
                self.rows.append(row)
        if not self.rows:
            raise ValueError("No nonzero supervised token remains before the model limit: " + json.dumps(self.audit))
        if self.legacy_loss_scale is None:
            self.legacy_loss_scale = 1.0
        self.audit["legacy_loss_scale"] = self.legacy_loss_scale
        if self.loss_version == CHANNEL_VERSION:
            meta = json.loads(Path(str(rows_path) + '.meta.json').read_text())
            if (meta['rows_sha256'] != file_sha256(rows_path) or meta['policy_version'] != policy_version
                    or meta['loss_version'] != CHANNEL_VERSION
                    or meta['config']['max_seq_length'] != max_seq_length):
                raise ValueError('Channel batch metadata differs from actual training input')
            counts = actual_counts(self.rows, max_seq_length)
            if any(meta['stats'][k] != v for k, v in counts.items()):
                raise ValueError('Channel denominators differ after actual length handling')
            ids = [g['group_id'] for g in meta['group_audit']]
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate global script group IDs')
            valid = 0
            for group in meta['group_audit']:
                outcomes = list(group['outcomes'].values())
                if any(type(y) not in (int, float) or y not in (0, 1) for y in outcomes):
                    raise ValueError('Nonbinary native outcomes in global group evidence')
                eligible = len(outcomes) >= 2 and min(outcomes) < max(outcomes)
                if eligible != group['task_valid']:
                    raise ValueError('G_valid flag disagrees with native outcomes')
                valid += int(eligible)
            if valid != meta['stats']['task_valid_groups']:
                raise ValueError('Global G_valid evidence differs')
            if meta['stats']['lambda_task_eff'] != task_coefficient(valid, meta['config']['G_min']):
                raise ValueError('Terminal coefficient differs from global group evidence')
            self.channel_metadata = meta
            self.audit['channel_counts'] = counts
        self.audit["rows"] = len(self.rows)
        multiple = world_size * batch_size
        for index in range((-len(self.rows)) % multiple):
            self.rows.append({"id": f"__rank_padding_{index}", "policy_version": policy_version,
                              "prefix": {"input_ids": [self.rows[0]["prefix"]["input_ids"][0]],
                                         "audio_inputs": [], "audio_bounds": []},
                              "token_ids": [self.rows[0]["token_ids"][0]], "old_logprobs": [0.0],
                              "reference_logprobs": [0.0], "advantages": [0.0], "loss_mask": [0],
                              "is_rank_padding": True})
            self.audit["dummy_padding_rows"] += 1
            if self.loss_version == PREDICATE_LOSS:
                self.rows[-1]['loss_version']=PREDICATE_LOSS
            if self.loss_version == CHANNEL_VERSION:
                self.rows[-1].update(loss_version=CHANNEL_VERSION,
                                     **{field: [0.] for field in CHANNEL_FIELDS})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def raw_rank_batch(rows):
    return {'rollout_rows': rows}


def checkpointed_rank_loss(rows, row_forward, device):
    """One rank batch, one backward. Recompute individual examples during backward."""
    import torch
    from torch.utils.checkpoint import checkpoint
    device_marker = torch.empty(0, device=device)
    losses, counts = [], []
    def bind(row):
        first_forward = True
        def evaluate(marker):
            nonlocal first_forward
            record_metrics, first_forward = first_forward, False
            return row_forward(row, record_metrics)
        return evaluate

    for row in rows:
        loss, count = checkpoint(bind(row), device_marker, use_reentrant=False)
        losses.append(loss)
        counts.append(count)
    return torch.stack(losses).sum(), torch.stack(counts).sum()


class NativeTokenCollator:
    """Keep original prefix/completion IDs and reuse the SFT audio frontend."""
    def __init__(self, tokenizer, processor, *, reference_kl_beta=0.0, paradigm='turn'):
        from mcpmft.data.collator import OmniCollator
        self.tokenizer = tokenizer
        self.paradigm = paradigm
        self.audio_collator = OmniCollator(tokenizer, paradigm=paradigm, audio_processor=processor,
                                          truncate_in_model=paradigm == 'turn', include_duplex_system_prompt=False)
        self.reference_kl_beta = reference_kl_beta
        self.verified_audio = set()

    def __call__(self, rows):
        import torch
        from mcpmft.data.sample import AudioRef
        from mcpmft.data.serialize_turn import SerializedSample

        max_length = max(len(row["prefix"]["input_ids"]) + len(row["token_ids"]) for row in rows)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id or 0
        batch = {"input_ids": [], "attention_mask": [], "position_ids": [],
                 "old_logprobs": [], "advantages": [], "loss_mask": [], "reference_logprobs": [],
                 "sample_ids": [row["id"] for row in rows], "prefix_lengths": []}
        extra_fields = (*CHANNEL_FIELDS, *PRED_FIELDS) if any(r.get("loss_version")==PREDICATE_LOSS for r in rows) else CHANNEL_FIELDS
        for name in extra_fields: batch[name] = []
        serialized = []
        for row in rows:
            prefix = row["prefix"]
            prompt = list(prefix["input_ids"])
            tokens = list(row["token_ids"])
            ids = prompt + tokens
            zeros = [0.0] * len(prompt)
            padding = max_length - len(ids)
            batch["input_ids"].append(ids + [pad] * padding)
            batch["attention_mask"].append([1] * len(ids) + [0] * padding)
            batch["position_ids"].append(list(range(max_length)))
            batch["prefix_lengths"].append(len(prompt))
            for name in ("old_logprobs", "advantages", "loss_mask", "reference_logprobs", *extra_fields):
                value = row.get(name, [0.0] * len(tokens))
                batch[name].append(zeros + list(value) + [0.0] * padding)
            refs = []
            for ref in prefix.get("audio_inputs", []):
                digest = ref.get("sha256")
                if not digest or not ref.get("path"):
                    raise ValueError("Replay audio requires a local path and SHA256, never mutable remote references")
                path = Path(ref["path"])
                stat = path.stat()
                key = (str(path), digest, stat.st_size, stat.st_mtime_ns)
                if key not in self.verified_audio:
                    if file_sha256(path) != digest:
                        raise ValueError(f"Replay audio changed: {path}")
                    self.verified_audio.add(key)
                fields = {k: ref[k] for k in ("path", "sample_rate", "start_ms", "end_ms", "channel", "source") if k in ref}
                refs.append(AudioRef(**fields))
            serialized.append(SerializedSample(id=row["id"], input_ids=ids, labels=[-100] * len(ids),
                                               audio_inputs=refs, audio_bounds=prefix.get("audio_bounds", []),
                                               meta={'training_paradigm': self.paradigm}))
        for name in ("input_ids", "attention_mask", "position_ids", "prefix_lengths"):
            batch[name] = torch.tensor(batch[name], dtype=torch.long)
        for name in ("old_logprobs", "advantages", "loss_mask", "reference_logprobs", *extra_fields):
            batch[name] = torch.tensor(batch[name], dtype=torch.float32)
        if any(item.audio_inputs for item in serialized):
            self.audio_collator._attach_audio_features(batch, serialized,
                                                       [item.audio_bounds for item in serialized], torch)
        return batch


def make_training_classes():
    """Lazy framework import: no accelerator imports for planning/validation."""
    import torch
    from mcpmft.modeling.omni_forward import OmniTrainWrapper, OmniForwardOutput
    from mcpmft.train.trainer import CPMTrainer

    class UnequalAdvantageWrapper(OmniTrainWrapper):
        accepts_loss_kwargs = False
        def __init__(self, *args, rl_config, **kwargs):
            super().__init__(*args, **kwargs)
            self.rl_config = rl_config
            self.channel_metric_sums = {}
            self.rl_clip_stats = {"active_tokens": 0.0, "clipped_tokens": 0.0,
                                  "dual_clipped_tokens": 0.0, "ratio_max": 1.0}

        def train(self, mode=True):
            super().train(mode)
            # Policy probabilities must match the dropout-free sampling policy.
            disable_policy_dropout(self.model)
            return self

        def forward(self, **batch):
            if 'rollout_rows' in batch:
                from accelerate.utils import send_to_device
                device = next(self.model.parameters()).device
                def row_forward(row, record_metrics):
                    single = send_to_device(self.row_collator([row]), device)
                    out = self._token_forward(single, record_metrics)
                    return out.loss, out.valid_tokens
                loss, count = checkpointed_rank_loss(batch['rollout_rows'], row_forward, device)
                result = OmniForwardOutput(loss=loss, text_loss=loss, audio_loss=None, logits=None)
                result.valid_tokens = count.detach()
                return result
            return self._token_forward(batch)

        def _token_forward(self, batch, record_metrics=True):
            diagnostic_channel = batch.pop('_diagnostic_channel', None)
            channels = self.rl_config['objective'].get('mode') == CHANNEL_VERSION
            # Audio is encoded from the complete original prefix, as in SFT.
            embeds = self._build_inputs_embeds(batch)
            length = min(embeds.shape[1], self.max_seq_length or embeds.shape[1])
            embeds = embeds[:, :length]
            ids = batch["input_ids"][:, :length]
            attention = batch["attention_mask"][:, :length]
            positions = batch["position_ids"][:, :length]
            llm = self._llm()
            # Qwen3 decoder directly returns ONLY final hidden states; calling
            # the LM with output_hidden_states=True retains every 40k layer.
            output = llm.model(inputs_embeds=embeds, attention_mask=attention,
                               position_ids=positions, use_cache=False,
                               output_hidden_states=False, return_dict=True)
            hidden = output.last_hidden_state
            if channels:
                mask = ((batch['task_loss_mask'][:, :length].bool() & (batch['task_advantages'][:, :length] != 0)) |
                        (batch['local_loss_mask'][:, :length].bool() & (batch['local_advantages'][:, :length] != 0)))
            else:
                mask = batch["loss_mask"][:, :length].bool() & (batch["advantages"][:, :length] != 0)
            mask[:, 0] = False  # No causal predecessor at sequence position 0.
            selected = mask[:, 1:].nonzero(as_tuple=False)
            selected_hidden = hidden[selected[:, 0], selected[:, 1]]
            targets = ids[selected[:, 0], selected[:, 1] + 1]
            head = llm.get_output_embeddings()
            logprobs = selected_logprobs(selected_hidden, head.weight, head.bias, targets,
                                        temperature=self.rl_config["sampling"]["temperature"],
                                        top_p=self.rl_config["sampling"].get("top_p", 1.0),
                                        chunk_size=self.rl_config["objective"]["projection_chunk_size"])
            current = torch.zeros_like(batch["old_logprobs"][:, :length], dtype=torch.float32)
            current = current.index_put((selected[:, 0], selected[:, 1] + 1), logprobs)
            predicate = self.rl_config['objective'].get('mode') == PREDICATE_LOSS
            dual_clip_c = self.rl_config['objective'].get('dual_clip_c', 3.0)
            if predicate:
                from .predicate_loss import objective as predicate_objective
                options=self.rl_config['objective']
                clip_stats = self.rl_clip_stats if record_metrics else None
                loss=predicate_objective(current,batch['old_logprobs'],batch,options['predicate_counts'],
                    options['weights'],options['rollout_world_size']*self.rl_config['train']['gradient_accumulation_steps'],
                    options['clip_epsilon'], dual_clip_c=dual_clip_c, stats=clip_stats)
                count=mask.sum()
            elif channels:
                objective = self.rl_config['objective']
                stats = objective['rollout_channel_stats']
                effective = {field: batch[field][:, :length] for field in CHANNEL_FIELDS}
                loss, metrics, pieces = channel_objective(current, batch['old_logprobs'][:, :length], effective,
                    clip_epsilon=objective['clip_epsilon'], task_tokens=stats['task_valid_tokens'],
                    local_tokens=stats['local_valid_tokens'], lambda_task_eff=stats['lambda_task_eff'],
                    world_size=1 if diagnostic_channel else objective['rollout_world_size'],
                    accumulation_steps=1 if diagnostic_channel else self.rl_config['train']['gradient_accumulation_steps'],
                    dual_clip_c=dual_clip_c)
                count = mask.sum()
                if diagnostic_channel:
                    loss = pieces[diagnostic_channel]
                elif record_metrics:
                    for name, value in metrics.items():
                        self.channel_metric_sums[name] = self.channel_metric_sums.get(name, 0) + value.detach().double()
            else:
                loss_sum, count, metrics = clipped_token_objective(
                    current, batch["old_logprobs"][:, :length], batch["advantages"][:, :length], mask,
                    clip_epsilon=self.rl_config["objective"]["clip_epsilon"],
                    dual_clip_c=dual_clip_c,
                    reference_logprobs=batch["reference_logprobs"][:, :length],
                    reference_kl_beta=self.rl_config["objective"]["reference_kl_beta"])
                if record_metrics:
                    self.rl_clip_stats["active_tokens"] += float(count.detach().item())
                    self.rl_clip_stats["clipped_tokens"] += float(metrics["clipped_count"].detach().item())
                    self.rl_clip_stats["dual_clipped_tokens"] += float(metrics["dual_clipped_count"].detach().item())
                    self.rl_clip_stats["ratio_max"] = max(
                        self.rl_clip_stats["ratio_max"], float(metrics["ratio_max"].detach().item())
                    )
            # Dummy ranks/no-audio rows still participate in the same collective
            # and optimizer schedule without leaving projector parameters unused.
            anchor = hidden.sum() * 0.0
            for parameter in self.model.parameters():
                if parameter.requires_grad:
                    anchor = anchor + parameter.reshape(-1)[0].float() * 0.0
            if channels or predicate:
                loss = loss + anchor
            elif self.rl_config['objective'].get('one_update_per_rollout_batch'):
                # Trainer divides by GAS, then DDP/ZeRO averages across ranks.
                # Every real row is consumed once before one optimizer update.
                whole = self.rl_config['objective']['rollout_valid_tokens']
                world = self.rl_config['objective']['rollout_world_size']
                gas = self.rl_config['train']['gradient_accumulation_steps']
                loss_scale = float(self.rl_config['objective'].get('legacy_loss_scale', 1.0))
                loss = loss_scale * rollout_normalized_loss(loss_sum + anchor, valid_tokens=whole,
                    world_size=world, accumulation_steps=gas)
            else:
                loss_scale = float(self.rl_config['objective'].get('legacy_loss_scale', 1.0))
                loss = loss_scale * globally_normalized_loss(loss_sum + anchor, count)
            result = OmniForwardOutput(loss=loss, text_loss=loss, audio_loss=None, logits=None)
            result.valid_tokens = count.detach()
            return result

    class UnequalAdvantageTrainer(CPMTrainer):
        def __init__(self, *args, rl_manifest, **kwargs):
            self.rl_manifest = rl_manifest
            self.published_checkpoint = None
            self._last_grad_clip_audit = None
            super().__init__(*args, **kwargs)

        def _save(self, output_dir=None, state_dict=None):
            result = super()._save(output_dir=output_dir, state_dict=state_dict)
            if self.args.should_save:
                path = Path(output_dir or self.args.output_dir)
                metadata = dict(self.rl_manifest)
                metadata['global_optimizer_step'] = int(
                    getattr(self.model_wrapped, 'global_steps', self.state.global_step))
                (path / "rl_checkpoint.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
            return result

        def _save_checkpoint(self, model, trial):
            result = super()._save_checkpoint(model, trial)
            config = self.rl_manifest["config"]
            if not config.get("checkpointing", {}).get("enabled"):
                return result
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            global_step = int(getattr(self.model_wrapped, "global_steps", self.state.global_step))
            self.published_checkpoint = str(checkpoint_destination(config, global_step))
            if self.args.should_save:
                self.published_checkpoint = publish_checkpoint(
                    config, Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}",
                    global_step=global_step, local_step=self.state.global_step,
                    source_update_dir=self.args.output_dir, rows_sha256=self.rl_manifest["rows_sha256"],
                    policy_version=self.rl_manifest["policy_version"], world_size=self.rl_manifest["world_size"],
                    protected_paths=[self.rl_manifest.get("initial_checkpoint"),
                                     self.rl_manifest.get("optimizer_from"),
                                     self.rl_manifest.get("resume_from_checkpoint")])
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            return result

        def log(self, logs, start_time=None):
            if "loss" in logs or "train_loss" in logs:
                logs = {**logs, "rl/global_optimizer_step": int(
                    getattr(self.model_wrapped, "global_steps", self.state.global_step))}
            if "loss" in logs:
                max_gn = float(self.args.max_grad_norm) if self.args.max_grad_norm is not None else 0.0
                pre_norm = logs.get("grad_norm")
                if pre_norm is None and hasattr(self.model_wrapped, "get_global_grad_norm"):
                    raw_gn = self.model_wrapped.get_global_grad_norm()
                    pre_norm = float(raw_gn.item() if hasattr(raw_gn, "item") else raw_gn) if raw_gn is not None else None
                audit = self._last_grad_clip_audit or {}
                if pre_norm is None:
                    pre_norm = audit.get("grad_norm_preclip")
                post_norm = audit.get("grad_norm_postclip")
                if post_norm is None and pre_norm is not None and max_gn > 0:
                    post_norm = min(float(pre_norm), max_gn)
                triggered = audit.get("grad_clip_triggered")
                if triggered is None and pre_norm is not None and max_gn > 0:
                    triggered = bool(float(pre_norm) + 1e-6 > max_gn)
                cs = getattr(self.model, "rl_clip_stats", None) or {}
                counts_vec = torch.tensor(
                    [float(cs.get("active_tokens", 0.0)),
                     float(cs.get("clipped_tokens", 0.0)),
                     float(cs.get("dual_clipped_tokens", 0.0))],
                    device=self.args.device, dtype=torch.float64,
                )
                rmax_t = torch.tensor([float(cs.get("ratio_max", 1.0))], device=self.args.device, dtype=torch.float64)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(counts_vec, op=torch.distributed.ReduceOp.SUM)
                    torch.distributed.all_reduce(rmax_t, op=torch.distributed.ReduceOp.MAX)
                act_tok, clip_tok, dclip_tok = counts_vec.cpu().tolist()
                rl_step_summary = {
                    "rl/max_grad_norm": max_gn,
                    "rl/legacy_loss_scale": float(self.rl_manifest["config"]["objective"].get("legacy_loss_scale", 1.0)),
                    "rl/grad_norm_preclip": float(pre_norm) if pre_norm is not None else None,
                    "rl/grad_norm_postclip": float(post_norm) if post_norm is not None else None,
                    "rl/grad_clip_triggered": bool(triggered) if triggered is not None else None,
                    "rl/grad_clip_safety_fallback_used": bool(audit.get("grad_clip_safety_fallback_used", False)),
                    "rl/clipped_token_frac": (clip_tok / act_tok) if act_tok > 0 else 0.0,
                    "rl/dual_clipped_token_frac": (dclip_tok / act_tok) if act_tok > 0 else 0.0,
                    "rl/ratio_max": float(rmax_t.item()),
                }
                logs = {**logs, **{k: v for k, v in rl_step_summary.items() if v is not None}}
                if hasattr(self.model, "rl_clip_stats"):
                    self.model.rl_clip_stats = {"active_tokens": 0.0, "clipped_tokens": 0.0,
                                                "dual_clipped_tokens": 0.0, "ratio_max": 1.0}
                self._last_grad_clip_audit = None
                if self.args.should_save:
                    from .io import append
                    append(Path(self.args.output_dir) / "rl_step_metrics.jsonl", {
                        "global_optimizer_step": logs["rl/global_optimizer_step"],
                        "loss": float(logs["loss"]),
                        **rl_step_summary,
                    })
            if 'loss' in logs and self.rl_manifest['config']['objective'].get('mode') == CHANNEL_VERSION:
                from .channel_logging import summarize_update
                stats = self.rl_manifest['config']['objective']['rollout_channel_stats']
                metrics = self.model.channel_metric_sums
                if not metrics:
                    raise ValueError('Two-channel update has no accumulated loss statistics')
                packed = torch.stack([metrics[k] for k in sorted(metrics)])
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(packed)
                totals = dict(zip(sorted(metrics), packed.cpu().tolist()))
                gradient_norm = logs.get('grad_norm')
                if gradient_norm is None and hasattr(self.model_wrapped, 'get_global_grad_norm'):
                    gradient_norm = self.model_wrapped.get_global_grad_norm()
                values = summarize_update(stats, totals, gradient_norm,
                    self.args.max_grad_norm, logs['rl/global_optimizer_step'])
                logs.update(values)
                self.model.channel_metric_sums = {}
                if self.args.should_save:
                    from .io import append
                    append(Path(self.args.output_dir) / 'channel_step_metrics.jsonl', values)
            return super().log(logs, start_time)

    return UnequalAdvantageWrapper, UnequalAdvantageTrainer


def project_document(config, *, rows_path, output_dir):
    project = {name: copy.deepcopy(config[name]) for name in
               ("model", "audio", "freeze", "path", "data", "train", "runtime") if name in config}
    project["train"]["output_dir"] = str(output_dir)
    project["data"]["manifest_paths"] = [str(rows_path)]
    # RL owns data.paradigm for serialization/streaming decisions. The pinned
    # SFT runtime accepts this field only in PathArguments, not DataArguments.
    paradigm = project["data"].pop("paradigm", None)
    if paradigm is not None:
        path = project.setdefault("path", {})
        if path.get("paradigm", paradigm) != paradigm:
            raise ValueError("RL data.paradigm differs from path.paradigm")
        path["paradigm"] = paradigm
    project["train"]["deepspeed"] = copy.deepcopy(config["deepspeed"])
    if config.get("checkpointing", {}).get("enabled"):
        # The custom global-step publisher owns cadence and run-wide retention.
        # HF's per-update local-step rotation must never delete active sources.
        project["train"]["save_strategy"] = "no"
        project["train"]["save_epoch_interval"] = None
        project["train"]["save_total_limit"] = None
    return project


def restore_optimizer_continuity(engine, optimizer, checkpoint, *, max_grad_norm=None):
    """Load the previous update's Adam moments without resuming/skipping data.

    DeepSpeed also restores engine counters and the identical final model. Its
    old parameter-group hyperparameters are replaced with this run's configured
    values. The LR scheduler is deliberately NEW for each rollout batch.
    """
    settings = [{key: copy.deepcopy(value) for key, value in group.items() if key != "params"}
                for group in optimizer.param_groups]
    loaded_path, _ = engine.load_checkpoint(str(checkpoint), load_module_strict=False,
                                          load_optimizer_states=True, load_lr_scheduler_states=False,
                                          load_module_only=False)
    if loaded_path is None:
        raise RuntimeError(f"DeepSpeed did not load optimizer checkpoint: {checkpoint}")
    if len(optimizer.param_groups) != len(settings):
        raise RuntimeError("Optimizer parameter groups changed between RL updates")
    for group, configured in zip(optimizer.param_groups, settings):
        group.update(configured)
    enforced_clip_grad = None
    if max_grad_norm is not None:
        max_gn = float(max_grad_norm)
        if not math.isfinite(max_gn) or max_gn <= 0:
            raise ValueError(f"Invalid max_grad_norm during optimizer continuation: {max_grad_norm}")
        if hasattr(engine, "optimizer") and hasattr(engine.optimizer, "clip_grad"):
            engine.optimizer.clip_grad = max_gn
        if hasattr(engine, "_config") and hasattr(engine._config, "gradient_clipping"):
            engine._config.gradient_clipping = max_gn
        enforced_clip_grad = max_gn
    base_optimizer = engine.optimizer
    while hasattr(base_optimizer, "optimizer"):
        base_optimizer = base_optimizer.optimizer
    steps = []
    for state in base_optimizer.state.values():
        if "step" in state:
            value = state["step"]
            steps.append(int(value.item() if hasattr(value, "item") else value))
    if not steps or min(steps) <= 0:
        raise RuntimeError("Optimizer continuation loaded no nonzero Adam step/moment state")
    result = {"optimizer_from": str(checkpoint), "loaded_path": str(loaded_path),
            "engine_global_steps": int(engine.global_steps), "adam_step_min": min(steps),
            "adam_step_max": max(steps), "lr_scheduler_restored": False,
            "lr_scheduler_scope": "current_rollout_batch", "parameter_group_settings_restored": True}
    if enforced_clip_grad is not None:
        result["enforced_clip_grad"] = enforced_clip_grad
    return result


def run_training(config, args):
    from .run_paths import validate_update_output
    validate_update_output(config, args.output_dir)
    rank_slot = f"rank-{os.environ.get('LOCAL_RANK', os.environ.get('RANK', f'pid-{os.getpid()}'))}"
    cache_root = Path(config.get("checkpointing", {}).get("run_root") or Path(args.output_dir).parent) / "cache"
    for key, sub in (
        ("TRITON_CACHE_DIR", "triton_train"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor_train"),
        ("TORCH_EXTENSIONS_DIR", "torch_ext_train"),
    ):
        base = Path(os.environ[key]) if os.environ.get(key) else (cache_root / sub)
        target = base if base.name == rank_slot else (base / rank_slot)
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    add_framework_path(config)
    import torch
    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    from transformers import set_seed
    from mcpmft.args import ProjectConfig
    from mcpmft.modeling.freeze import apply_freeze, param_stats
    from mcpmft.modeling.load import load_composed_minicpmo_model, load_partial_state_dict, load_tokenizer_and_processor
    from mcpmft.train.main import build_hf_training_args

    config = copy.deepcopy(config)
    dataset = None
    if config['objective'].get('one_update_per_rollout_batch'):
        world = int(os.environ.get('WORLD_SIZE', '1'))
        dataset = NativeTokenDataset(args.rows, args.policy_version, world_size=world,
            batch_size=config['train']['per_device_train_batch_size'],
            reference_kl_beta=config['objective']['reference_kl_beta'],
            max_seq_length=config['data']['max_seq_length'], sampling=config['sampling'], require_sampling=True)
        gas = len(dataset) // (world * config['train']['per_device_train_batch_size'])
        count = sum(sum(union_mask(row, max(0, config['data']['max_seq_length'] -
                                            len(row['prefix']['input_ids'])))) for row in dataset.rows)
        if count <= 0 or gas < 1:
            raise ValueError('No rollout gradient signal')
        if config['objective'].get('single_backward_per_rollout'):
            if config['train']['gradient_accumulation_steps'] != 1:
                raise ValueError('Full rollout batches use one backward and GAS=1')
            config['train']['per_device_train_batch_size'] = len(dataset) // world
            gas = 1
        config['train'].update(gradient_accumulation_steps=gas, max_steps=1, num_train_epochs=1.0)
        config['objective'].update(
            rollout_valid_tokens=count,
            rollout_world_size=world,
            legacy_loss_scale=float(dataset.legacy_loss_scale),
        )
        if (config['objective'].get('mode')==PREDICATE_LOSS) != (dataset.loss_version==PREDICATE_LOSS):
            raise ValueError('Predicate loss and exported rows disagree')
        if dataset.loss_version==PREDICATE_LOSS:
            from .predicate_loss import denominators
            if (config['sampling']['temperature'] <= 0
                    or not (0.0 < float(config['sampling'].get('top_p', 1.0)) <= 1.0)
                    or set(config['objective']['weights']) != set(PRED_CHANNELS)):
                raise ValueError('Invalid predicate trainer configuration')
            config['objective']['predicate_counts']=denominators(dataset.rows,config['data']['max_seq_length'])
        new_mode = config['objective'].get('mode') == CHANNEL_VERSION
        if new_mode != (dataset.loss_version == CHANNEL_VERSION):
            raise ValueError('Training objective and exported loss version differ')
        if new_mode:
            metadata = dataset.channel_metadata
            if metadata['config']['G_min'] != config['objective'].get('G_min', 3):
                raise ValueError('Export/trainer G_min differs')
            config['objective']['rollout_channel_stats'] = metadata['stats']
    project = ProjectConfig.from_dict(project_document(config, rows_path=args.rows, output_dir=args.output_dir))
    training_args = build_hf_training_args(project)
    if args.optimizer_from and args.resume_from_checkpoint:
        raise ValueError("Use optimizer continuation for a NEW rollout batch or resume the SAME batch, never both")
    # TrainingArguments initializes the process group before dataset padding.
    set_seed(config["data"]["seed"])
    world_size = training_args.world_size
    dataset = dataset or NativeTokenDataset(args.rows, args.policy_version, world_size=world_size,
                                 batch_size=project.train.per_device_train_batch_size,
                                 reference_kl_beta=config["objective"]["reference_kl_beta"],
                                 max_seq_length=project.data.max_seq_length,
                                 sampling=config["sampling"], require_sampling=True)
    config["objective"].setdefault("legacy_loss_scale", float(dataset.legacy_loss_scale))
    rows_hash = file_sha256(args.rows)
    if dataset.loss_version == CHANNEL_VERSION and torch.distributed.is_initialized():
        # Every rank must consume the same exported batch and global denominators.
        identity = (rows_hash, dataset.channel_metadata['batch_id'],
                    dataset.channel_metadata['stats'], dataset.channel_metadata['config'])
        identities = [None] * world_size
        torch.distributed.all_gather_object(identities, identity)
        if any(item != identity for item in identities):
            raise ValueError('Ranks disagree about the two-channel batch or its denominators')
    if args.resume_from_checkpoint:
        prior_path = Path(args.resume_from_checkpoint) / "rl_checkpoint.json"
        prior = json.loads(prior_path.read_text())
        if prior.get("rows_sha256") != rows_hash or prior.get("policy_version") != args.policy_version:
            raise ValueError("Resume must retain the exact rollout batch and sampled policy version")
        if prior.get("config") != config:
            raise ValueError("Resume configuration changed; start a new explicit update instead")
    output = Path(args.output_dir)
    if training_args.should_save:
        if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
            raise FileExistsError(f"Refusing to mix a new update into an existing output directory: {output}")
        output.mkdir(parents=True, exist_ok=True)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    frozen = str(Path(config["frozen_checkpoint"]).resolve())
    init = str(Path(args.init_checkpoint or frozen).resolve())
    if args.optimizer_from:
        optimizer_path = Path(args.optimizer_from)
        if not (optimizer_path / "latest").is_file():
            raise ValueError("--optimizer-from needs an exact-resume checkpoint with DeepSpeed shards, not serving-only weights")
        previous = json.loads((optimizer_path / "rl_checkpoint.json").read_text())
        initial = json.loads((Path(init) / "rl_checkpoint.json").read_text())
        old_step = json.loads((optimizer_path / "trainer_state.json").read_text())["global_step"]
        init_step = json.loads((Path(init) / "trainer_state.json").read_text())["global_step"]
        if previous["rows_sha256"] != initial["rows_sha256"] or old_step != init_step:
            raise ValueError("Initial policy weights and continued optimizer must come from the same completed update")
        if previous["world_size"] != world_size:
            raise ValueError("Cross-world-size optimizer migration is not enabled for RL")
    tokenizer, processor = load_tokenizer_and_processor(project.model, tokenizer_path=init)
    # Keep ALL SFT Talker weights, not the original pre-SFT Talker.
    model = load_composed_minicpmo_model(project.model, frozen, tokenizer_size=len(tokenizer), init_token2wav=False)
    model.config.stream_input = config['data'].get('paradigm', 'turn') == 'frontbrain'
    model.processor = processor
    processor.tokenizer = tokenizer
    freeze = apply_freeze(model, project.freeze)
    allowed = ("llm.", "audio_projection_layer.", "audio_avg_pooler.")
    forbidden = [name for name, p in model.named_parameters() if p.requires_grad and not name.startswith(allowed)]
    if forbidden:
        raise ValueError(f"Trainable parameters outside the approved Thinker: {forbidden[:10]}")
    if init != frozen:
        metadata_path = Path(init) / "rl_checkpoint.json"
        if not metadata_path.is_file():
            raise ValueError("Subsequent policy checkpoint needs rl_checkpoint.json with frozen SFT dependency")
        metadata = json.loads(metadata_path.read_text())
        if str(Path(metadata["frozen_checkpoint"]).resolve()) != frozen:
            raise ValueError("RL checkpoint uses a different frozen Talker dependency")
        missing, unexpected = load_partial_state_dict(model, init, strict=False)
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        if unexpected or trainable.intersection(missing):
            raise ValueError("RL checkpoint does not contain the complete approved Thinker parameter set")
    model.llm.config.use_cache = False
    # Native attention dropout uses config/functional dropout, not nn.Dropout.
    disable_policy_dropout(model)
    if project.train.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    Wrapper, Trainer = make_training_classes()
    wrapper = Wrapper(model, tokenizer=tokenizer, freeze_args=project.freeze,
                      max_seq_length=project.data.max_seq_length, rl_config=config,
                      audio_loss_weight=0.0, control_loss_weight=1.0)
    wrapper.train()  # Diagnostic and formal update use the same dropout-free train mode.
    manifest = {"algorithm": "explicit_token_unequal_advantage_clipped_policy_v1",
                "policy_version": args.policy_version, "initial_checkpoint": init,
                "frozen_checkpoint": frozen, "base_model": project.model.model_name_or_path,
                "rows": str(Path(args.rows).resolve()), "rows_sha256": rows_hash,
                "trainable_prefixes": list(allowed), "world_size": world_size,
                "config": config, "dataset_audit": dataset.audit,
                "sampled_policy_immutable": True, "advantages_restandardized": False,
                "optimizer_from": args.optimizer_from,
                "resume_from_checkpoint": args.resume_from_checkpoint,
                "optimizer_state_scope": "continued_between_updates" if args.optimizer_from else "initial_fresh_state",
                "lr_scheduler_scope": "current_rollout_batch",
                "normalizer": "global_nonzero_advantage_generated_tokens_per_optimizer_step",
                "parameter_counts": vars(param_stats(model)), "freeze_groups": freeze}
    if config['objective'].get('mode') == CHANNEL_VERSION:
        manifest.update(algorithm=CHANNEL_VERSION,
            normalizer='per_channel_all_ranks_all_microbatches_effective_tokens',
            channel_batch=dataset.channel_metadata)
        from .channel_diagnostics import maybe_diagnose_training
        manifest['channel_gradient_diagnostic'] = maybe_diagnose_training(
            wrapper, dataset, NativeTokenCollator(tokenizer, processor), config, args,
            device=training_args.device, world_size=world_size, rank=training_args.process_index)
    if training_args.should_save:
        (output / "RL_RUN_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    wrapper.row_collator = NativeTokenCollator(tokenizer, processor,
        paradigm=config['data'].get('paradigm', 'turn'), reference_kl_beta=config['objective']['reference_kl_beta'])
    trainer = Trainer(model=wrapper, args=training_args, train_dataset=dataset,
                      data_collator=raw_rank_batch if config['objective'].get('single_backward_per_rollout') else wrapper.row_collator,
                      processing_class=tokenizer, projector_learning_rate=project.train.projector_learning_rate,
                      project_config=project.to_dict(), rl_manifest=manifest)
    trainer.save_trainable_only = True
    if config.get("checkpointing", {}).get("enabled"):
        from transformers import TrainerCallback
        class GlobalCheckpointCallback(TrainerCallback):
            def on_step_end(self, callback_args, state, control, **kwargs):
                global_step = int(getattr(trainer.model_wrapped, "global_steps", state.global_step))
                control.should_save = should_save_global_step(
                    global_step, config["checkpointing"]["save_every_global_steps"])
                return control
            def on_epoch_end(self, callback_args, state, control, **kwargs):
                # Final publication below also covers a partial ten-step interval.
                control.should_save = False
                return control
        trainer.add_callback(GlobalCheckpointCallback())
    if args.optimizer_from:
        from transformers import TrainerCallback
        class ContinueAdamCallback(TrainerCallback):
            def on_train_begin(self, callback_args, state, control, **kwargs):
                report = restore_optimizer_continuity(trainer.model_wrapped, trainer.optimizer,
                                                      args.optimizer_from,
                                                      max_grad_norm=config["train"]["max_grad_norm"])
                if training_args.should_save:
                    (output / "OPTIMIZER_CONTINUATION.json").write_text(json.dumps(report, indent=2))
                return control
        trainer.add_callback(ContinueAdamCallback())
    from transformers import TrainerCallback
    class EnforceAndAuditGradClipCallback(TrainerCallback):
        """Enforce max_grad_norm on DeepSpeed ZeRO-1/2 & BF16 optimizers and verify post-clip L2 norm."""
        def on_train_begin(self, callback_args, state, control, **kwargs):
            max_gn = float(config["train"]["max_grad_norm"])
            if not math.isfinite(max_gn) or max_gn <= 0:
                raise ValueError(f"RL requires positive max_grad_norm, got {max_gn}")
            ds_opt = getattr(trainer.model_wrapped, "optimizer", None)
            if ds_opt is not None and hasattr(ds_opt, "clip_grad"):
                ds_opt.clip_grad = max_gn
            if hasattr(trainer.model_wrapped, "_config") and hasattr(trainer.model_wrapped._config, "gradient_clipping"):
                trainer.model_wrapped._config.gradient_clipping = max_gn
            inner_opt = getattr(ds_opt, "optimizer", None) if ds_opt is not None else None
            if ds_opt is not None and hasattr(ds_opt, "unscale_and_clip_grads") and not getattr(ds_opt, "_grl_clip_audit_wrapped", False):
                # DeepSpeedZeroOptimizer (ZeRO-1 / ZeRO-2): clips & steps one param group at a time.
                orig_ds_step = ds_opt.step
                orig_unscale_clip = ds_opt.unscale_and_clip_grads
                dp_group = getattr(ds_opt, "dp_process_group", None)
                step_acc = {"sq": None, "fallback": False}

                def audited_unscale_and_clip(grad_groups_flat, total_norm):
                    if hasattr(ds_opt, "clip_grad"):
                        ds_opt.clip_grad = max_gn
                    orig_unscale_clip(grad_groups_flat, total_norm)
                    flat_tensors = []
                    for g in grad_groups_flat:
                        if isinstance(g, list):
                            flat_tensors.extend(t for t in g if t is not None)
                        elif g is not None:
                            flat_tensors.append(g)
                    if flat_tensors:
                        part_sq = sum(
                            (t.detach().double().square().sum() for t in flat_tensors),
                            torch.zeros((), device=flat_tensors[0].device, dtype=torch.float64),
                        )
                        part_norm = float(part_sq.sqrt().item())
                        if not math.isfinite(part_norm):
                            raise FloatingPointError(f"Non-finite post-clip ZeRO partition grad norm: {part_norm}")
                        if part_norm > max_gn * (1.0 + 1e-4):
                            scale = max_gn / (part_norm + 1e-6)
                            for t in flat_tensors:
                                t.detach().mul_(scale)
                            part_sq = part_sq * (scale * scale)
                            step_acc["fallback"] = True
                        step_acc["sq"] = part_sq if step_acc["sq"] is None else (step_acc["sq"] + part_sq)

                def audited_ds_step(*step_args, **step_kwargs):
                    if hasattr(ds_opt, "clip_grad"):
                        ds_opt.clip_grad = max_gn
                    if hasattr(trainer.model_wrapped, "_config") and hasattr(trainer.model_wrapped._config, "gradient_clipping"):
                        trainer.model_wrapped._config.gradient_clipping = max_gn
                    step_acc["sq"] = None
                    step_acc["fallback"] = False
                    out = orig_ds_step(*step_args, **step_kwargs)
                    if step_acc["sq"] is not None:
                        sq = step_acc["sq"].clone()
                        if torch.distributed.is_available() and torch.distributed.is_initialized():
                            torch.distributed.all_reduce(sq, op=torch.distributed.ReduceOp.SUM, group=dp_group)
                        post_norm = float(sq.sqrt().item())
                        if not math.isfinite(post_norm):
                            raise FloatingPointError(f"Non-finite global post-clip ZeRO grad norm: {post_norm}")
                        raw_pre = getattr(ds_opt, "_global_grad_norm", None)
                        pre_norm = float(raw_pre.item() if hasattr(raw_pre, "item") else raw_pre) if raw_pre is not None else post_norm
                        trainer._last_grad_clip_audit = {
                            "max_grad_norm": max_gn,
                            "grad_norm_preclip": pre_norm,
                            "grad_norm_postclip": post_norm,
                            "grad_clip_triggered": bool(pre_norm + 1e-6 > max_gn) or step_acc["fallback"],
                            "grad_clip_safety_fallback_used": step_acc["fallback"],
                        }
                    return out

                ds_opt.unscale_and_clip_grads = audited_unscale_and_clip
                ds_opt.step = audited_ds_step
                ds_opt._grl_clip_audit_wrapped = True
            elif inner_opt is not None and hasattr(ds_opt, "fp32_groups_flat_partition") and not getattr(inner_opt, "_grl_clip_audit_wrapped", False):
                # BF16_Optimizer: all group partitions hold grads simultaneously before one AdamW.step().
                orig_step = inner_opt.step
                dp_group = getattr(ds_opt, "dp_process_group", None)
                def audited_step(*step_args, **step_kwargs):
                    grads = [p.grad for g in inner_opt.param_groups for p in g["params"] if p.grad is not None]
                    if grads:
                        sq = sum((g.detach().double().square().sum() for g in grads),
                                 torch.zeros((), device=grads[0].device, dtype=torch.float64))
                        if torch.distributed.is_available() and torch.distributed.is_initialized():
                            torch.distributed.all_reduce(sq, op=torch.distributed.ReduceOp.SUM, group=dp_group)
                        post_norm = float(sq.sqrt().item())
                        if not math.isfinite(post_norm):
                            raise FloatingPointError(f"Non-finite post-clip gradient norm before AdamW step: {post_norm}")
                        fallback_used = False
                        if post_norm > max_gn * (1.0 + 1e-4):
                            scale = max_gn / (post_norm + 1e-6)
                            for g in grads:
                                g.detach().mul_(scale)
                            post_norm = post_norm * scale
                            fallback_used = True
                        raw_pre = getattr(ds_opt, "_global_grad_norm", None)
                        pre_norm = float(raw_pre.item() if hasattr(raw_pre, "item") else raw_pre) if raw_pre is not None else post_norm
                        trainer._last_grad_clip_audit = {
                            "max_grad_norm": max_gn,
                            "grad_norm_preclip": pre_norm,
                            "grad_norm_postclip": post_norm,
                            "grad_clip_triggered": bool(pre_norm + 1e-6 > max_gn) or fallback_used,
                            "grad_clip_safety_fallback_used": fallback_used,
                        }
                    return orig_step(*step_args, **step_kwargs)
                inner_opt.step = audited_step
                inner_opt._grl_clip_audit_wrapped = True
            return control
    trainer.add_callback(EnforceAndAuditGradClipCallback())
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_final_checkpoint()
    managed_checkpoints = config.get("checkpointing", {}).get("enabled", False)
    if managed_checkpoints:
        published = trainer.published_checkpoint or find_resume_checkpoint(
            config, output, rows_sha256=rows_hash, policy_version=args.policy_version)
        if not published:
            raise RuntimeError("Finished RL update has no published exact-resume checkpoint")
    else:
        trainer.save_model()
        published = str(output.resolve())
    trainer.save_state()
    if training_args.should_save:
        receipt = {"global_step": trainer.state.global_step,
            "optimizer_global_steps": int(getattr(trainer.model_wrapped, "global_steps", trainer.state.global_step)),
            "epoch": trainer.state.epoch, "checkpoint": published,
            "optimizer_checkpoint": published if managed_checkpoints else str((output / f"checkpoint-{trainer.state.global_step}").resolve()),
            "source_policy_version": args.policy_version, "rows_sha256": manifest["rows_sha256"]}
        pending_receipt = output / f".UPDATE_COMPLETE.{os.getpid()}.json"
        with pending_receipt.open("w") as handle:
            json.dump(receipt, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        pending_receipt.replace(output / "UPDATE_COMPLETE.json")
        if managed_checkpoints:
            # The controller still needs the previous policy pointer if it
            # crashes before committing batch COMPLETE.json. It releases these
            # protected sources only after that durable controller commit.
            prune_checkpoints(config, protected_paths=[init, args.optimizer_from, args.resume_from_checkpoint])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default=str(DEFAULT_CONFIG))
    result.add_argument("--rows", required=True)
    result.add_argument("--policy-version", required=True)
    result.add_argument("--output-dir", required=True)
    result.add_argument("--init-checkpoint")
    result.add_argument("--resume-from-checkpoint")
    result.add_argument("--optimizer-from", help="Previous completed RL update's exact-resume checkpoint; retain Adam moments without skipping new data")
    result.add_argument("--validate-only", action="store_true", help="Validate JSON rows; no torch/model/Ray import")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    config = load_config(args.config)
    if args.validate_only:
        dataset = NativeTokenDataset(args.rows, args.policy_version,
                                     reference_kl_beta=config["objective"]["reference_kl_beta"],
                                     max_seq_length=config["data"]["max_seq_length"],
                                     sampling=config["sampling"], require_sampling=True)
        if (config['objective'].get('mode') == CHANNEL_VERSION) != (dataset.loss_version == CHANNEL_VERSION):
            raise ValueError('Training objective and exported loss version differ')
        if dataset.channel_metadata and dataset.channel_metadata['config']['G_min'] != config['objective'].get('G_min', 3):
            raise ValueError('Export/trainer G_min differs')
        print(json.dumps(dataset.audit, ensure_ascii=False, indent=2))
        return
    run_training(config, args)


if __name__ == "__main__":
    main()

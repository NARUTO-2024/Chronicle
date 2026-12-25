from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from mcpmft.args import FreezeArguments, TalkerArguments
from mcpmft.data.labels import IGNORE_INDEX
from mcpmft.modeling.freeze import MODULE_PATHS, resolve_attr
from mcpmft.utils.state_dict import add_wrapper_prefix_if_absent


@dataclass
class OmniForwardOutput:
    loss: Any
    text_loss: Any | None
    audio_loss: Any | None
    logits: Any | None = None
    mixed_metrics: dict[str, Any] | None = None

class OmniTrainWrapper(nn.Module):
    def __init__(
        self,
        model,
        *,
        tokenizer,
        talker_args: TalkerArguments | None = None,
        text_loss_weight: float = 1.0,
        audio_loss_weight: float = 1.0,
        control_loss_weight: float = 1.0,
        tune_llm: bool = True,
        audio_chunk_length: int = 1,
        freeze_args: FreezeArguments | None = None,
        max_seq_length: int | None = None,
        mixed_rank_modes: list[str] | None = None,
        mixed_loss_weights: dict[str, float] | None = None,
        mixed_turn_max_seq_length: int | None = None,
        step_bucket_names: list[str] | None = None,
        step_bucket_turn_max_seq_length: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.talker_args = talker_args or TalkerArguments()
        self.text_loss_weight = text_loss_weight
        self.audio_loss_weight = audio_loss_weight
        self.control_loss_weight = control_loss_weight
        self.tune_llm = tune_llm
        self.audio_chunk_length = audio_chunk_length
        self._frozen_module_paths = _frozen_module_paths(freeze_args)
        self._ctrl_ids_cache = None
        self.max_seq_length = max_seq_length
        self.mixed_rank_modes = tuple(mixed_rank_modes) if mixed_rank_modes else None
        self.mixed_loss_weights = dict(mixed_loss_weights or {})
        self.mixed_turn_max_seq_length = mixed_turn_max_seq_length
        self.step_bucket_names = tuple(step_bucket_names) if step_bucket_names else None
        self.step_bucket_turn_max_seq_length = step_bucket_turn_max_seq_length
        self._mixed_metrics = None
        if self.mixed_rank_modes and self.step_bucket_names:
            raise ValueError("mixed_rank_modes and step_bucket_names cannot both be enabled")
        if self.mixed_rank_modes and (
            audio_loss_weight != 0 or text_loss_weight <= 0
            or set(self.mixed_loss_weights) != {"turn", "frontbrain"}
        ):
            raise ValueError("Mixed fixed-rank forward requires Thinker-only loss and both mode coefficients")
        if self.step_bucket_names and (audio_loss_weight != 0 or text_loss_weight <= 0):
            raise ValueError("Step-bucket forward requires Thinker-only loss")

    @property
    def config(self):
        # DeepSpeed and Trainer read model metadata from the top-level config.
        return self.model.config

    @property
    def generation_config(self):
        return self.model.generation_config

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state_dict = add_wrapper_prefix_if_absent(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def gradient_checkpointing_enable(self, **kwargs):
        self.model.gradient_checkpointing_enable(**kwargs)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for dotted in self._frozen_module_paths:
                module = resolve_attr(self.model, dotted)
                if module is not None:
                    module.eval()
        return self

    def forward(self, **batch):
        import torch

        mode = batch.get("training_paradigm")
        step_bucket = batch.get("step_bucket")
        step_bucket_id = batch.get("step_bucket_id")
        self._mixed_metrics = None
        max_seq_length = self.max_seq_length
        if self.mixed_rank_modes:
            from mcpmft.data.fixed_rank import check_rank_mode

            check_rank_mode(mode, self.mixed_rank_modes)
            max_seq_length = self.mixed_turn_max_seq_length if mode == "turn" else None
            if "labels" not in batch:
                raise ValueError("Every fixed-rank batch must provide labels for the shared loss collective")
        elif self.step_bucket_names:
            if not isinstance(step_bucket_id, int) or not (0 <= step_bucket_id < len(self.step_bucket_names)):
                raise ValueError(f"Invalid step_bucket_id={step_bucket_id!r} for buckets={self.step_bucket_names!r}")
            if step_bucket != self.step_bucket_names[step_bucket_id]:
                raise ValueError(f"Mismatched step_bucket={step_bucket!r} vs id={step_bucket_id!r}")
            max_seq_length = self.step_bucket_turn_max_seq_length if mode == "turn" else self.max_seq_length
            if "labels" not in batch:
                raise ValueError("Every step-bucket batch must provide labels for the shared loss collective")
        need_text = self.text_loss_weight != 0 and "labels" in batch
        need_audio = self.audio_loss_weight != 0 and "speech_segments" in batch

        inputs_embeds = self._build_inputs_embeds(batch)
        if self.mixed_rank_modes or self.step_bucket_names:
            # Some native turn trajectories have no audio. Keep every trainable
            # projector parameter in every rank's backward graph for ZeRO/DDP.
            projector_zero = inputs_embeds.new_zeros(())
            for dotted in MODULE_PATHS["audio_proj"]:
                module = resolve_attr(self.model, dotted)
                if module is not None:
                    for parameter in module.parameters():
                        if parameter.requires_grad and parameter.numel():
                            projector_zero = projector_zero + parameter.reshape(-1)[0].to(inputs_embeds.dtype) * 0.0
            inputs_embeds = inputs_embeds + projector_zero
        if max_seq_length is not None and inputs_embeds.size(1) > max_seq_length:
            from mcpmft.data.turn_prefix_limits import complete_speech_before_limit

            # The loader and audio frontend see the complete recorded trajectory.
            # Right truncation happens here, immediately before the LLM forward.
            limit = max_seq_length
            inputs_embeds = inputs_embeds[:, :limit]
            batch = dict(batch)
            for key in ('input_ids', 'labels', 'position_ids'):
                if key in batch:
                    batch[key] = batch[key][:, :limit]
            mask = batch.get('attention_mask')
            if mask is not None:
                batch['attention_mask'] = mask[..., :limit, :limit] if mask.ndim == 4 else mask[:, :limit]
            batch['speech_segments'] = complete_speech_before_limit(batch.get('speech_segments', []), limit)
        llm = self._llm()
        text_head = llm.get_output_embeddings()
        projected_text_ce = (
            need_text and self.training and torch.is_grad_enabled()
            and isinstance(text_head, nn.Linear)
        )
        output_hidden_states = need_audio or projected_text_ce
        attention_mask = batch.get("attention_mask")
        # SDPA requires the 4D additive mask to match the compute dtype.
        if attention_mask is not None and attention_mask.dim() == 4 and attention_mask.is_floating_point():
            attention_mask = attention_mask.to(inputs_embeds.dtype)
        llm_kwargs = {
            "input_ids": None,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": batch.get("position_ids"),
            "output_hidden_states": output_hidden_states,
            # Full-sequence teacher forcing does not retain incremental KV tensors.
            "use_cache": False,
        }
        if not need_text or projected_text_ce:
            # Training text CE projects bounded chunks below. Audio-only loss
            # also needs hidden states without materializing BxLxV logits.
            llm_kwargs["logits_to_keep"] = 1
        out = llm(**llm_kwargs)
        logits = out.logits

        text_loss = None
        if need_text:
            labels = batch["labels"]
            shift_labels = labels[:, 1:].contiguous()
            flat_labels = shift_labels.view(-1)
            correct_tokens = None
            track_accuracy = bool(self.mixed_rank_modes or self.step_bucket_names)
            if projected_text_ce:
                shift_hidden = out.hidden_states[-1][:, :-1, :].contiguous()
                per_tok = _projected_cross_entropy_fp32(
                    shift_hidden.view(-1, shift_hidden.size(-1)),
                    text_head,
                    flat_labels,
                    ignore_index=IGNORE_INDEX,
                    return_correct_count=track_accuracy,
                )
                if track_accuracy:
                    per_tok, correct_tokens = per_tok
            else:
                shift_logits = logits[:, :-1, :].contiguous()
                flat_logits = shift_logits.view(-1, shift_logits.size(-1))
                per_tok = _cross_entropy_fp32(
                    flat_logits, flat_labels,
                    ignore_index=IGNORE_INDEX, reduction="none",
                )
                if track_accuracy:
                    with torch.no_grad():
                        correct_tokens = ((flat_logits.argmax(-1) == flat_labels)
                                          & (flat_labels != IGNORE_INDEX)).sum()
            if self.control_loss_weight != 1.0:
                # Weighted CE emphasizes full-duplex control and boundary tokens.
                weights = torch.ones_like(per_tok)
                ctrl_ids = self._control_token_ids(labels.device)
                is_ctrl = torch.isin(flat_labels, ctrl_ids)
                weights = torch.where(is_ctrl, weights * self.control_loss_weight, weights)
                # Exclude ignored positions from the normalizer.
                valid = flat_labels != IGNORE_INDEX
                weights = weights * valid
                text_loss = self._normalize_loss_sum(
                    (per_tok * weights).sum(), weights.sum(), mode=mode,
                    valid_tokens=valid.sum(), correct_tokens=correct_tokens,
                    step_bucket_id=step_bucket_id,
                )
            else:
                text_loss = self._normalize_loss_sum(
                    per_tok.sum(), (flat_labels != IGNORE_INDEX).sum(),
                    mode=mode, correct_tokens=correct_tokens,
                    step_bucket_id=step_bucket_id,
                )

        audio_loss = None
        if need_audio:
            hidden_states = out.hidden_states[self.talker_args.tts_proj_layer]
            if self._detach_llm_for_tts():
                hidden_states = hidden_states.detach()
            audio_loss = self.build_talker_loss(hidden_states, batch["speech_segments"])

        loss = None
        if text_loss is not None:
            loss = text_loss * self.text_loss_weight
        if audio_loss is not None:
            weighted_audio = audio_loss * self.audio_loss_weight
            loss = weighted_audio if loss is None else loss + weighted_audio
        if loss is None:
            loss = logits.sum() * 0.0

        return OmniForwardOutput(
            loss=loss, text_loss=text_loss, audio_loss=audio_loss,
            logits=None if projected_text_ce else logits,
            mixed_metrics=self._mixed_metrics,
        )

    def _build_inputs_embeds(self, batch: dict[str, Any]):
        if "inputs_embeds" in batch:
            return batch["inputs_embeds"]
        has_vision = "pixel_values" in batch and "tgt_sizes" in batch and "image_bound" in batch
        has_audio = "audio_features" in batch and "audio_bounds" in batch

        # Use get_vllm_embedding only when vision inputs are present.
        if has_vision:
            inputs_embeds, _ = self.model.get_vllm_embedding(batch)
        else:
            inputs_embeds = self._llm().get_input_embeddings()(batch["input_ids"])

        if has_audio:
            if "audio_group_bounds" in batch:
                inputs_embeds = self._scatter_grouped_audio_embeddings(batch, inputs_embeds)
            else:
                inputs_embeds = self.model.get_omni_embedding(
                    batch,
                    inputs_embeds,
                    chunk_length=self.audio_chunk_length,
                )
        return inputs_embeds

    def _scatter_grouped_audio_embeddings(self, batch: dict[str, Any], inputs_embeds):
        """Encode audio groups and scatter their embeddings into unit placeholders."""
        import torch

        if "audio_streaming_group_unit_counts" in batch:
            from mcpmft.modeling.streaming_audio import encode_streaming_audio_windows

            audio_embeddings = encode_streaming_audio_windows(self.model, batch)
        else:
            audio_embeddings = self.model.get_audio_embedding(
                batch,
                chunk_length=self.audio_chunk_length,
            )
        if len(audio_embeddings) != inputs_embeds.size(0):
            raise ValueError(
                "Grouped audio embedding batch mismatch: "
                f"got {len(audio_embeddings)} sample groups for batch size {inputs_embeds.size(0)}"
            )

        group_bounds_batch = batch["audio_group_bounds"]
        if len(group_bounds_batch) != inputs_embeds.size(0):
            raise ValueError(
                "audio_group_bounds batch mismatch: "
                f"got {len(group_bounds_batch)} for batch size {inputs_embeds.size(0)}"
            )

        for batch_idx, (groups, group_bounds) in enumerate(zip(audio_embeddings, group_bounds_batch)):
            if len(groups) != len(group_bounds):
                raise ValueError(
                    "Audio group count mismatch for sample "
                    f"{batch_idx}: embeddings={len(groups)} bounds={len(group_bounds)}"
                )
            for group_idx, (group_embeds, bounds) in enumerate(zip(groups, group_bounds)):
                cursor = 0
                expected = sum(int(end) - int(start) for start, end in bounds)
                if group_embeds.size(0) != expected:
                    raise ValueError(
                        "Grouped audio embedding length mismatch for sample "
                        f"{batch_idx} group {group_idx}: encoder produced {group_embeds.size(0)} "
                        f"tokens, but target bounds require {expected}"
                    )
                for start, end in bounds:
                    start = int(start)
                    end = int(end)
                    length = end - start
                    if length <= 0:
                        continue
                    audio_indices = torch.arange(start, end, dtype=torch.long, device=inputs_embeds.device)
                    inputs_embeds[batch_idx, audio_indices] = group_embeds[
                        cursor : cursor + length
                    ].to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
                    cursor += length
        return inputs_embeds

    def _llm(self):
        return self.model.llm

    def _control_token_ids(self, device):
        """Cached tensor of full-duplex control token ids to upweight in the text CE."""
        cached = self._ctrl_ids_cache
        if cached is not None and cached.device == device:
            return cached
        import torch

        from mcpmft.tokenizer_tools import (
            CHUNK_EOS,
            INTERRUPT,
            LISTEN,
            SPEAK,
            TOOL_CALL_START,
            TURN_EOS,
        )

        ids = [
            LISTEN.token_id,
            SPEAK.token_id,
            INTERRUPT.token_id,
            TOOL_CALL_START.token_id,
            CHUNK_EOS.token_id,
            TURN_EOS.token_id,
        ]
        bc = self.tokenizer.convert_tokens_to_ids("<|backchannel|>")
        ids.append(int(bc))
        cached = torch.tensor(sorted(set(ids)), device=device, dtype=torch.long)
        self._ctrl_ids_cache = cached
        return cached

    def _tts(self):
        tts = self.model.tts
        if tts is None:
            raise RuntimeError("T2S loss requested but model.tts is not initialized")
        return tts

    def _detach_llm_for_tts(self) -> bool:
        mode = self.talker_args.detach_llm_for_tts
        if mode == "always":
            return True
        if mode == "never":
            return False
        return not self.tune_llm

    def build_talker_loss(self, llm_hidden, speech_segments: list[dict[str, Any]]):
        return self.build_duplex_unit_talker_loss(llm_hidden, speech_segments)

    def build_duplex_unit_talker_loss(self, llm_hidden, speech_segments: list[dict[str, Any]]):
        """Teacher-forced approximation of MiniCPMODuplex TTS `generate_chunk`.

        Layout per speak unit:
          [unit text/turn_eos conditions] audio_bos [this unit S3 codes]

        No talker text_eos is inserted. Segments sharing (batch_index, turn_group) are packed into
        one continuous TTS sequence so the talker KV/positions are continuous across speak units of
        the same assistant turn; different turn groups reset positions.
        """
        import torch
        import torch.nn.functional as F

        tts = self._tts()
        packed = []
        labels = []
        lengths = []

        groups: list[list[dict[str, Any]]] = []
        index: dict[tuple, int] = {}
        missing_codes: list[str] = []
        for segment in speech_segments:
            codes = segment.get("s3_codes")
            if codes is None:
                missing_codes.append(str(segment.get("audio_ref_id", "<unknown>")))
                continue
            key = (int(segment["batch_index"]), int(segment.get("turn_group", 0)))
            if key not in index:
                index[key] = len(groups)
                groups.append([])
            groups[index[key]].append(segment)
        if missing_codes:
            preview = ", ".join(missing_codes[:3])
            suffix = "..." if len(missing_codes) > 3 else ""
            raise RuntimeError(
                "Missing S3 codes for speech segment(s) while audio_loss_weight > 0: "
                f"{preview}{suffix}. Materialize them or provide turn.meta['s3_codes']."
            )

        max_talker = self.talker_args.max_talker_tokens
        audio_bos = torch.tensor([self.talker_args.audio_bos_id], device=llm_hidden.device, dtype=torch.long)
        audio_bos_emb = tts.emb_text(audio_bos)
        audio_eos_id = self.talker_args.audio_eos_id

        for group in groups:
            group = sorted(group, key=lambda s: (
                int(s.get("unit_index", 0) if s.get("unit_index") is not None else 0),
                int(s["text_token_positions"][0]) if s.get("text_token_positions") else 0,
            ))
            batch_index = int(group[0]["batch_index"])
            emb_parts: list = []
            tgt_parts: list = []
            for segment in group:
                if len(segment["text_token_positions"]) != len(segment["text_token_ids"]):
                    raise ValueError(
                        "Talker condition positions/token ids have different lengths: "
                        f"audio_ref_id={segment.get('audio_ref_id', '<unknown>')}"
                    )
                positions = torch.tensor(segment["text_token_positions"], device=llm_hidden.device, dtype=torch.long)
                if positions.numel() == 0:
                    raise ValueError(
                        "Talker supervision requires at least one thinker-token condition: "
                        f"audio_ref_id={segment.get('audio_ref_id', '<unknown>')}"
                    )
                text_ids = torch.tensor(segment["text_token_ids"], device=llm_hidden.device, dtype=torch.long)
                hidden = llm_hidden[batch_index].index_select(0, positions)
                projected = tts.projector_semantic(hidden)
                if _normalize_projected_hidden(tts):
                    projected = F.normalize(projected, p=2, dim=-1)
                cond = tts.emb_text(text_ids) + projected

                code_ids = torch.tensor(segment.get("s3_codes") or [], device=llm_hidden.device, dtype=torch.long)
                while code_ids.numel() and int(code_ids[-1].item()) == audio_eos_id:
                    code_ids = code_ids[:-1]
                if code_ids.numel() and (
                    int(code_ids.min().item()) < 0
                    or int(code_ids.max().item()) >= audio_eos_id
                ):
                    raise ValueError(
                        "S3 target contains an out-of-range or non-terminal EOS code: "
                        f"audio_ref_id={segment.get('audio_ref_id', '<unknown>')} "
                        f"valid_range=[0,{audio_eos_id - 1}]"
                    )
                predict_eos = bool(segment.get("should_predict_audio_eos", segment.get("is_turn_final", False)))

                emb_parts.append(cond)
                tgt_parts.append(torch.full((cond.size(0),), IGNORE_INDEX, device=llm_hidden.device, dtype=torch.long))

                first_code_tgt = (
                    int(code_ids[0].item())
                    if code_ids.numel()
                    else (audio_eos_id if predict_eos else IGNORE_INDEX)
                )
                emb_parts.append(audio_bos_emb)
                tgt_parts.append(torch.tensor([first_code_tgt], device=llm_hidden.device, dtype=torch.long))

                if code_ids.numel():
                    emb_parts.append(tts.emb_code[0](code_ids))
                    nxt = code_ids[1:]
                    tail = (
                        torch.tensor([audio_eos_id], device=llm_hidden.device, dtype=torch.long)
                        if predict_eos
                        else torch.tensor([IGNORE_INDEX], device=llm_hidden.device, dtype=torch.long)
                    )
                    code_tgt = torch.cat([nxt, tail])
                    tgt_parts.append(code_tgt[: code_ids.numel()])

            if not emb_parts:
                continue
            embeds = torch.cat(emb_parts, dim=0)
            target = torch.cat(tgt_parts, dim=0)
            if embeds.size(0) > max_talker:
                if self.talker_args.truncate_in_model:
                    # No padding EOS or continuation window is manufactured.
                    embeds, target = embeds[:max_talker], target[:max_talker]
                else:
                    raise ValueError(
                        "Talker target exceeds its decoder context and would be truncated: "
                        f"batch_index={batch_index} turn_group={group[0].get('turn_group', 0)} "
                        f"packed_tokens={embeds.size(0)} max_talker_tokens={max_talker}. "
                        "Reduce the packed target length; silent S3 truncation is disabled."
                    )
            packed.append(embeds)
            labels.append(target)
            lengths.append(embeds.size(0))

        if not packed:
            if self.text_loss_weight == 0:
                raise RuntimeError(
                    "Talker-only training batch has no valid assistant speech supervision. "
                    "Every selected row must serialize at least one speech target."
                )
            # Mixed S2S/tool batches can have no speech on one rank. Keep the same
            # trainable Talker parameters in the graph on every rank, without
            # inventing audio targets or skipping the global denominator reduction.
            zero = llm_hidden.sum() * 0.0
            for parameter in tts.parameters():
                if parameter.requires_grad and parameter.numel():
                    zero = zero + parameter.reshape(-1)[0] * 0.0
            return self._normalize_loss_sum(zero, llm_hidden.new_zeros(()))

        return self._run_tts_ce(llm_hidden, packed, labels, lengths)

    def _run_tts_ce(self, llm_hidden, packed, labels, lengths):
        import torch

        tts = self._tts()
        micro = self.talker_args.loss_micro_batch_size or len(packed)
        if micro < 1:
            raise ValueError('talker.loss_micro_batch_size must be non-negative')
        audio_sum = llm_hidden.sum() * 0.0
        denominator = llm_hidden.new_zeros((), dtype=torch.long)

        def forward_sum(inputs, label_tensor, attention_mask, position_ids):
            hidden = tts.model(inputs_embeds=inputs, attention_mask=attention_mask,
                               position_ids=position_ids, use_cache=False).last_hidden_state
            logits = tts.head_code[0](hidden)
            return _cross_entropy_fp32(logits.reshape(-1, logits.size(-1)),
                                       label_tensor.reshape(-1), ignore_index=IGNORE_INDEX,
                                       reduction="sum")

        for offset in range(0, len(packed), micro):
            batch = list(zip(packed[offset:offset+micro], labels[offset:offset+micro],
                             lengths[offset:offset+micro]))
            max_len = max(length for _, _, length in batch)
            inputs = llm_hidden.new_zeros((len(batch), max_len, packed[0].size(-1)))
            target = torch.full((len(batch), max_len), IGNORE_INDEX, device=llm_hidden.device, dtype=torch.long)
            mask = torch.zeros_like(target)
            positions = torch.arange(max_len, device=llm_hidden.device).unsqueeze(0).repeat(len(batch), 1)
            for index, (embeds, labels_one, length) in enumerate(batch):
                inputs[index, :length] = embeds
                target[index, :length] = labels_one
                mask[index, :length] = 1
            if self.talker_args.checkpoint_loss and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                part = checkpoint(forward_sum, inputs, target, mask, positions, use_reentrant=False)
            else:
                part = forward_sum(inputs, target, mask, positions)
            audio_sum = audio_sum + part
            denominator = denominator + (target != IGNORE_INDEX).sum()
        # One collective per rank, even when ranks have different speech counts.
        return self._normalize_loss_sum(audio_sum, denominator)

    def _normalize_loss_sum(
        self,
        loss_sum,
        denom,
        *,
        mode=None,
        valid_tokens=None,
        correct_tokens=None,
        step_bucket_id=None,
    ):
        """Normalize summed CE by the global valid-token count under DDP/DeepSpeed.

        DDP averages gradients across ranks. Returning ``local_sum * world_size / global_denom`` on
        each rank therefore gives the same gradient as a single process averaging over all valid
        tokens. Without this, each rank's local mean is weighted equally even when sequence lengths
        or control-token weights differ substantially.
        """
        import torch

        # A rank with no speech targets produces a BF16 graph-connected zero,
        # while supervised ranks get FP32 CE. All ranks must nevertheless use
        # the SAME dtype for the collective; mixing BF16 and FP32 corrupts it.
        loss_sum = loss_sum.float()
        denom = torch.as_tensor(denom, device=loss_sum.device, dtype=torch.float32)
        if self.mixed_rank_modes:
            from mcpmft.data.fixed_rank import MIXED_MODES, check_rank_mode

            check_rank_mode(mode, self.mixed_rank_modes)
            mode_index = MIXED_MODES.index(mode)
            # One identically shaped FP32 collective on EVERY rank, always in
            # [turn, frontbrain] order, regardless of local modality/token count.
            # Columns are CE numerator, weighted denominator, unweighted valid
            # targets, and unweighted correct targets. Detached counts provide audit logs
            # without another collective or affecting the gradient graph.
            global_stats = denom.detach().new_zeros((len(MIXED_MODES), 4))
            global_stats[mode_index, 0] = loss_sum.detach()
            global_stats[mode_index, 1] = denom.detach()
            global_stats[mode_index, 2] = denom.detach() if valid_tokens is None else valid_tokens
            if correct_tokens is not None:
                global_stats[mode_index, 3] = correct_tokens.detach()
            if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
                raise RuntimeError("Mixed loss normalization requires an initialized distributed process group")
            torch.distributed.all_reduce(global_stats, op=torch.distributed.ReduceOp.SUM)
            global_denoms = global_stats[:, 1]
            if (global_denoms <= 0).any():
                raise ValueError(f"Every mixed microbatch needs valid weighted targets in both modes: {global_denoms.tolist()}")
            world_size = torch.distributed.get_world_size()
            metrics = {}
            objective = loss_sum.detach().new_zeros(())
            for index, name in enumerate(MIXED_MODES):
                mode_ce = global_stats[index, 0] / global_denoms[index]
                metrics[f"mixed/{name}_text_ce"] = mode_ce
                metrics[f"mixed/{name}_weighted_tokens"] = global_denoms[index]
                metrics[f"mixed/{name}_valid_tokens"] = global_stats[index, 2]
                metrics[f"mixed/{name}_correct_tokens"] = global_stats[index, 3]
                objective = objective + mode_ce * self.mixed_loss_weights[name]
            metrics["mixed/objective"] = objective * self.text_loss_weight
            self._mixed_metrics = metrics
            return loss_sum * (world_size * self.mixed_loss_weights[mode]) / global_denoms[mode_index]
        if self.step_bucket_names:
            # One FP32 collective simultaneously computes exact global token-weighted CE,
            # global accuracy counts, and mathematically verifies all ranks share the same bucket_id.
            b_val = float(step_bucket_id)
            global_stats = denom.detach().new_zeros((6,))
            global_stats[0] = loss_sum.detach()
            global_stats[1] = denom.detach()
            global_stats[2] = denom.detach() if valid_tokens is None else valid_tokens.detach()
            if correct_tokens is not None:
                global_stats[3] = correct_tokens.detach()
            global_stats[4] = b_val
            global_stats[5] = b_val * b_val
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(global_stats, op=torch.distributed.ReduceOp.SUM)
                world_size = torch.distributed.get_world_size()
            else:
                world_size = 1
            if (
                abs(float(global_stats[4].item()) - world_size * b_val) > 1e-3
                or abs(float(global_stats[5].item()) - world_size * b_val * b_val) > 1e-3
            ):
                raise RuntimeError(
                    "Cross-rank step-bucket mismatch detected: "
                    f"local_bucket_id={step_bucket_id}, sum={global_stats[4].item()}, "
                    f"sum_sq={global_stats[5].item()}, world_size={world_size}"
                )
            global_denom = global_stats[1]
            if float(global_denom.item()) <= 0.0:
                raise ValueError(
                    f"Step-bucket microbatch has zero global valid tokens for bucket_id={step_bucket_id}"
                )
            global_ce = global_stats[0] / global_denom
            self._mixed_metrics = {
                "step_bucket/id": denom.detach().new_tensor(b_val),
                "step_bucket/ce": global_ce,
                "step_bucket/weighted_tokens": global_denom,
                "step_bucket/valid_tokens": global_stats[2],
                "step_bucket/correct_tokens": global_stats[3],
            }
            return loss_sum * world_size / global_denom
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            global_denom = denom.detach().clone()
            torch.distributed.all_reduce(global_denom, op=torch.distributed.ReduceOp.SUM)
            world_size = torch.distributed.get_world_size()
            return loss_sum * world_size / global_denom.clamp_min(1.0)
        return loss_sum / denom.clamp_min(1.0)


def _normalize_projected_hidden(tts) -> bool:
    return bool(tts.config.normalize_projected_hidden)


def _projected_cross_entropy_fp32(hidden, head, labels, *, ignore_index=-100, chunk_size=512,
                                  return_correct_count=False):
    """Checkpoint projection and CE together, never retaining full LxV logits.

    Native autograd computes each chunk's hidden/head gradients. Checkpointing
    only CE would still retain full logits and allocate their full gradient.
    Return every position's loss so caller weighting and distributed token
    normalization remain unchanged. Optional top-1 counts reuse the same chunk
    logits, detached from gradients. No mutable counters inside checkpointed
    functions: backward recomputation must not count targets twice.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if chunk_size <= 0:
        raise ValueError("text CE chunk_size must be positive")

    def project_and_score(features, targets):
        logits = head(features).float()
        losses = F.cross_entropy(
            logits, targets,
            ignore_index=ignore_index, reduction="none",
        )
        if return_correct_count:
            with torch.no_grad():
                correct = ((logits.argmax(-1) == targets) & (targets != ignore_index)).sum()
            return losses, correct
        return losses

    if hidden.shape[0] == 0:
        return project_and_score(hidden, labels)
    losses = []
    correct_counts = []
    for start in range(0, hidden.shape[0], chunk_size):
        features = hidden[start:start + chunk_size]
        targets = labels[start:start + chunk_size]
        if torch.is_grad_enabled():
            value = checkpoint(project_and_score, features, targets, use_reentrant=False)
        else:
            value = project_and_score(features, targets)
        if return_correct_count:
            value, correct = value
            correct_counts.append(correct)
        losses.append(value)
    if return_correct_count:
        return torch.cat(losses), torch.stack(correct_counts).sum()
    return torch.cat(losses)


class _ChunkedCrossEntropy(Function):
    """First-order CE with one logits-gradient buffer and bounded FP32 workspace.

    Checkpointing separate slices would make SliceBackward allocate a full LxV
    gradient for each slice. Write each softmax-minus-target slice directly into
    one buffer instead. Token/control weighting stays in the caller's graph.
    """

    @staticmethod
    def forward(ctx, logits, labels, ignore_index, chunk_size):
        import torch
        import torch.nn.functional as F

        ctx.save_for_backward(logits, labels)
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        losses = torch.empty(labels.shape, device=logits.device, dtype=torch.float32)
        for start in range(0, logits.shape[0], chunk_size):
            end = start + chunk_size
            losses[start:end] = F.cross_entropy(logits[start:end].float(), labels[start:end],
                ignore_index=ignore_index, reduction='none')
        return losses

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        import torch

        logits, labels = ctx.saved_tensors
        gradient = torch.empty_like(logits, memory_format=torch.contiguous_format)
        for start in range(0, logits.shape[0], ctx.chunk_size):
            end = start + ctx.chunk_size
            target = labels[start:end]
            valid = target != ctx.ignore_index
            probabilities = torch.softmax(logits[start:end].float(), dim=-1)
            safe_target = target.masked_fill(~valid, 0)
            probabilities.scatter_add_(1, safe_target[:, None],
                -torch.ones((target.numel(), 1), device=logits.device, dtype=torch.float32))
            probabilities.mul_(grad_output[start:end, None])
            probabilities.masked_fill_(~valid[:, None], 0.0)
            gradient[start:end].copy_(probabilities)
        return gradient, None, None, None


def _cross_entropy_fp32(logits, labels, *, chunk_size=512, **kwargs):
    """FP32 CE with bounded workspace for long, large-vocabulary sequences."""
    import torch
    import torch.nn.functional as F

    reduction = kwargs.get('reduction', 'mean')
    if (logits.ndim == 2 and logits.shape[0] > chunk_size and labels.ndim == 1
            and reduction in {'none', 'sum'}
            and set(kwargs) <= {'ignore_index', 'reduction'}):
        losses = _ChunkedCrossEntropy.apply(logits, labels, kwargs.get('ignore_index', -100), chunk_size)
        return losses if reduction == 'none' else losses.sum()
    use_autocast = logits.dtype in (torch.float16, torch.bfloat16) and (
        logits.device.type == "cuda"
        or (logits.device.type == "cpu" and logits.dtype == torch.bfloat16)
    )
    if use_autocast:
        # Short sequences can afford the FP32 autocast workspace.
        with torch.autocast(
            device_type=logits.device.type,
            dtype=logits.dtype,
        ):
            return F.cross_entropy(logits, labels, **kwargs)
    return F.cross_entropy(logits, labels, **kwargs)


def _frozen_module_paths(args: FreezeArguments | None) -> tuple[str, ...]:
    if args is None:
        return ()
    plan = {
        "vision": args.tune_vision,
        "resampler": args.tune_resampler,
        "audio_encoder": args.tune_audio_encoder,
        "audio_proj": args.tune_audio_proj,
        "llm": args.tune_llm,
        "tts_proj": args.tune_tts_proj,
        "tts_decoder": args.tune_tts_decoder,
    }
    return tuple(
        dotted
        for group, trainable in plan.items()
        if not trainable
        for dotted in MODULE_PATHS[group]
    )

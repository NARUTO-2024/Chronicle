"""Exact native-prefix embeddings into a version-pinned Qwen3 vLLM engine.

Importing this module is CPU-only and does not import torch or vLLM. The HF
frontend remains responsible for the ORIGINAL token embeddings, audio encoder,
audio projection, bounds and positions. vLLM never runs a chat template or an
audio processor here. Training continues to re-encode original audio with grads.

The engine may live in an isolated subprocess when the vendor vLLM needs a
newer Transformers package than the training/HF frontend. No global package is
installed, replaced or patched by this module.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Iterable

from .contracts import canonical_hash, prefix_fingerprint


ARCHITECTURE = "GanderRLQwen3ForCausalLM"
PLUGIN_NAME = "gander_rl_native"
PLUGIN_SITE = Path(__file__).resolve().parent / "vllm_plugin_site"
CONTRACT_VERSION = "gander-native-prefix-vllm-v1"
_registered = False


def ensure_plugin_visibility():
    """Expose project-local entry-point metadata to this process and spawn workers."""
    root = str(Path(__file__).resolve().parents[1])
    paths = [str(PLUGIN_SITE), root]
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    prior = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths + prior))
    if "VLLM_PLUGINS" in os.environ:
        names = [n.strip() for n in os.environ["VLLM_PLUGINS"].split(",") if n.strip()]
        os.environ["VLLM_PLUGINS"] = ",".join(dict.fromkeys(names + [PLUGIN_NAME]))


def register_plugin():
    """Called both explicitly and by vLLM's general-plugin loader in children."""
    global _registered
    ensure_plugin_visibility()
    if not _registered:
        from vllm import ModelRegistry

        ModelRegistry.register_model(ARCHITECTURE, "grl.vllm_native_qwen3:GanderRLQwen3ForCausalLM")
        _registered = True


def map_llm_weights(weights: Iterable):
    """Strip only the composed Thinker's LLM prefix; reject ambiguous weights."""
    seen = set()
    ignored = ("audio_projection_layer.", "audio_avg_pooler.", "apm.", "vpm.", "resampler.", "tts.")
    for name, tensor in weights:
        if name.startswith("llm."):
            target = name[4:]
            if not target or target in seen:
                raise ValueError(f"Duplicate/empty LLM checkpoint key: {name}")
            seen.add(target)
            yield target, tensor
        elif not name.startswith(ignored):
            raise ValueError(f"Unexpected non-Thinker checkpoint key: {name}")
    if not seen:
        raise ValueError("Checkpoint contains no llm.* tensors")


def qwen_config(config, checkpoint):
    """Extract all Qwen3 settings without asking AutoConfig to import MiniCPMO."""
    base_path = Path(config["model"]["model_name_or_path"]) / "config.json"
    checkpoint_path = Path(checkpoint) / "config.json"
    merged = {}
    for path in dict.fromkeys((base_path, checkpoint_path)):
        document = json.loads(path.read_text())
        nested = document.get("llm_config") or document.get("text_config")
        merged.update(copy.deepcopy(nested if isinstance(nested, dict) else document))
    required = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "intermediate_size", "vocab_size", "rms_norm_eps", "rope_theta", "max_position_embeddings")
    if any(key not in merged for key in required):
        raise ValueError("Incomplete Qwen3 configuration: " + repr([k for k in required if k not in merged]))
    # These own multimodal towers/remote-code dispatch, not Qwen3 decoder math.
    for key in list(merged):
        if key.startswith(("audio_", "tts_", "vision_", "init_")) or key in {
            "auto_map", "llm_config", "text_config", "slice_config", "slice_mode", "query_num",
            "drop_vision_last_layer", "use_image_id", "batch_vision_input", "vision_batch_size",
            "stream_input", "version", "_name_or_path", "patch_size", "scale_resolution", "tgt_sizes",
        }:
            merged.pop(key)
    merged.update(model_type="qwen3", architectures=[ARCHITECTURE])
    return merged


def checkpoint_keys(checkpoint):
    """Inspect safetensor metadata only; never load tensors or touch an accelerator."""
    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
        for name in set(mapping.values()):
            path = checkpoint / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing checkpoint shard: {path}")
        return set(mapping)
    path = checkpoint / "model.safetensors"
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Invalid safetensors header")
        size, = struct.unpack("<Q", raw)
        if size > 128 * 1024 * 1024:
            raise ValueError("Unreasonably large safetensors metadata")
        return set(json.loads(stream.read(size))) - {"__metadata__"}


def validate_checkpoint(checkpoint, decoder_config):
    keys = checkpoint_keys(checkpoint)
    required = {"llm.model.embed_tokens.weight", "llm.model.norm.weight"}
    if not decoder_config.get("tie_word_embeddings", False):
        required.add("llm.lm_head.weight")
    suffixes = ["input_layernorm.weight", "post_attention_layernorm.weight",
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
    for index in range(int(decoder_config["num_hidden_layers"])):
        required.update(f"llm.model.layers.{index}.{name}" for name in suffixes)
    if missing := required - keys:
        raise ValueError(f"Incomplete rollout LLM weights: {sorted(missing)[:8]}")
    projection = {f"audio_projection_layer.linear{i}.{kind}" for i in (1, 2) for kind in ("weight", "bias")}
    if missing := projection - keys:
        raise ValueError(f"Version-pinned audio projection is incomplete: {sorted(missing)}")
    return {"llm_tensor_count": len([k for k in keys if k.startswith("llm.")]),
            "audio_projection_tensor_count": len(projection),
            "checkpoint_key_hash": canonical_hash(sorted(keys))}


def _sampling(config):
    sampling = config.get("sampling", config)
    temp = sampling.get("temperature", 1.0)
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or float(temp) <= 0.0:
        raise ValueError("vLLM temperature must be a positive number")
    top_p = sampling.get("top_p", 1.0)
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < float(top_p) <= 1.0):
        raise ValueError("vLLM top_p must lie in (0, 1]")
    if sampling.get("top_k", 0) != 0:
        raise ValueError("vLLM top_k must be 0")
    if sampling.get("repetition_penalty", 1.0) != 1.0:
        raise ValueError("History-dependent probability penalties are forbidden")
    limit = sampling.get("max_new_tokens")
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    return sampling


def sampling_kwargs(config, seed, im_end):
    sampling = _sampling(config)
    if type(im_end) is not int or im_end < 0 or type(seed) is not int:
        raise ValueError("Explicit integer seed and native im_end ID are required")
    return dict(n=1, temperature=float(sampling.get("temperature", 1.0)),
                top_p=float(sampling.get("top_p", 1.0)), top_k=-1, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                seed=seed, max_tokens=sampling["max_new_tokens"], min_tokens=0,
                ignore_eos=True, stop_token_ids=[im_end], stop=[],
                include_stop_str_in_output=True, logprobs=1, prompt_logprobs=None,
                detokenize=False, skip_special_tokens=False, truncate_prompt_tokens=None)


def engine_kwargs(config, checkpoint, tokenizer_path, *, hf_config_path=None, **overrides):
    _sampling(config)
    allowed = {"gpu_memory_utilization", "max_num_seqs", "max_num_batched_tokens", "enforce_eager",
               "attention_config", "compilation_config", "disable_log_stats", "swap_space"}
    if unsupported := set(overrides) - allowed:
        raise ValueError(f"Cannot override the native sampling contract: {sorted(unsupported)}")
    result = dict(model=str(Path(checkpoint).resolve()), tokenizer=str(Path(tokenizer_path).resolve()),
                  skip_tokenizer_init=True, trust_remote_code=False, dtype="bfloat16",
                  tensor_parallel_size=1, distributed_executor_backend="mp",
                  max_model_len=int(config["max_seq_length"]), enable_prompt_embeds=True,
                  enable_prefix_caching=False, logprobs_mode="processed_logprobs",
                  generation_config="vllm", enforce_eager=True, max_num_seqs=8,
                  gpu_memory_utilization=0.55, attention_config={"backend": "FLASH_ATTN"},
                  seed=int(config.get("seed", 0)))
    if hf_config_path is not None:
        result["hf_config_path"] = str(hf_config_path)
    else:
        result["hf_overrides"] = qwen_config(config, checkpoint)
    result.update(overrides)
    return result


def make_prompt(inputs_embeds, prefix, policy_version):
    """Preserve the full native prefix exactly; never tokenize, truncate or rechunk."""
    import torch

    if not isinstance(inputs_embeds, torch.Tensor) or not inputs_embeds.is_floating_point():
        raise ValueError("inputs_embeds must be a floating-point tensor from the native HF frontend")
    if inputs_embeds.ndim == 3 and inputs_embeds.shape[0] == 1:
        inputs_embeds = inputs_embeds[0]
    if inputs_embeds.ndim != 2 or inputs_embeds.shape[0] != len(prefix["input_ids"]):
        raise ValueError("Embedding length must exactly equal the complete native prefix token count")
    if not len(prefix["input_ids"]) or not isinstance(policy_version, str) or not policy_version:
        raise ValueError("Empty prefix or policy version")
    if not torch.isfinite(inputs_embeds).all().item():
        raise ValueError("Non-finite native prefix embeddings")
    for start, end in prefix.get("audio_bounds", []):
        if not 0 <= int(start) < int(end) <= inputs_embeds.shape[0]:
            raise ValueError("Audio bounds are outside the native prefix")
    positions = prefix.get("position_ids")
    if positions is not None and list(positions) != list(range(inputs_embeds.shape[0])):
        raise ValueError("vLLM embeddings require the native contiguous zero-based positions")
    # EmbedsPrompt has no token IDs: the numeric embeddings already contain
    # exactly those tokens. vLLM uses positions 0..N-1. IDs remain in the RL row.
    # CPU transfer is lossless (same dtype); it avoids sharing a mutable GPU
    # allocation across vLLM subprocesses. No gradient is expected in rollout.
    embeds = inputs_embeds.detach().to(device="cpu", copy=True).contiguous()
    salt = canonical_hash({"contract": CONTRACT_VERSION, "policy_version": policy_version,
                           "prefix": prefix_fingerprint(prefix, verify_media=False)})
    return {"prompt_embeds": embeds, "cache_salt": salt}


def extract_completion(output, im_end, max_tokens):
    """Keep every emitted token, including im_end, with its true chosen logprob."""
    if hasattr(output, "outputs"):
        if len(output.outputs) != 1:
            raise ValueError("Expected exactly one completion per independently seeded request")
        output = output.outputs[0]
    tokens = list(output.token_ids)
    if not tokens or len(tokens) > max_tokens or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("Empty, over-budget or invalid vLLM token sequence")
    scores = output.logprobs
    if scores is None or len(scores) != len(tokens):
        raise ValueError("vLLM did not return a probability for every generated token")
    logprobs = []
    for token, choices in zip(tokens, scores):
        if not isinstance(choices, dict) or token not in choices:
            raise ValueError(f"Missing chosen-token behavior logprob: token={token}")
        value = choices[token]
        value = getattr(value, "logprob", value)
        value = float(value)
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError(f"Invalid chosen-token behavior logprob: {value}")
        logprobs.append(value)
    if im_end in tokens[:-1]:
        raise ValueError("Generation continued after the native assistant terminator")
    complete = tokens[-1] == im_end
    finish = getattr(output, "finish_reason", None)
    stop = getattr(output, "stop_reason", None)
    if not complete and (finish != "length" or len(tokens) != max_tokens):
        raise ValueError(f"vLLM stopped at an unapproved boundary: finish={finish}, stop={stop}")
    if complete and finish not in (None, "stop", "length"):
        raise ValueError(f"Invalid native-stop completion: {finish}")
    if complete and stop not in (None, im_end):
        raise ValueError(f"Completion reports a non-native stop condition: {stop}")
    return {"token_ids": tokens, "old_logprobs": logprobs,
            "stop_reason": "assistant_end" if complete else "max_new_tokens",
            "generation_complete": complete, "vllm_finish_reason": finish, "vllm_stop_reason": stop}


def _read_im_end(tokenizer_path):
    data = json.loads((Path(tokenizer_path) / "tokenizer_config.json").read_text())
    matches = [int(key) for key, item in data.get("added_tokens_decoder", {}).items()
               if item.get("content") == "<|im_end|>"]
    if len(matches) != 1:
        raise ValueError("Checkpoint tokenizer must expose one native im_end special token")
    return matches[0]


class NativeVLLMEngine:
    """Batch decoder only. Construct this in the isolated vLLM worker if needed."""

    def __init__(self, config, *, checkpoint, tokenizer_path, policy_version, **overrides):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", policy_version):
            raise ValueError("Unsafe policy version")
        self.config = copy.deepcopy(config)
        self.policy_version = policy_version
        self.im_end = _read_im_end(tokenizer_path)
        self.max_tokens = _sampling(config)["max_new_tokens"]
        decoder_config = qwen_config(config, checkpoint)
        self.hidden_size = int(decoder_config["hidden_size"])
        self.weight_receipt = validate_checkpoint(checkpoint, decoder_config)
        root = Path(config["run_root"]) / "vllm_native" / policy_version / "hf_config"
        root.mkdir(parents=True, exist_ok=True)
        destination = root / "config.json"
        serialized = json.dumps(decoder_config, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        # Several independent policy replicas start simultaneously. Readers must
        # not observe another replica's partially written shared config file.
        import fcntl

        with (root / "config.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if destination.exists():
                if destination.read_text() != serialized:
                    raise ValueError("Policy version already has a different decoder configuration")
            else:
                with destination.open("x") as stream:
                    stream.write(serialized)
                    stream.flush()
                    os.fsync(stream.fileno())
        ensure_plugin_visibility()
        register_plugin()
        from vllm import LLM

        self.kwargs = engine_kwargs(config, checkpoint, tokenizer_path, hf_config_path=root, **overrides)
        self.llm = LLM(**self.kwargs)

    def generate_batch(self, items):
        from vllm import SamplingParams

        if not items:
            return []
        prompts, parameters, boundaries = [], [], []
        for item in items:
            if item.get("policy_version") != self.policy_version:
                raise ValueError("Mixed policy versions in one vLLM rollout batch")
            prefix = item["prefix"]
            limit, stop = self.max_tokens, self.im_end
            if item.get('duplex_limit') is not None:
                if self.config.get('active_mode') != 'duplex':
                    raise ValueError('Duplex sampling cannot run in a turn policy pool')
                limit, stop = item['duplex_limit'], item['duplex_stop']
                if limit not in (1, 10, 2047) or stop not in (-1, 151718):
                    raise ValueError('Invalid native duplex sampling budget')
            if len(prefix["input_ids"]) + limit > int(self.config["max_seq_length"]):
                raise ValueError("Insufficient context for the complete native generation budget")
            if item["inputs_embeds"].shape[-1] != self.hidden_size:
                raise ValueError("Native embedding dimension differs from the loaded Qwen3 decoder")
            prompts.append(make_prompt(item["inputs_embeds"], prefix, self.policy_version))
            params = sampling_kwargs(self.config, item['seed'], self.im_end)
            params.update(max_tokens=limit, stop_token_ids=[] if stop == -1 else [stop])
            parameters.append(SamplingParams(**params))
            boundaries.append((stop, limit))
        outputs = self.llm.generate(prompts, parameters, use_tqdm=False)
        if len(outputs) != len(items):
            raise ValueError("vLLM returned a different number of completions from queued requests")
        return [extract_completion(output, stop, limit) for output, (stop, limit) in zip(outputs, boundaries)]

    def shutdown(self):
        core = getattr(getattr(self.llm, "llm_engine", None), "engine_core", None)
        if core is not None and callable(getattr(core, "shutdown", None)):
            core.shutdown()

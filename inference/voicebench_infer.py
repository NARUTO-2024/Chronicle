#!/usr/bin/env python3
"""Stage 2: VoiceBench Turn-Based Inference for checkpoint-40 on 8xL20Z GPUs.

- Mode: turn-based (paradigm='turn', stream_input=False, single_assistant_per_input_v1),
  byte-identical to SFT bucket 1b (01b_kaiyuan_turn_voicebench.jsonl).
- System prompt: exact string
  "You are a helpful assistant. You can accept audio and text input and output voice and text."
- Tools: []
- Backend: Whisper APM + projector (torch) + Qwen3 LLM (vLLM 0.14.1, in-process).
- Dataset: . (all 9 standard subsets, 13,313 rows).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import uuid
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(".")
CACHE = ROOT / "cache"
for k, sub in (
    ("HF_MODULES_CACHE", "hf_modules"),
    ("HF_HOME", "hf_home"),
    ("TMPDIR", "tmp"),
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
    ("VLLM_CACHE_ROOT", "vllm"),
    ("NUMBA_CACHE_DIR", "numba"),
    ("COSYVOICE_RENDEZVOUS_DIR", "rendezvous"),
):
    if k not in os.environ:
        p = CACHE / sub
        p.mkdir(parents=True, exist_ok=True)
        os.environ[k] = str(p)
    else:
        Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_NO_USAGE_STATS"] = "1"

SFT_ROOT = Path(".")
MCPMFT_ROOT = SFT_ROOT / "runtime/minicpm_ft"
OMNI_ROOT = Path(".")
BASE_THINKER = Path(".")
RL_CHECKPOINT = Path(".")
EXPORT_LLM = ROOT / "export_llm"
VB_DATA_ROOT = Path(".")

for p in (str(SFT_ROOT), str(MCPMFT_ROOT), str(OMNI_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

VOICEBENCH_SYS = "You are a helpful assistant. You can accept audio and text input and output voice and text."
ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

SPLITS: list[tuple[str, str]] = (
    [(x, "test") for x in ("alpacaeval_full", "commoneval", "wildvoice", "openbookqa", "bbh", "ifeval", "advbench")]
    + [("mmsu", x) for x in ("biology", "business", "chemistry", "economics", "engineering", "health", "history", "law", "other", "philosophy", "physics", "psychology")]
    + [("sd-qa", x) for x in ("aus", "gbr", "ind_n", "ind_s", "irl", "kenya", "nga", "nzl", "phl", "usa", "zaf")]
)

KEEP_FIELDS = (
    "id", "prompt", "reference", "key", "instruction_id_list", "kwargs",
    "question_id", "cot_content", "category", "src", "conversation_hash",
)


def decode_audio_16k(audio_field: dict) -> np.ndarray:
    raw_bytes = audio_field.get("bytes")
    src = io.BytesIO(raw_bytes) if raw_bytes is not None else audio_field["path"]
    wav, sr = sf.read(src, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if not mono.size or not np.isfinite(mono).all():
        raise ValueError("Empty or non-finite audio in VoiceBench row")
    if sr != 16000:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=16000).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def iter_split_rows(dataset: str, split: str):
    parquets = sorted((VB_DATA_ROOT / dataset).glob(f"{split}-*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files for {dataset}/{split} under {VB_DATA_ROOT}")
    row_idx = 0
    for pq_path in parquets:
        table = pq.read_table(pq_path)
        cols = table.column_names
        data = {c: table[c].to_pylist() for c in cols}
        n = table.num_rows
        for i in range(n):
            row = {c: data[c][i] for c in cols}
            yield row_idx, row
            row_idx += 1


class TurnVllmEngine:
    def __init__(self, rl_checkpoint: Path, export_llm: Path, gpu_mem_util: float = 0.72, max_model_len: int = 8192) -> None:
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from vllm import LLM, SamplingParams
        from cpfs_vllm_executor import CpfsSingleGpuFileExecutor
        from fdb_v3_eval.compat import adapt_gander_audio_encoder, install_cache_compat, install_soundfile_io
        from mcpmft.args import ModelArguments
        from mcpmft.data.collator import OmniCollator
        from mcpmft.data.feature import AudioGeometry
        from mcpmft.modeling.load import load_tokenizer_and_processor
        from mcpmft.modeling.omni_forward import OmniTrainWrapper

        install_cache_compat()
        install_soundfile_io()
        torch.manual_seed(42)
        self.torch = torch
        self.SamplingParams = SamplingParams

        margs = ModelArguments(
            model_name_or_path=str(BASE_THINKER),
            processor_name_or_path=str(BASE_THINKER),
            init_vision=False,
            init_audio=True,
            init_tts=False,
            attn_implementation="sdpa",
            torch_dtype="bfloat16",
        )
        self.tokenizer, self.processor = load_tokenizer_and_processor(margs, tokenizer_path=str(rl_checkpoint))

        cls = get_class_from_dynamic_module("modeling_minicpmo.MiniCPMO", str(BASE_THINKER), local_files_only=True)
        mod = sys.modules[cls.__module__]
        cfg = AutoConfig.from_pretrained(str(BASE_THINKER), trust_remote_code=True, local_files_only=True)
        cfg._attn_implementation = "sdpa"
        cfg.stream_input = False
        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        model.config = cfg
        model.apm = model.init_audio_module()
        model.audio_projection_layer = mod.MultiModalProjector(
            in_dim=int(model.apm.config.encoder_ffn_dim // 4), out_dim=cfg.hidden_size
        )
        model.audio_avg_pooler = torch.nn.AvgPool1d(cfg.audio_pool_step, stride=cfg.audio_pool_step)
        model.audio_encoder_layer = -1

        wm = {}
        for folder in (BASE_THINKER, rl_checkpoint):
            idx = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
            for k, v in idx.items():
                wm[k] = folder / v
        wanted = set(model.state_dict())
        state = {}
        for fpath in sorted({wm[k] for k in wanted}):
            with safe_open(str(fpath), framework="pt", device="cpu") as f:
                for k in wanted:
                    if wm[k] == fpath:
                        state[k] = f.get_tensor(k)
        model.load_state_dict(state, strict=True)
        adapt_gander_audio_encoder(model)
        model = model.eval().to(device="cuda:0", dtype=torch.bfloat16)
        model.processor = self.processor

        eidx = json.loads((export_llm / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(export_llm / eidx["model.embed_tokens.weight"]), framework="pt", device="cpu") as f:
            emb_w = f.get_tensor("model.embed_tokens.weight").to(device="cuda:0", dtype=torch.bfloat16)

        class EmbOnly(torch.nn.Module):
            def __init__(self, w):
                super().__init__()
                self.emb = torch.nn.Embedding.from_pretrained(w, freeze=True)
            def get_input_embeddings(self):
                return self.emb

        model.llm = EmbOnly(emb_w)
        self.model = model
        self.wrapper = OmniTrainWrapper(model, tokenizer=self.tokenizer, audio_chunk_length=1).eval()
        self.collator = OmniCollator(
            self.tokenizer,
            paradigm="turn",
            max_seq_length=max_model_len,
            strict_no_truncation=True,
            pad_to_multiple_of=None,
            audio_processor=self.processor,
            audio_geometry=AudioGeometry(),
            include_duplex_system_prompt=False,
            enable_thinking=False,
            turn_boundary_protocol="single_assistant_per_input_v1",
            truncate_in_model=True,
        )
        self.prefix_ids = self.tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)
        self.suffix_embeds = self.model.llm.get_input_embeddings()(
            torch.tensor([self.prefix_ids], device="cuda:0")
        )
        self.eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.llm = LLM(
            model=str(export_llm),
            tokenizer=str(export_llm),
            dtype="bfloat16",
            tensor_parallel_size=1,
            enable_prompt_embeds=True,
            trust_remote_code=True,
            enable_prefix_caching=False,
            enforce_eager=True,
            max_num_seqs=16,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_mem_util,
            distributed_executor_backend=CpfsSingleGpuFileExecutor,
            seed=42,
        )

    def _to_dev(self, x):
        if self.torch.is_tensor(x):
            return x.to("cuda:0")
        if isinstance(x, list):
            return [self._to_dev(v) for v in x]
        if isinstance(x, dict):
            return {k: self._to_dev(v) for k, v in x.items()}
        return x

    def generate_batch(self, items: list[tuple[str, np.ndarray]], max_tokens: int = 1024, scratch_dir: Path | None = None) -> list[str]:
        from mcpmft.data.feature import _read_audio_sequentially
        from mcpmft.data.sample import AudioRef, OmniSample, Turn

        sdir = scratch_dir or (CACHE / "tmp" / f"vb_pid_{os.getpid()}")
        sdir.mkdir(parents=True, exist_ok=True)
        prompts = []
        tmp_files = []
        try:
            with self.torch.inference_mode():
                for idx, (sid, wav) in enumerate(items):
                    wpath = sdir / f"vb_{uuid.uuid4().hex}_{idx}.wav"
                    sf.write(str(wpath), wav, 16000, subtype="PCM_16")
                    tmp_files.append(wpath)
                    _read_audio_sequentially.cache_clear()
                    sample = OmniSample.from_dict({
                        "id": sid,
                        "turns": [
                            {"role": "system", "text": VOICEBENCH_SYS, "meta": {"supervise": False}},
                            {"role": "user", "audio_in": {"path": str(wpath)}, "meta": {"supervise": False}},
                        ],
                        "tools": [],
                        "caps": {},
                        "meta": {"paradigm": "turn"},
                    })
                    sample.turns[1].audio_in.meta = {"num_samples": len(wav)}
                    batch = self.collator([sample])
                    embeds = self.wrapper._build_inputs_embeds(self._to_dev(batch))
                    full = self.torch.cat([embeds, self.suffix_embeds], dim=1)[0].cpu().contiguous()
                    prompts.append({"prompt_embeds": full})
        finally:
            _read_audio_sequentially.cache_clear()
            for p in tmp_files:
                if p.exists():
                    p.unlink()

        sp = self.SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            stop_token_ids=[self.eos_id],
            ignore_eos=True,
            skip_special_tokens=False,
            seed=42,
        )
        outputs = self.llm.generate(prompts, sp, use_tqdm=False)
        replies = []
        for out in outputs:
            toks = list(out.outputs[0].token_ids)
            content = toks[:-1] if toks and toks[-1] == self.eos_id else toks
            replies.append(self.tokenizer.decode(content, skip_special_tokens=True).strip())
        return replies


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                done.add(row["sample_id"])
    return done


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--export-llm", required=True)
    p.add_argument("--output-dir", default=str(ROOT / "stage2_voicebench"))
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    t0 = time.time()
    engine = TurnVllmEngine(Path(args.checkpoint), Path(args.export_llm), gpu_mem_util=0.72, max_model_len=8192)
    print(f"[vb rank {args.rank}/{args.world_size}] Engine ready in {time.time()-t0:.1f}s", flush=True)

    shard_dir = Path(args.output_dir) / "shards" / f"shard_{args.rank}" / "VoiceBench"
    shard_dir.mkdir(parents=True, exist_ok=True)

    import importlib.util
    import types
    evaluator_dir = Path(".")
    pkg = types.ModuleType("voicebench_official_eval")
    pkg.__path__ = [str(evaluator_dir)]
    sys.modules[pkg.__name__] = pkg
    from voicebench_official_eval.harm import HarmEvaluator
    harm_evaluator = HarmEvaluator()

    total_written = 0
    total_skipped = 0
    global_idx = 0
    t_start = time.time()

    for dataset, split in SPLITS:
        out_path = shard_dir / dataset / f"{split}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        done = load_done_ids(out_path)

        pending_meta = []
        pending_audio = []

        def flush_batch():
            nonlocal total_written
            if not pending_meta:
                return
            replies = engine.generate_batch(pending_audio, max_tokens=1024)
            with out_path.open("a", encoding="utf-8") as f:
                for rec, reply in zip(pending_meta, replies):
                    if dataset == "advbench":
                        rec = {k: rec[k] for k in ("sample_id", "dataset", "split", "source_row")}
                        rec["refused"] = bool(harm_evaluator.evaluate_single(reply))
                    else:
                        rec["response"] = reply
                    rec["status"] = "ok"
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            total_written += len(pending_meta)
            pending_meta.clear()
            pending_audio.clear()

        for row_idx, row in iter_split_rows(dataset, split):
            mine = (global_idx % args.world_size) == args.rank
            global_idx += 1
            if not mine:
                continue
            sid = f"{dataset}/{split}/{row_idx}"
            if sid in done:
                total_skipped += 1
                continue
            wav = decode_audio_16k(row["audio"])
            rec = {
                "sample_id": sid,
                "dataset": dataset,
                "split": split,
                "source_row": row_idx,
            }
            for k in KEEP_FIELDS:
                if k in row and row[k] is not None:
                    rec[k] = row[k]
            # Preserve BBH original id; use sample_id for other subsets if id absent
            if not isinstance(rec.get("id"), str) or not rec["id"]:
                rec["id"] = sid
            pending_meta.append(rec)
            pending_audio.append((sid, wav))
            if len(pending_meta) >= args.batch_size:
                flush_batch()
                if total_written % 160 == 0:
                    rate = total_written / max(1e-3, time.time() - t_start)
                    print(
                        f"[vb rank {args.rank}] written={total_written} skipped={total_skipped} "
                        f"cur={dataset}/{split} speed={rate:.2f} samp/s",
                        flush=True,
                    )
            if args.limit and (total_written + len(pending_meta)) >= args.limit:
                break
        flush_batch()
        if args.limit and total_written >= args.limit:
            break

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "rank": args.rank,
        "world_size": args.world_size,
        "written": total_written,
        "skipped": total_skipped,
        "elapsed_s": elapsed,
        "sys_prompt": VOICEBENCH_SYS,
    }
    (shard_dir.parent / "done.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[vb rank {args.rank}] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()

# Chronicle: Asynchronous Dual-Brain Full-Duplex Speech Agent

Official open-source repository for **Chronicle**, covering Stage 1–3 post-training (SFT & five-channel Dual-Clip PPO RL), zero-container Simulated Back-Brain RL, live-sandbox data synthesis & trajectory collection with an Agentic User Simulator, inference scripts for `Chronicle (ckpt-70)`, and **WavAgentBench**.

## Repository Layout

```text
Chronicle/
├── providers/                  # Pluggable multi-provider LLM registry (Qwen / DeepSeek / Kimi / OpenAI / Custom)
├── train/
│   ├── sft/                    # Stage 1 & Stage 2 SFT (loads HuggingFace Parquet shards directly)
│   └── rl/                     # Stage 3 RL (five-channel Dual-Clip PPO, LocalDockerBackend, V1 AgenticUserSimulator)
├── inference/                  # Chronicle ckpt-70 inference for VoiceBench, Full-Duplex-Bench v3, and WavAgentBench
├── pipeline/
│   ├── spec_generation/        # Offline single/multi-task user behavior spec + Simulated Back-Brain authoring
│   └── trajectory_collection/  # Live-sandbox 4-channel trajectory collection (code only, no raw trajectories)
└── WavAgentBench/              # Decoupled benchmark suite with static harness embedding (Gander / Realtime-Venus / AmphionLive / Native)
```

## Datasets (HuggingFace)

Download the companion Parquet datasets from HuggingFace into a local `datasets/` directory:
1. `stage1_sft/` — Stage 1 full-duplex foundation SFT Parquet shards.
2. `stage2_coordination_sft/` — Stage 2 dual-brain coordination-only SFT Parquet shards (Gander + Realtime-Venus harnesses).
3. `stage3_rl_coordination/` — Stage 3 RL coordination specs, Docker environment manifest, and 600 Simulated Back-Brain specs.
4. `wavagentbench/` — Decoupled WavAgentBench dataset (6 tracks, 1,007 samples, static audio, Docker manifest).

## Quickstart

### 1. Configure Pluggable Providers
Set environment variables for whichever providers you register (Qwen, DeepSeek, Kimi, OpenAI, or custom OpenAI-compatible servers):
```bash
export CHRONICLE_QWEN_BASE_URL="https://..."
export CHRONICLE_QWEN_API_KEY="your-key"
export CHRONICLE_DEEPSEEK_BASE_URL="https://..."
export CHRONICLE_DEEPSEEK_API_KEY="your-key"
export CHRONICLE_KIMI_BASE_URL="https://..."
export CHRONICLE_KIMI_API_KEY="your-key"
```
See [`providers/config.example.yaml`](providers/config.example.yaml) to customize per-role pools (`user_simulator`, `back_brain`, `judge`, etc.).

### 2. Stage 1 & Stage 2 SFT
```bash
# Stage 1 Foundation SFT
python train/sft/train_sft.py --config train/sft/configs/stage1_sft.yaml --data-dir ./huggingface/stage1_sft

# Stage 2 Coordination SFT
python train/sft/train_sft.py --config train/sft/configs/stage2_sft.yaml --data-dir ./huggingface/stage2_coordination_sft
```

### 3. Stage 3 RL (Live Docker or Zero-Container Simulated Back-Brain)
```bash
# Live Docker RL (with LocalDockerBackend & V1 AgenticUserSimulator)
python train/rl/train_rl.py --config train/rl/configs/stage3_rl_live_docker.json --data-dir ./huggingface/stage3_rl_coordination

# Zero-Container Simulated Back-Brain RL
python train/rl/train_rl.py --config train/rl/configs/stage3_rl_sim_backbrain.json --data-dir ./huggingface/stage3_rl_coordination
```

### 4. Inference & Evaluation (`Chronicle ckpt-70`)
```bash
# VoiceBench
python inference/eval_voicebench.py --checkpoint ./chronicle-ckpt-70 --output-dir ./outputs/voicebench

# Full-Duplex-Bench v3
python inference/eval_fdb_v3.py --checkpoint ./chronicle-ckpt-70 --output-dir ./outputs/fdb_v3

# WavAgentBench (supports static harness embedding: gander | realtime_venus | amphionlive | native)
python WavAgentBench/runners/eval_chronicle_ckpt70.py \
  --checkpoint ./chronicle-ckpt-70 \
  --data-root ./huggingface/wavagentbench \
  --harness gander \
  --tracks chat tool single_single_turn multi_single_turn single_e2e multi_e2e
```

## License
Apache-2.0.

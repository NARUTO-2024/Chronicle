# Chronicle Stage 3 RL (Five-Channel Dual-Clip PPO)

Directly loads `huggingface/stage3_rl_coordination` Parquet shards and supports both:
- **Live Docker RL** (`LocalDockerBackend` + benchmark-aligned V1 `AgenticUserSimulator`)
- **Zero-Container Simulated Back-Brain RL** (`grl/sim_backbrain_engine.py` + anti-hacking firewall)

All back-brain, user simulator, and judge calls are routed through `providers.ProviderRegistry` (Qwen / DeepSeek / Kimi / OpenAI / custom).

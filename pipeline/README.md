# Chronicle Data Synthesis & Trajectory Collection Pipeline (Code Only)

Contains the complete open-source pipeline code (without raw trajectories):
- `spec_generation/`: Offline single-task & multi-task (U/C/D) user behavior specification synthesis, two-stage verification, and zero-container Simulated Back-Brain probing/authoring/parity checks.
- `trajectory_collection/`: Live-sandbox 4-channel trajectory collector using `LocalDockerBackend`, V1 `AgenticUserSimulator`, and `providers.ProviderRegistry` (supporting heterogeneous Qwen / DeepSeek / Kimi / OpenAI / custom pools).

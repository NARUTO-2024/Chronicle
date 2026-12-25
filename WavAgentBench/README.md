# WavAgentBench (Decoupled Evaluation Code)

Decoupled benchmark codebase for **WavAgentBench**, strictly separated from the dataset (`huggingface/wavagentbench/`).

## Key Features
- **Static Harness Embedding (`harness/`)**: Preserves exact static prompt & tool schema profiles for `gander`, `realtime_venus`, `amphionlive`, and `native`.
- **Local Docker Sandbox (`env/docker_backend.py`)**: 100% local Docker execution with zero proprietary cluster dependencies.
- **V1 Agentic User Simulator (`env/agentic_user_sim.py`)**: Token-efficient agentic user simulator with live read-only container observation (`observe_environment`), append-only `/notes/noteN.txt` literal sharing, and utterance verification.
- **Included Runners**:
  - `runners/eval_chronicle_ckpt70.py`: Concrete runner for `Chronicle (ckpt-70)`.
  - `runners/templates/eval_realtime_template.py` & `eval_chat_template.py`: Clean provider-agnostic templates for plugging in any custom or third-party model.

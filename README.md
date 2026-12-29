<h1 align="center">Chronicle</h1>

<p align="center">
  <strong>A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents</strong>
</p>

<p align="center">
  Yangzhuo Li<sup>1*</sup>, Yifu Chen<sup>2*</sup>, Shengpeng Ji<sup>2*</sup>, Shangyue Jia<sup>3</sup>,<br>
  Hongchen Pan<sup>1</sup>, Changhao Pan<sup>2</sup>, Jingyu Lu<sup>2</sup>, Tianle Liang<sup>2</sup>,<br>
  Haorong Ying<sup>1</sup>, Wenrui Liu<sup>2</sup>, Sitong Cheng<sup>4</sup>, Fei Liu<sup>5</sup>,<br>
  Zhou Zhao<sup>2</sup>, Liumeng Xue<sup>3</sup>, Lin Li<sup>1†</sup>, Qingyang Hong<sup>1†</sup>
</p>

<p align="center">
  <sup>1</sup> Xiamen University &nbsp;·&nbsp; <sup>2</sup> Zhejiang University &nbsp;·&nbsp; <sup>3</sup> Nanjing University<br>
  <sup>4</sup> Hong Kong University of Science and Technology<br>
  <sup>5</sup> University of Science and Technology of China<br>
  <sup>*</sup> Equal contribution. &nbsp; <sup>†</sup> Corresponding authors.<br>
  <a href="mailto:liyangzhuo49@gmail.com">liyangzhuo49@gmail.com</a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.41890"><img src="https://img.shields.io/badge/arXiv-2612.41890-B33A3A?style=flat-square" alt="Chronicle paper on arXiv (PDF)"></a>
  <a href="https://naruto-2024.github.io/chronicle.github.io/"><img src="https://img.shields.io/badge/Project-Page-2563EB?style=flat-square" alt="Project page"></a>
  <a href="https://huggingface.co/li-Chronicle/Chronicle-Gander"><img src="https://img.shields.io/badge/Model-Chronicle--Gander-B4630C?style=flat-square" alt="Chronicle-Gander weights"></a>
  <a href="https://huggingface.co/datasets/li-Chronicle/Chronicle_stage1.2.3_dataset"><img src="https://img.shields.io/badge/Training-Data-087F68?style=flat-square" alt="Training data"></a>
  <a href="https://huggingface.co/datasets/li-Chronicle/WavAgentBench"><img src="https://img.shields.io/badge/Benchmark-WavAgentBench-5746AD?style=flat-square" alt="WavAgentBench"></a>
</p>

<p align="center">
  <a href="#wavagentbench">WavAgentBench</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#data-collection">Data collection</a> ·
  <a href="#training">Training</a> ·
  <a href="#citation">Citation</a>
</p>

**Chronicle** trains and evaluates voice agents that keep talking while they work. The full-duplex **front-brain** can answer directly, use a local tool, or delegate a longer task to the **back-brain**. A replaceable **harness** carries instructions, requests, and results between them.

## WavAgentBench

**WavAgentBench** measures whether a voice agent keeps up when a user changes a request, asks about progress, or answers a worker’s question. Its **1,007 examples** come from **15 software engineering and general task sources**.

**749 single-turn snapshots** hold the visible history fixed to compare the next reply and action. **258 end-to-end tasks** run in live sandboxes to check what the system actually accomplishes.

<p align="center">
  <a href="docs/assets/wavagentbench.png"><img src="docs/assets/wavagentbench.png" width="100%" alt="WavAgentBench has 100 chat, 90 local tool, 559 delegation, and 258 end-to-end examples. The leaderboard compares completion on the 200 single-task episodes."></a>
  <br>
  <sub>The leaderboard ranks systems on the 200 single-task end-to-end cases. A dagger marks the mean across three harnesses.</sub>
</p>

[Benchmark data](https://huggingface.co/datasets/li-Chronicle/WavAgentBench) · [Evaluation code](WavAgentBench/) · [Interactive leaderboard](https://naruto-2024.github.io/chronicle.github.io/#leaderboard)

| Track | Cases | What the agent must do |
| --- | ---: | --- |
| `chat` | 100 | Answer directly during an ongoing task. 50 cases offer only coordination tools and 50 add four or five irrelevant local tools. |
| `tool` | 90 | Use a local tool and report its result. Sources include ToolSandbox (49), OfficeBench (23), and τ²-bench (18). |
| `single_single_turn` | 500 | Handle user requests (200), responses to worker questions (200), or updates to relay to the user (100). |
| `multi_single_turn` | 59 | Route one instruction to the right task or tasks without mixing up their state. |
| `single_e2e` | 200 | Complete one task as the conversation evolves (100 Code, 100 General). |
| `multi_e2e` | 58 | Coordinate concurrent tasks and keep their results separate (33 Code, 25 General). |

The release includes **4,990 prerecorded WAV files** and a [manifest of 137 Docker images](https://huggingface.co/datasets/li-Chronicle/WavAgentBench/blob/main/docker_images.json). Evaluation examples are held out from training by sample and source task ID.

For a **front-brain comparison**, hold the harness and worker fixed. To test **harness transfer**, run the same set of front-brains under each harness. For a **system comparison**, pair each front-brain with its native harness.

## Results

With the native Gander harness, Chronicle-Gander improves single-task completion by **16.2 percentage points** and the worker-to-user relay score by **40.0 points**.

| Model | Chat | Local tool verification | Relay | Single-task delegation | Multi-task delegation | Single-task E2E | Multi-task E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gander | **80.0** | 14.4 | 45.5 | 30.2 | 7.6 | 38.5 | 6.9 |
| Chronicle-Gander | 77.5 | **30.0** | **85.5** | **68.9** | **55.5** | **54.7** | **12.1** |

All scores are percentages. The single-task delegation score covers the 400 user turns. Relay covers the other 100 worker updates. See the [paper](https://arxiv.org/pdf/2612.41890) for all models and harnesses.

## Quick start

While a worker investigates a Django migration error, the user asks whether the filename `schema.py` identifies its folder. The front-brain should explain that the filename alone gives no directory information. Calling a tool or delegating the question earns zero.

[Inspect the actual conversation and audio](https://huggingface.co/datasets/li-Chronicle/WavAgentBench/tree/main/chat/samples/qactx-06c845f4372fb1dbba3cb7f9)

Render a real WavAgentBench conversation with the Gander harness. The example runs on CPU with Python 3.10+ and needs no API keys.

```bash
git clone https://github.com/NARUTO-2024/Chronicle.git
cd Chronicle
python -m pip install -U huggingface_hub pyarrow pyyaml

hf download li-Chronicle/WavAgentBench --repo-type dataset \
  --include 'chat/samples/qactx-06c845f4372fb1dbba3cb7f9/*' --local-dir datasets/wavagentbench

python - <<'PY'
from WavAgentBench.harness import embed_sample_chat, load_profile

sample = "datasets/wavagentbench/chat/samples/qactx-06c845f4372fb1dbba3cb7f9"
turn = embed_sample_chat(sample, load_profile("gander"))
print(turn["messages"][-1]["content"])
print("Front-brain tools", [t["function"]["name"] for t in turn["tools"]])
PY
```

Switch `gander` to `realtime_venus` or `amphionlive` to compare the [tools available to the front-brain](WavAgentBench/harness/profiles/) for the same question.

<details>
<summary><strong>Read the same snapshot directly from Parquet</strong></summary>

Each track has one [Parquet file](https://huggingface.co/datasets/li-Chronicle/WavAgentBench/tree/main/data) with `id`, `subset`, and `record_json`. This example reads the first Chat record using `huggingface_hub` and `pyarrow`.

```python
import json
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    "li-Chronicle/WavAgentBench",
    "data/chat-00000-of-00001.parquet",
    repo_type="dataset",
)
row = pq.read_table(path).slice(0, 1).to_pylist()[0]
sample = json.loads(row["record_json"])
print(row["id"], sample["history"]["current_input"]["event"]["text"])
```

- **Single-turn records** contain `history`, `tools`, `audio_files`, and `checklist`. Audio paths are relative to the dataset root. Only the visible history, current input, and permitted tools go to the model. Keep the checklist and reference answer with the evaluator.
- **End-to-end records** pair a user specification with an environment and native acceptance criteria. Keep the specification private to the user simulator and reserve the criteria for verification.

</details>

## Evaluation

| Protocol | How to score |
| --- | --- |
| [Direct chat](WavAgentBench/chat/evaluate.py) | Check factual accuracy and consistency with the user persona. Any tool call or delegation scores zero. |
| [Local tool use](WavAgentBench/tool/evaluate.py) | Check the tool name, arguments, reply against the tool receipt, and persona fit. Report native environment verification separately. |
| [Delegation and relay](WavAgentBench/runners/eval_chronicle_ckpt.py) | Score the reply, persona fit, coordination action, and information transfer. For worker updates, score faithful reporting and persona fit. |
| [End-to-end](WavAgentBench/runners/eval_chronicle_e2e.py) | Report native task completion, mean turn score, and user experience (1–5). |

[Model inference](inference/) · [Harness profiles](WavAgentBench/harness/profiles/) · [Custom model templates](WavAgentBench/runners/templates/)

<details>
<summary><strong>Check chat and delegation snapshots</strong></summary>

The runners use the original sample directories, including audio and notes. From the repository root, download the chat and delegation snapshots, then check the directory counts.

```bash
hf download li-Chronicle/WavAgentBench --repo-type dataset \
  --include 'chat/samples/*' --include 'single/single_turn/samples/*' \
  --include 'multi/single_turn/samples/*' --local-dir datasets/wavagentbench

python WavAgentBench/runners/eval_chronicle_ckpt.py \
  --data-root datasets/wavagentbench --harness gander \
  --tracks chat single_single_turn multi_single_turn --dry-run
```

Expect **100, 500, and 59** sample directories. For live scoring, configure the [judge provider](providers/config.example.yaml) and replace `--dry-run` with `--endpoint http://127.0.0.1:19960` if your Omni server exposes `/generate` there.

</details>

<details>
<summary><strong>Prepare Docker and score local tools</strong></summary>

The full download includes task files and environment assets. The [Docker setup helper](WavAgentBench/env/docker_setup.py) can preview the image operations before loading custom images or pulling public images.

```bash
hf download li-Chronicle/WavAgentBench --repo-type dataset --local-dir datasets/wavagentbench
python WavAgentBench/env/docker_setup.py --data-root datasets/wavagentbench --dry-run
```

Remove `--dry-run` when ready to prepare Docker. The manifest lists 132 public and five custom images. The [tool scorer](WavAgentBench/tool/evaluate.py) reads `WavAgentBench/tool/samples`. Link this directory to the downloaded `datasets/wavagentbench/tool/samples` if needed. Supply `execution_evidence.native_matched` in the predictions JSONL to report native verification.

</details>

<details>
<summary><strong>Run one end-to-end episode</strong></summary>

Configure the [providers](providers/config.example.yaml) for the user simulator, back-brain, and judges. Start the front-brain service with an Omni `/generate` endpoint. After Docker setup, try one single-task episode using your local service URL.

```bash
python WavAgentBench/runners/eval_chronicle_e2e.py \
  --track single_e2e --harness gander --data-root datasets/wavagentbench \
  --endpoints http://127.0.0.1:19960 --providers-config providers/config.example.yaml \
  --workers 1 --limit 1 --out outputs/single-e2e.jsonl
```

Use `--tts-endpoints` to supply speech synthesis servers. Check that synthesis succeeds because the runner can fall back to text. Use `--track multi_e2e` and a separate output file for concurrent tasks.

This example checks the integration. The public runner still needs native verification for `tau3_native` and observations after cancellation to reproduce those scores.

</details>

## Data collection

**From a task to a conversation.** An [offline specification](pipeline/spec_generation/) defines what the user knows, which constraints apply, and when an interaction can happen. During [live collection](pipeline/trajectory_collection/), the user simulator observes public dialogue and permitted sandbox state through read-only tools. It decides when to speak and what to disclose. Private messages between the two brains stay hidden.

<p align="center">
  <img src="docs/assets/chronicle-in-action.png" width="100%" alt="While a worker fixes a timeout bug, the voice agent answers a question, sets a reminder, forwards a Python compatibility requirement, and asks permission to run tests.">
  <br>
  <sub>While the worker fixes a bug, the user asks a question, sets a reminder, and adds a Python compatibility requirement.</sub>
</p>

**From a conversation to a benchmark.** For a snapshot, cut the trace immediately before the front-brain responds. For a live episode, restore the initial environment and let the user simulator adapt to the new execution. A real worker request must already appear in the history of a request-response snapshot.

**Lower-cost training.** The optional [simulated back-brain](pipeline/spec_generation/sim_backbrain_author.py) tracks task state and responds to coordination calls without launching a container. WavAgentBench uses live environments for end-to-end evaluation.

## Training

| Stage | What the front-brain learns | Released data | Configuration |
| --- | --- | --- | --- |
| **1 · Foundation SFT** | Listen, speak, handle interruptions, and answer spoken questions. | [1,977,688 records](https://huggingface.co/datasets/li-Chronicle/Chronicle_stage1.2.3_dataset/tree/main/stage1) | [Stage 1](train/sft/configs/stage1_sft.yaml) |
| **2 · Mixed SFT** | Route requests, revise active tasks, and relay results across Gander and Realtime-Venus. | [30,322 coordination trajectories](https://huggingface.co/datasets/li-Chronicle/Chronicle_stage1.2.3_dataset/tree/main/stage2) | [Stage 2](train/sft/configs/stage2_sft.yaml) |
| **3 · Online RL** | Improve coordination using intermediate decisions and final task outcomes. | [360 task groups, 360 predicate graphs, 600 simulated back-brain specifications](https://huggingface.co/datasets/li-Chronicle/Chronicle_stage1.2.3_dataset/tree/main/stage3) | [Docker](train/rl/configs/stage3_rl_live_docker.json) · [Simulated](train/rl/configs/stage3_rl_sim_backbrain.json) |

Stage 2 and 3 counts cover the released coordination data. The [Chronicle-Gander weights](https://huggingface.co/li-Chronicle/Chronicle-Gander) come from Stage 3, step 70 (16.4 GB download).

```bash
hf download li-Chronicle/Chronicle-Gander --local-dir checkpoints/Chronicle-Gander
```

<details>
<summary><strong>How Predicate Graphs and Sibling Branching assign credit</strong></summary>

A Predicate Graph scores required interactions as they occur. If a task fails, Sibling Branching replays the first incorrect coordination call or argument from a saved snapshot. A teacher supplies the correction, then the front-brain continues the task. Comparing the two outcomes helps identify which decisions mattered.

![Training stages, predicate scores, and a corrected branch replayed from the first tool error](docs/assets/chronicle-training.png)

[Supervised training](train/sft/mcpmft/train/main.py) · [RL loop](train/rl/grl/run.py) · [Loss implementation](train/rl/grl/predicate_loss.py)

</details>

<details>
<summary><strong>Check the Stage 3 data without starting training</strong></summary>

Download just the three Parquet files and check the task, predicate, and simulator counts.

```bash
hf download li-Chronicle/Chronicle_stage1.2.3_dataset --repo-type dataset \
  --include 'stage3/data/*.parquet' --include 'stage3/simulated_backbrain/*.parquet' \
  --local-dir datasets/chronicle

python train/rl/train_rl.py --config train/rl/configs/stage3_rl_sim_backbrain.json \
  --data-dir datasets/chronicle/stage3 --mode simulated_backbrain --dry-run
```

This checks data loading and the provider registry. For full training, review the [dependencies](requirements.txt) and [provider settings](providers/config.example.yaml).

</details>

## Citation

```bibtex
@misc{li2026chronicle,
  title  = {{Chronicle}: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents},
  author = {Li, Yangzhuo and Chen, Yifu and Ji, Shengpeng and
            Jia, Shangyue and Pan, Hongchen and Pan, Changhao and
            Lu, Jingyu and Liang, Tianle and Ying, Haorong and
            Liu, Wenrui and Cheng, Sitong and Liu, Fei and
            Zhao, Zhou and Xue, Liumeng and Li, Lin and Hong, Qingyang},
  year   = {2026},
  eprint = {2612.41890},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url    = {https://arxiv.org/pdf/2612.41890}
}
```

## License

Chronicle is released under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Upstream tasks and environments retain their respective licenses.

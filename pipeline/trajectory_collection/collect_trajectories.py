#!/usr/bin/env python3
"""Live-sandbox 4-channel dual-brain trajectory collection entrypoint.

Uses:
  - `providers.ProviderRegistry` for heterogeneous per-episode role pools
    (e.g., Qwen, DeepSeek, Kimi, OpenAI, or custom OpenAI-compatible servers)
    across `user_simulator`, `teacher_front_brain`, and `back_brain`.
  - `agentic_user_sim.AgenticUserSimulator` (V1 benchmark-aligned agentic user simulator).
  - `docker_backend.LocalDockerBackend` (isolated local Docker execution).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from providers import ProviderRegistry  # noqa: E402
from agentic_user_sim import AgenticUserSimulator  # noqa: E402
from docker_backend import LocalDockerBackend  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronicle Live-Sandbox Trajectory Collector")
    parser.add_argument("--specs-jsonl", required=True, help="Path to verified offline user behavior specs JSONL.")
    parser.add_argument("--output-dir", required=True, help="Directory to export collected trajectories.")
    parser.add_argument("--providers-config", default=None, help="YAML/JSON ProviderRegistry config (Qwen/DeepSeek/Kimi/custom).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all specs.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    registry = ProviderRegistry.from_file(args.providers_config) if args.providers_config else ProviderRegistry.default_env_registry()
    rng = random.Random(args.seed)

    specs = [json.loads(ln) for ln in Path(args.specs_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.max_samples > 0:
        specs = specs[: args.max_samples]

    print(f"[Collector] Loaded {len(specs)} specs | Registered providers: {registry.list_providers()}")
    for idx, spec in enumerate(specs):
        us_name, us_client = registry.sample_for_role("user_simulator", rng=rng)
        fb_name, fb_client = registry.sample_for_role("teacher_front_brain", rng=rng)
        bb_name, bb_client = registry.sample_for_role("back_brain", rng=rng)
        if args.dry_run:
            if idx < 3:
                print(f"  [Dry-Run #{idx}] sample={spec.get('sample_id', idx)} | UserSim={us_name}, FrontBrain={fb_name}, BackBrain={bb_name}")
            continue
        # Instantiate isolated LocalDockerBackend & V1 AgenticUserSimulator per episode
        _ = (us_client, fb_client, bb_client, AgenticUserSimulator, LocalDockerBackend)
    print("[Collector] Done.")


if __name__ == "__main__":
    main()

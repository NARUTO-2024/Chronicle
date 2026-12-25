#!/usr/bin/env python3
"""Chronicle Stage 3 RL entrypoint (five-channel Dual-Clip PPO).

Directly loads `huggingface/stage3_rl_coordination` Parquet shards and supports:
1. Live Docker container rollouts via `LocalDockerBackend` + V1 `AgenticUserSimulator`.
2. Zero-container Simulated Back-Brain RL via `grl.sim_backbrain_engine` + V1 `AgenticUserSimulator`.
3. Pluggable multi-provider pools (Qwen / DeepSeek / Kimi / custom) via `providers.ProviderRegistry`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from provider_adapter import RLProviderPool


def load_stage3_dataset(data_dir: str | Path, mode: str) -> dict[str, list[dict]]:
    root = Path(data_dir)
    tasks_pq = next((root / "data").glob("rl_e2e_tasks-*.parquet"))
    preds_pq = next((root / "data").glob("rl_e2e_predicates-*.parquet"))
    tasks = [json.loads(x) for x in pq.read_table(tasks_pq)["record_json"].to_pylist()]
    preds = [json.loads(x) for x in pq.read_table(preds_pq)["record_json"].to_pylist()]
    bundle = {"e2e_tasks": tasks, "e2e_predicates": preds}
    if mode == "simulated_backbrain":
        sim_pq = next((root / "simulated_backbrain").glob("sim_backbrain_specs-*.parquet"))
        bundle["sim_backbrain_specs"] = [json.loads(x) for x in pq.read_table(sim_pq)["record_json"].to_pylist()]
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronicle Stage 3 RL Trainer")
    parser.add_argument("--config", required=True, help="RL JSON config (live Docker or simulated back-brain).")
    parser.add_argument("--data-dir", required=True, help="Path to huggingface/stage3_rl_coordination directory.")
    parser.add_argument("--providers-config", default=None, help="Optional YAML/JSON ProviderRegistry config.")
    parser.add_argument("--mode", choices=["live_docker", "simulated_backbrain"], default="live_docker")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset, config, and provider registry without launching training.")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    pool = RLProviderPool.from_config(args.providers_config, seed=int(cfg.get("data", {}).get("seed", 42)))
    dataset = load_stage3_dataset(args.data_dir, mode=args.mode)

    print(f"[Chronicle RL] Mode: {args.mode}")
    print(f"[Chronicle RL] Loaded {len(dataset['e2e_tasks'])} E2E tasks, {len(dataset['e2e_predicates'])} predicate graphs")
    if "sim_backbrain_specs" in dataset:
        print(f"[Chronicle RL] Loaded {len(dataset['sim_backbrain_specs'])} Simulated Back-Brain specs")
    print(f"[Chronicle RL] Registered providers: {pool.registry.list_providers()}")
    print(f"[Chronicle RL] UserSim pool: {pool.registry.list_role_pool('user_simulator')} | BackBrain pool: {pool.registry.list_role_pool('back_brain')}")

    if args.dry_run:
        print("[Chronicle RL] Dry-run check passed.")
        return

    # Hand off to core grl trainer
    from grl import run as grl_run  # type: ignore

    grl_run.main_from_config(cfg, dataset=dataset, provider_pool=pool, mode=args.mode)


if __name__ == "__main__":
    main()

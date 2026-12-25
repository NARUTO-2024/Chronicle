#!/usr/bin/env python3
"""Unified Stage 1 & Stage 2 SFT entrypoint loading HuggingFace Parquet datasets."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from parquet_dataset import export_parquet_to_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Chronicle Stage 1 or Stage 2 SFT directly from Parquet shards.")
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/stage1_sft.yaml).")
    parser.add_argument("--data-dir", required=True, help="Path to HuggingFace Parquet dataset directory.")
    parser.add_argument("--work-dir", default="./work_sft", help="Working directory for materialized index and checkpoints.")
    parser.add_argument("--nproc-per-node", type=int, default=8, help="Number of GPUs per node.")
    parser.add_argument("--dry-run", action="store_true", help="Validate Parquet loading and resolved SFT config without launching torchrun.")
    args, extra = parser.parse_known_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = work_dir / "train_records.jsonl"
    n_rows = export_parquet_to_jsonl(args.data_dir, jsonl_path)
    print(f"[Chronicle SFT] Loaded {n_rows:,} records from Parquet shards in {args.data_dir}")

    sft_root = str(Path(__file__).resolve().parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{sft_root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else sft_root

    if args.dry_run:
        cmd = [
            sys.executable,
            "-m",
            "mcpmft.cli",
            "train",
            "--config",
            args.config,
            "--train-data-path",
            str(jsonl_path),
            "--output-dir",
            str(work_dir / "checkpoints"),
            "--dry-run",
            *extra,
        ]
    else:
        cmd = [
            "torchrun",
            f"--nproc_per_node={args.nproc_per_node}",
            "-m",
            "mcpmft.cli",
            "train",
            "--config",
            args.config,
            "--train-data-path",
            str(jsonl_path),
            "--output-dir",
            str(work_dir / "checkpoints"),
            *extra,
        ]
    print("[Chronicle SFT] Launching:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()

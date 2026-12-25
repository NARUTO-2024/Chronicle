#!/usr/bin/env python3
"""Unified inference & evaluation launcher for Chronicle (ckpt-70).

Demonstrates running:
  1. VoiceBench (`--suite voicebench`)
  2. Full-Duplex-Bench v3 (`--suite fdb_v3`)
  3. WavAgentBench (`--suite wavagentbench`)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronicle ckpt-70 Evaluation Launcher")
    parser.add_argument("--suite", required=True, choices=["voicebench", "fdb_v3", "wavagentbench"])
    parser.add_argument("--checkpoint", required=True, help="Path to Chronicle ckpt-70 directory.")
    parser.add_argument("--data-root", required=True, help="Path to benchmark dataset directory.")
    parser.add_argument("--output-dir", required=True, help="Output directory for predictions and scores.")
    parser.add_argument("--harness", default="gander", choices=["gander", "realtime_venus", "amphionlive", "native"])
    args, extra = parser.parse_known_args()

    here = Path(__file__).resolve().parent
    repo_root = here.parent

    if args.suite == "voicebench":
        cmd = [sys.executable, str(here / "voicebench_infer.py"), "--checkpoint", args.checkpoint, "--data-root", args.data_root, "--output-dir", args.output_dir, *extra]
    elif args.suite == "fdb_v3":
        cmd = [sys.executable, str(here / "fdb_v3_infer.py"), "--checkpoint", args.checkpoint, "--data-root", args.data_root, "--output-dir", args.output_dir, *extra]
    else:
        cmd = [
            sys.executable,
            str(repo_root / "WavAgentBench" / "runners" / "eval_chronicle_ckpt70.py"),
            "--checkpoint",
            args.checkpoint,
            "--data-root",
            args.data_root,
            "--output-dir",
            args.output_dir,
            "--harness",
            args.harness,
            *extra,
        ]

    print("[Chronicle Inference] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

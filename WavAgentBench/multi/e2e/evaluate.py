#!/usr/bin/env python3
"""Unified Harness-Agnostic Turn Evaluator for WavAgentBench / multi / e2e.

Reuses the exact same 4-mode single-step turn evaluator as `single/e2e/evaluate.py`:
  - USER turn     -> `user_delegation` (4D)
  - CHITCHAT turn -> `chat`            (3D)
  - BACKEND turn  -> `backend_return`  (2D)
Docker task completion and User Simulator UX are harness-independent.
"""
from __future__ import annotations

import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from single.e2e.evaluate import evaluate_e2e_turn, main  # noqa: E402

__all__ = ["evaluate_e2e_turn", "main"]

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Unified Harness-Agnostic Evaluator for WavAgentBench / single / single_turn.

Automatically selects the unified mode per sample:
  - `requests` / `interactions` -> `user_delegation` (4D: output_mode, delegation_content, reply_quality, persona_consistency)
  - `chitchat`                  -> `chat`            (3D: output_mode, reply_quality, persona_consistency)
  - `backend_returns`           -> `backend_return`  (2D: reply_quality, persona_consistency)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from harness import build_judge_request, call_judge_llm, load_profile, load_sample, validate_verdict


def resolve_evaluator_mode(sample_dir: str | Path) -> str:
    sample = load_sample(sample_dir)
    split = sample["split"]
    if split == "backend_returns" or sample["current_input"].get("trigger_type") == "backend":
        return "backend_return"
    if split == "chitchat":
        return "chat"
    return "user_delegation"


def evaluate_prediction(
    sample_dir: str | Path,
    harness_name: str,
    frontend_response: Mapping[str, Any],
    *,
    api_url: str,
    api_key: str,
    judge_model: str = "gpt-6.2-sol",
) -> dict[str, Any]:
    profile = load_profile(harness_name)
    mode = resolve_evaluator_mode(sample_dir)
    messages, packet = build_judge_request(sample_dir, profile, frontend_response, evaluator_mode=mode)
    raw = call_judge_llm(messages, api_url=api_url, api_key=api_key, model=judge_model)
    verdict = validate_verdict(raw, mode)
    return {
        "sample_id": packet["sample_id"],
        "split": packet["split"],
        "evaluator_mode": mode,
        "harness_id": profile.id,
        "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate predictions JSONL on WavAgentBench / single / single_turn")
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", os.environ.get("JUDGE_API_URL", "https://api.openai.com/v1")))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", os.environ.get("JUDGE_API_KEY", "")))
    ap.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-6.2-sol"))
    args = ap.parse_args()

    samples_dir = Path(__file__).resolve().parent / "samples"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    by_mode: dict[str, dict[str, int]] = {}
    with open(args.predictions, encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            res = evaluate_prediction(
                samples_dir / row["sample_id"],
                args.harness,
                row["frontend_response"],
                api_url=args.api_url,
                api_key=args.api_key,
                judge_model=args.judge_model,
            )
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            m = res["evaluator_mode"]
            st = by_mode.setdefault(m, {"n": 0, "pass": 0})
            st["n"] += 1
            st["pass"] += res["verdict"]["score"]
            for it in res["verdict"]["items"]:
                st[it["id"]] = st.get(it["id"], 0) + it["score"]

    for m, st in sorted(by_mode.items()):
        n = max(1, st["n"])
        dims = " ".join(f"{k}={v/n:.1%}" for k, v in st.items() if k not in ("n", "pass"))
        print(f"[single/single_turn | {args.harness} | {m}] n={st['n']} {dims} pass={st['pass']/n:.1%}")


if __name__ == "__main__":
    main()

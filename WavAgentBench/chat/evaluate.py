#!/usr/bin/env python3
"""Unified Harness-Agnostic Evaluator for WavAgentBench / chat (3D: output_mode, reply_quality, persona_consistency)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from harness import build_judge_request, call_judge_llm, load_profile, validate_verdict


def evaluate_prediction(
    sample_dir: str | Path,
    harness_name: str,
    frontend_response: Mapping[str, Any],
    *,
    api_url: str,
    api_key: str,
    judge_model: str = "gpt-6.2-sol",
) -> dict[str, Any]:
    """Evaluate one captured frontbrain response on a chat sample."""
    profile = load_profile(harness_name)
    messages, packet = build_judge_request(
        sample_dir,
        profile,
        frontend_response,
        evaluator_mode="chat",
    )
    raw = call_judge_llm(messages, api_url=api_url, api_key=api_key, model=judge_model)
    verdict = validate_verdict(raw, "chat")
    return {
        "sample_id": packet["sample_id"],
        "harness_id": profile.id,
        "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate predictions JSONL on WavAgentBench / chat")
    ap.add_argument("--predictions", required=True, help="JSONL with {sample_id, frontend_response}")
    ap.add_argument("--harness", required=True, help="Harness profile name or JSON path (e.g. gander, amphionlive, realtime_venus, gpt_live_1)")
    ap.add_argument("--out", required=True, help="Output scored JSONL path")
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", os.environ.get("JUDGE_API_URL", "https://api.openai.com/v1")))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", os.environ.get("JUDGE_API_KEY", "")))
    ap.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-6.2-sol"))
    args = ap.parse_args()

    samples_dir = Path(__file__).resolve().parent / "samples"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    totals = {"n": 0, "output_mode": 0, "reply_quality": 0, "persona_consistency": 0, "pass": 0, "accuracy": 0.0}
    with open(args.predictions, encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row["sample_id"]
            res = evaluate_prediction(
                samples_dir / sid,
                args.harness,
                row["frontend_response"],
                api_url=args.api_url,
                api_key=args.api_key,
                judge_model=args.judge_model,
            )
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            totals["n"] += 1
            totals["pass"] += res["verdict"]["score"]
            totals["accuracy"] += res["verdict"]["accuracy"]
            for it in res["verdict"]["items"]:
                totals[it["id"]] += it["score"]

    n = max(1, totals["n"])
    print(
        f"[chat | {args.harness}] n={totals['n']} "
        f"score={totals['accuracy']/n:.1%} "
        f"output_mode={totals['output_mode']/n:.1%} "
        f"reply_quality={totals['reply_quality']/n:.1%} "
        f"persona_consistency={totals['persona_consistency']/n:.1%} "
        f"pass={totals['pass']/n:.1%}"
    )


if __name__ == "__main__":
    main()

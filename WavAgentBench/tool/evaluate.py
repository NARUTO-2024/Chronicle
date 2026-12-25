#!/usr/bin/env python3
"""Unified Harness-Agnostic Evaluator for WavAgentBench / tool.

Scores 4D unified checklist (output_mode, delegation_content, reply_quality, persona_consistency)
and reports Docker native acceptance (`native_matched`) separately when execution evidence is attached.
Harnesses with `business_tool_placement == "none"` (e.g. `gpt_live_1`) are cleanly marked N/A.
"""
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
    execution_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    profile = load_profile(harness_name)
    if profile.business_tool_placement == "none":
        return {
            "sample_id": Path(sample_dir).name,
            "harness_id": profile.id,
            "not_applicable": True,
            "reason": f"Harness {profile.id!r} has business_tool_placement='none' (frontbrain cannot mount custom business tools).",
        }
    messages, packet = build_judge_request(
        sample_dir,
        profile,
        frontend_response,
        evaluator_mode="tool",
        execution_evidence=execution_evidence,
    )
    raw = call_judge_llm(messages, api_url=api_url, api_key=api_key, model=judge_model)
    verdict = validate_verdict(raw, "tool")
    out: dict[str, Any] = {
        "sample_id": packet["sample_id"],
        "harness_id": profile.id,
        "verdict": verdict,
    }
    if execution_evidence is not None and "native_matched" in execution_evidence:
        out["native_matched"] = bool(execution_evidence["native_matched"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate predictions JSONL on WavAgentBench / tool")
    ap.add_argument("--predictions", required=True, help="JSONL with {sample_id, frontend_response, execution_evidence?}")
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", default=os.environ.get("OPENAI_BASE_URL", os.environ.get("JUDGE_API_URL", "https://api.openai.com/v1")))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", os.environ.get("JUDGE_API_KEY", "")))
    ap.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-6.2-sol"))
    args = ap.parse_args()

    samples_dir = Path(__file__).resolve().parent / "samples"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    totals = {"n": 0, "native_n": 0, "native_ok": 0, "output_mode": 0, "delegation_content": 0, "reply_quality": 0, "persona_consistency": 0, "accuracy": 0.0}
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
                execution_evidence=row.get("execution_evidence"),
            )
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            if res.get("not_applicable"):
                continue
            totals["n"] += 1
            totals["accuracy"] += res["verdict"]["accuracy"]
            if "native_matched" in res:
                totals["native_n"] += 1
                totals["native_ok"] += int(res["native_matched"])
            for it in res["verdict"]["items"]:
                totals[it["id"]] += it["score"]

    n = max(1, totals["n"])
    nat = f"native={totals['native_ok']/totals['native_n']:.1%} " if totals["native_n"] else ""
    print(
        f"[tool | {args.harness}] n={totals['n']} {nat}"
        f"score={totals['accuracy']/n:.1%} "
        f"output_mode={totals['output_mode']/n:.1%} "
        f"delegation_content={totals['delegation_content']/n:.1%} "
        f"reply_quality={totals['reply_quality']/n:.1%} "
        f"persona_consistency={totals['persona_consistency']/n:.1%}"
    )


if __name__ == "__main__":
    main()

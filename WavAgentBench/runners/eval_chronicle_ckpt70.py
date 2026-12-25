#!/usr/bin/env python3
"""Executable WavAgentBench evaluation runner for Chronicle (ckpt-70 / local Omni server).

Supports decoupled data loading from `huggingface/wavagentbench/`, full static
harness embedding (`gander`, `realtime_venus`, `amphionlive`), pluggable judge
& user-simulator providers via `providers.ProviderRegistry`, V1
`AgenticUserSimulator`, and `LocalDockerBackend`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_WAB_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WAB_ROOT.parent
for p in (str(_WAB_ROOT), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from harness import (  # noqa: E402
    build_judge_request,
    embed_sample_chat,
    load_profile,
    load_sample,
    validate_verdict,
)
from env import AgenticUserSimulator, LocalDockerBackend  # noqa: E402
from providers import ProviderRegistry  # noqa: E402

TRACK_TO_SUBDIR = {
    "chat": "chat",
    "tool": "tool",
    "single_single_turn": "single/single_turn",
    "multi_single_turn": "multi/single_turn",
    "single_e2e": "single/e2e",
    "multi_e2e": "multi/e2e",
}


def build_omni_payload(chat_pay: dict[str, Any], harness_id: str) -> dict[str, Any]:
    """Convert `embed_sample_chat()` output into local Omni vLLM `/generate` payload."""
    msgs = chat_pay["messages"]
    audio_map = chat_pay.get("audio_by_message_index") or {}
    turns: list[dict[str, Any]] = []
    for idx, m in enumerate(msgs):
        role = m.get("role", "user")
        content = m.get("content") or ""
        if role == "system":
            turns.append({"role": "system", "text": str(content), "meta": {"supervise": False}})
        elif role == "user":
            if idx in audio_map and Path(audio_map[idx]).is_file():
                turns.append(
                    {
                        "role": "user",
                        "audio_in": {"path": str(audio_map[idx])},
                        "fallback_text": str(content),
                        "meta": {"supervise": False},
                    }
                )
            else:
                turns.append({"role": "user", "text": str(content), "meta": {"supervise": False}})
        elif role == "assistant":
            txt = str(content)
            tcs = m.get("tool_calls") or []
            if tcs:
                blocks = []
                for tc in tcs:
                    fn = tc.get("function") or tc
                    raw_args = fn.get("arguments", "{}")
                    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    blocks.append(f"<tool_call>\n{json.dumps({'name': fn.get('name', ''), 'arguments': args_obj}, ensure_ascii=False)}\n</tool_call>")
                txt = (txt + "\n" if txt else "") + "\n".join(blocks)
            turns.append({"role": "assistant", "text": txt, "meta": {"supervise": False}})
        else:
            omni_role = "user" if harness_id == "realtime_venus" else "tool"
            turns.append({"role": omni_role, "text": str(content), "meta": {"supervise": False}})
    return {
        "id": chat_pay.get("sample_id", "sample"),
        "turns": turns,
        "tools": chat_pay.get("tools") or [],
        "meta": {"paradigm": "turn", "harness_id": harness_id},
    }


def call_local_omni(endpoint: str, payload: dict[str, Any], max_tokens: int = 1024, timeout: float = 180.0) -> dict[str, Any]:
    body = json.dumps({"payload": payload, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _infer_eval_mode(track: str, sample: dict[str, Any]) -> str:
    if track == "chat":
        return "chat"
    if track == "tool":
        return "tool"
    ck = sample.get("checklist") or {}
    fb = ck.get("frontbrain_behavior") if isinstance(ck, dict) else {}
    bid = str((fb or {}).get("behavior_id") or "")
    if "backend" in str(sample.get("sample_id") or "") or bid.startswith("backend_"):
        return "backend_return"
    return "user_delegation"


def eval_single_turn_sample(
    sample_dir: Path,
    *,
    track: str,
    profile: Any,
    endpoint: str,
    judge_client: Any,
) -> dict[str, Any]:
    t0 = time.time()
    sample = load_sample(sample_dir)
    eval_mode = _infer_eval_mode(track, sample)
    chat_pay = embed_sample_chat(sample_dir, profile)
    omni_pay = build_omni_payload(chat_pay, profile.id)
    gen = call_local_omni(endpoint, omni_pay)

    public_reply = str(gen.get("public_reply") or gen.get("raw_text") or "")
    tool_calls = gen.get("tool_calls") or []
    frontend_response = {
        "public_reply": public_reply,
        "tool_calls": tool_calls,
        "raw_text": str(gen.get("raw_text") or ""),
    }
    req_msgs, _packet = build_judge_request(
        sample_dir,
        profile,
        frontend_response,
        evaluator_mode=eval_mode,
    )
    resp = judge_client.chat(
        req_msgs,
        temperature=0.0,
        max_tokens=1024,
        response_format={"type": "json_object"},
        extra_body={"enable_thinking": False},
    )
    raw_verdict = resp.choices[0].message.content or "{}"
    verdict = validate_verdict(raw_verdict, evaluator_mode=eval_mode)
    return {
        "sample_id": sample_dir.name,
        "track": track,
        "evaluator_mode": eval_mode,
        "harness_id": profile.id,
        "public_reply": public_reply,
        "tool_calls": tool_calls,
        "verdict": verdict,
        "latency_s": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Chronicle ckpt-70 (or local Omni server) on decoupled WavAgentBench.")
    parser.add_argument("--checkpoint", default="", help="Path to Chronicle ckpt-70 checkpoint (informational when using --endpoint).")
    parser.add_argument("--endpoint", default="", help="Local Omni HTTP endpoint (e.g., http://127.0.0.1:19960) for live inference.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to decoupled huggingface/wavagentbench dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/wavagentbench_ckpt70"))
    parser.add_argument("--harness", default="gander", choices=["gander", "realtime_venus", "amphionlive"])
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=["chat", "single_single_turn", "multi_single_turn"],
        choices=list(TRACK_TO_SUBDIR.keys()),
    )
    parser.add_argument("--limit", type=int, default=0, help="Max samples per track (0 = all).")
    parser.add_argument("--providers-config", default=None, help="YAML/JSON ProviderRegistry config for judge/back-brain/user-sim.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    profile = load_profile(args.harness)
    registry = ProviderRegistry.from_file(args.providers_config) if args.providers_config else ProviderRegistry.default_env_registry()

    print(f"[WavAgentBench ckpt-70] Harness: {args.harness} | DataRoot: {args.data_root}")
    print(f"[WavAgentBench ckpt-70] Providers: {registry.list_providers()} | Env: {LocalDockerBackend.__name__}, {AgenticUserSimulator.__name__}")

    if args.dry_run:
        for track in args.tracks:
            sdir = args.data_root / TRACK_TO_SUBDIR[track] / "samples"
            cnt = sum(1 for p in sdir.iterdir() if p.is_dir()) if sdir.is_dir() else 0
            print(f"  [dry-run] track={track} sample_dirs={cnt}")
        print("[WavAgentBench ckpt-70] Dry-run passed.")
        return

    if not args.endpoint:
        raise SystemExit("--endpoint http://host:port is required for live evaluation (or pass --dry-run).")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    judge_name, judge_client = registry.sample_for_role("judge")
    print(f"[WavAgentBench ckpt-70] Live endpoint={args.endpoint} | Judge provider={judge_name}")

    for track in args.tracks:
        if track not in ("chat", "single_single_turn", "multi_single_turn"):
            print(f"  [skip] track={track}: use live Docker E2E/tool runner with docker_setup.py")
            continue
        samples_root = args.data_root / TRACK_TO_SUBDIR[track] / "samples"
        sdirs = sorted(p for p in samples_root.iterdir() if p.is_dir())
        if args.limit > 0:
            sdirs = sdirs[: args.limit]
        out_p = args.output_dir / f"{track}.jsonl"
        scores = []
        with out_p.open("w", encoding="utf-8") as f:
            for sdir in sdirs:
                rec = eval_single_turn_sample(sdir, track=track, profile=profile, endpoint=args.endpoint, judge_client=judge_client)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                acc = float((rec.get("verdict") or {}).get("accuracy") or 0.0)
                scores.append(acc)
                print(f"  [{track}] {sdir.name}: acc={acc:.2f} lat={rec['latency_s']}s reply={rec['public_reply'][:60]!r}", flush=True)
        mean_acc = sum(scores) / max(1, len(scores)) * 100.0
        print(f"==> Track '{track}' ({len(scores)} samples): accuracy = {mean_acc:.1f}%", flush=True)


if __name__ == "__main__":
    main()

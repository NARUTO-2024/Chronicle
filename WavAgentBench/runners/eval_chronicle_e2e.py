#!/usr/bin/env python3
"""Open-source WavAgentBench End-to-End (Single-Task & Multi-Task) Runner for Chronicle.

Features:
  - Fully decoupled dataset loading (`--data-root ./huggingface/wavagentbench`).
  - Full static harness embedding (`gander`, `realtime_venus`, `amphionlive`).
  - Unified V1 `AgenticUserSimulator` for BOTH Single-Task E2E and Multi-Task E2E
    (supports live read-only container observation + `/notes/noteN.txt` literal sharing).
  - Pluggable multi-provider LLM registry (`providers.ProviderRegistry`) for
    `user_simulator`, `back_brain`, `judge`, and `ux_judge`.
  - Default `LocalDockerBackend` with optional `--backend-factory module:func` plugin
    for custom container orchestrators.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

_WAB_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _WAB_ROOT.parent
for _p in (str(_WAB_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env import AgenticUserSimulator, E2ESandbox, LocalDockerBackend  # noqa: E402
from harness import load_profile  # noqa: E402
from providers import ProviderRegistry  # noqa: E402
from single.e2e.evaluate import (  # noqa: E402
    OnlineExperienceEvaluator,
    TwoStageTurnEvaluator,
    summarize_e2e_episode,
    verify_cancellation_evidence,
)


def _load_backend(factory_spec: str | None) -> Any:
    if not factory_spec:
        return LocalDockerBackend()
    mod_name, fn_name = factory_spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    return getattr(mod, fn_name)()


def _call_local_omni_ep(endpoint: str, payload: dict[str, Any], max_tokens: int = 1024, timeout: float = 180.0) -> dict[str, Any]:
    body = json.dumps({"payload": payload, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _synthesize_wav_optional(text: str, out_wav: Path, tts_endpoints: list[str], rr_idx: int) -> Path | None:
    if not tts_endpoints:
        return None
    ep = tts_endpoints[rr_idx % len(tts_endpoints)].rstrip("/")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(
        {
            "text": text,
            "destination": str(out_wav),
            "voice_key": "default",
            "utterance_id": out_wav.stem,
        }
    ).encode("utf-8")
    req = urllib.request.Request(f"{ep}/synthesize", data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        if out_wav.is_file() and out_wav.stat().st_size > 100:
            return out_wav
        if raw and raw[:4] == b"RIFF":
            out_wav.write_bytes(raw)
            return out_wav
        return None
    except Exception:
        return None


def _run_backbrain_turn(
    *,
    sandbox: Any,
    bb_client: Any,
    task_instruction: str,
    bb_history: list[dict[str, Any]],
    max_steps: int = 12,
) -> tuple[str, dict[str, int]]:
    """Run an agentic back-brain inside the isolated container sandbox."""
    if not bb_history:
        bb_history.append(
            {
                "role": "system",
                "content": (
                    "You are the asynchronous back-brain agent executing tasks inside an isolated container. "
                    "Use `bash` to inspect files, edit code, run tests, or query services. "
                    "When finished or blocked on missing user information, respond concisely with the result."
                ),
            }
        )
    bb_history.append({"role": "user", "content": task_instruction})
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a bash command inside the task container.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]
    usage = {"prompt": 0, "completion": 0, "total": 0}
    final_text = ""
    for _ in range(max_steps):
        resp = bb_client.chat(bb_history, tools=tools, temperature=0.2, max_tokens=2048, extra_body={"enable_thinking": False})
        u = getattr(resp, "usage", None)
        if u:
            usage["prompt"] += int(getattr(u, "prompt_tokens", 0) or 0)
            usage["completion"] += int(getattr(u, "completion_tokens", 0) or 0)
            usage["total"] += int(getattr(u, "total_tokens", 0) or 0)
        msg = resp.choices[0].message
        content = msg.content or ""
        tcs = getattr(msg, "tool_calls", None) or []
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
        if tcs:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tcs
            ]
        bb_history.append(assistant_entry)
        if not tcs:
            final_text = content
            break
        for tc in tcs:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            cmd = str(args.get("command") or "")
            if sandbox is not None and cmd:
                try:
                    cid = getattr(sandbox, "container_id", None)
                    if cid and hasattr(sandbox, "backend"):
                        res = sandbox.backend.exec(cid, ["bash", "-lc", cmd], timeout=60)
                        tool_out = f"[exit={res.returncode}]\n{(res.stdout + res.stderr)[:4000]}"
                    else:
                        tool_out = "[no_container]"
                except Exception as exc:
                    tool_out = f"[exec_error] {exc}"
            else:
                tool_out = "[no_sandbox]"
            bb_history.append({"role": "tool", "tool_call_id": tc.id, "content": tool_out})
    return final_text or "Task step completed.", usage


def run_one_episode(
    sample_dir: Path,
    *,
    track: str,
    profile: Any,
    endpoints: list[str],
    tts_endpoints: list[str],
    registry: ProviderRegistry,
    backend: Any,
    work_base: Path,
    max_user_turns: int = 10,
    rr_state: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    sid = sample_dir.name
    work_dir = work_base / f"{track}_{profile.id}_{sid}_{uuid.uuid4().hex[:6]}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Resolve providers cleanly via ProviderRegistry
    _, us_client = registry.sample_for_role("user_simulator")
    _, bb_client = registry.sample_for_role("back_brain")
    _, judge_client = registry.sample_for_role("judge")
    ux_role = "ux_judge" if registry.list_role_pool("ux_judge") else "judge"
    _, ux_client = registry.sample_for_role(ux_role)

    us_spec = us_client.spec
    j_spec = judge_client.spec
    ux_spec = ux_client.spec

    sandbox: Any = None
    if track == "single_e2e":
        sandbox = E2ESandbox(backend, sample_dir)
        arch_id = str(sandbox.task_spec.get("archive_id") or "")
        sandbox.init_env(extra_env={"WAVAGENT_OCI_ARCHIVE_ID": arch_id} if arch_id else None)
    else:
        env_decl = json.loads((sample_dir / "environment.json").read_text(encoding="utf-8"))
        if str(env_decl.get("kind")) != "tau3_native":
            sandbox = E2ESandbox(backend, sample_dir)
            arch_id = str(sandbox.task_spec.get("archive_id") or "")
            sandbox.init_env(extra_env={"WAVAGENT_OCI_ARCHIVE_ID": arch_id} if arch_id else None)

    try:
        user_sim = AgenticUserSimulator(
            sample_dir,
            sandbox=sandbox,
            api_key=us_spec.resolve_api_key(),
            api_url=us_spec.resolve_base_url(),
            model=us_spec.model,
        )
        j_url = j_spec.resolve_base_url().rstrip("/") + "/chat/completions"
        ux_url = ux_spec.resolve_base_url().rstrip("/") + "/chat/completions"
        cls_name = registry.list_role_pool("classifier")[0] if registry.list_role_pool("classifier") else us_name
        cls_spec = registry.get_spec(cls_name)
        cls_url = cls_spec.resolve_base_url().rstrip("/") + "/chat/completions"
        ux_eval = OnlineExperienceEvaluator(
            api_url=ux_url,
            api_key=ux_spec.resolve_api_key(),
            judge_model=ux_spec.model,
            classify_model=cls_spec.model,
            classify_api_url=cls_url,
            classify_api_key=cls_spec.resolve_api_key(),
        )
        turn_eval = TwoStageTurnEvaluator(
            profile.id,
            api_url=j_url,
            api_key=j_spec.resolve_api_key(),
            judge_model=j_spec.model,
            classify_model=cls_spec.model,
            classify_api_url=cls_url,
            classify_api_key=cls_spec.resolve_api_key(),
        )

        fe_turns: list[dict[str, Any]] = [{"role": "system", "text": profile.combined_base_prompt, "meta": {"supervise": False}}]
        harness_tools = list(profile.harness_tools)
        public_dialogue: list[dict[str, str]] = []
        causal_turns: list[dict[str, Any]] = []
        ux_records: list[dict[str, Any]] = []
        bb_history: list[dict[str, Any]] = []
        bb_tokens = {"prompt": 0, "completion": 0, "total": 0}
        active_tasks: dict[str, str] = {}
        turn_index = 0

        for _ in range(max_user_turns):
            sim_res = user_sim.step(
                public_dialogue,
                active_tasks=[{"task_id": k, "description": v} for k, v in active_tasks.items()],
            )
            action = str(sim_res.get("action") or "end").lower()
            utterance = str(sim_res.get("utterance") or "").strip()
            if action == "end" or not utterance:
                break

            with rr_state["lock"]:
                seq = rr_state["idx"]
                rr_state["idx"] += 1
            ep = endpoints[seq % len(endpoints)]
            wav_p = _synthesize_wav_optional(utterance, work_dir / f"u_{seq}.wav", tts_endpoints, seq)
            if wav_p is not None:
                fe_turns.append({"role": "user", "audio_in": {"path": str(wav_p)}, "fallback_text": utterance, "meta": {"supervise": False}})
            else:
                fe_turns.append({"role": "user", "text": utterance, "meta": {"supervise": False}})

            gen = _call_local_omni_ep(
                ep,
                {"id": sid, "turns": fe_turns, "tools": harness_tools, "meta": {"paradigm": "turn", "harness_id": profile.id}},
            )
            pub_reply = str(gen.get("public_reply") or gen.get("raw_text") or "").strip()
            tcs = gen.get("tool_calls") or []
            fe_turns.append({"role": "assistant", "text": str(gen.get("raw_text") or pub_reply), "meta": {"supervise": False}})

            hist_snap = list(public_dialogue)
            public_dialogue.append({"role": "user", "content": utterance})
            if pub_reply:
                public_dialogue.append({"role": "assistant", "content": pub_reply})

            turn_index += 1
            causal_turns.append(
                {
                    "turn_index": turn_index,
                    "trigger_kind": "USER",
                    "current_input": {"role": "user", "text": utterance},
                    "active_tasks": [{"task_id": k, "description": v} for k, v in active_tasks.items()],
                    "frontend_response": {"public_reply": pub_reply, "tool_calls": tcs, "raw_text": str(gen.get("raw_text") or "")},
                    "dialogue_history": hist_snap,
                }
            )
            if pub_reply:
                try:
                    ux_records.append(ux_eval.score_reply(hist_snap, pub_reply, turn_index=turn_index))
                except Exception:
                    pass

            # Execute delegated back-brain actions if any
            if tcs:
                for tc in tcs:
                    fn_name = str(tc.get("name") or "")
                    fn_args = tc.get("arguments") or {}
                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except Exception:
                            fn_args = {"raw": fn_args}
                    task_desc = str(fn_args.get("task") or fn_args.get("instruction") or json.dumps(fn_args, ensure_ascii=False))
                    tid = str(fn_args.get("task_id") or f"task_{len(active_tasks) + 1}")
                    active_tasks[tid] = task_desc
                    bb_out, bb_u = _run_backbrain_turn(
                        sandbox=sandbox,
                        bb_client=bb_client,
                        task_instruction=f"[{fn_name} | {tid}] {task_desc}",
                        bb_history=bb_history,
                    )
                    for k in bb_tokens:
                        bb_tokens[k] += bb_u[k]
                    # Feed backend event back to front-brain for relay
                    ev_role = "user" if profile.id == "realtime_venus" else "tool"
                    ev_text = f"[Backend Update | {tid}] {bb_out}"
                    fe_turns.append({"role": ev_role, "text": ev_text, "meta": {"supervise": False}})
                    gen_r = _call_local_omni_ep(
                        ep,
                        {"id": sid, "turns": fe_turns, "tools": harness_tools, "meta": {"paradigm": "turn", "harness_id": profile.id}},
                    )
                    relay_reply = str(gen_r.get("public_reply") or gen_r.get("raw_text") or "").strip()
                    fe_turns.append({"role": "assistant", "text": str(gen_r.get("raw_text") or relay_reply), "meta": {"supervise": False}})
                    if relay_reply:
                        relay_hist_snap = list(public_dialogue)
                        public_dialogue.append({"role": "assistant", "content": relay_reply})
                        turn_index += 1
                        causal_turns.append(
                            {
                                "turn_index": turn_index,
                                "trigger_kind": "BACKEND",
                                "current_input": {"role": "backend", "text": ev_text},
                                "active_tasks": [{"task_id": k, "description": v} for k, v in active_tasks.items()],
                                "frontend_response": {
                                    "public_reply": relay_reply,
                                    "tool_calls": gen_r.get("tool_calls") or [],
                                    "raw_text": str(gen_r.get("raw_text") or ""),
                                },
                                "dialogue_history": relay_hist_snap,
                            }
                        )
                        try:
                            ux_records.append(ux_eval.score_reply(relay_hist_snap, relay_reply, turn_index=turn_index))
                        except Exception:
                            pass

        # Terminal native verification (both single_e2e and multi_e2e)
        if track == "single_e2e" and sandbox is not None:
            script_data = json.loads((sample_dir / "script.json").read_text(encoding="utf-8"))
            pi = script_data.get("primary_interaction")
            pi_type = pi.get("type", "") if isinstance(pi, dict) else str(pi or "")
            is_cancel = "cancel" in pi_type.lower()
            if is_cancel:
                native_details = verify_cancellation_evidence(
                    task_was_started=bool(active_tasks),
                    cancel_requested=True,
                    cancel_acknowledged_or_dispatched=bool(active_tasks),
                    post_cancel_backend_actions=0,
                    quiet_window_observations=[],
                    min_quiet_seconds=3.0,
                )
                task_ok = bool(native_details.get("passed"))
            else:
                try:
                    native_details = sandbox.verify()
                    task_ok = bool(native_details.get("task_success") or native_details.get("passed"))
                except Exception as exc:
                    native_details = {"status": "verify_error", "error": f"{type(exc).__name__}: {exc}"}
                    task_ok = False
        elif track == "multi_e2e" and sandbox is not None:
            try:
                native_details = sandbox.verify()
                task_ok = bool(native_details.get("task_success") or native_details.get("passed"))
            except Exception as exc:
                native_details = {"status": "multi_verify_error", "error": f"{type(exc).__name__}: {exc}"}
                task_ok = False
        else:
            native_details = {"status": "evaluated_via_tau3_verifier"}
            task_ok = False

        turn_verdicts = []
        for ct in causal_turns:
            try:
                beh_id, beh_reason, u_hist = turn_eval.classify_turn(ct)
                turn_verdicts.append(turn_eval.score_classified_turn(ct, beh_id, beh_reason, u_hist))
            except Exception:
                pass

        summary = summarize_e2e_episode(
            sample_id=sid,
            harness_id=profile.id,
            model="chronicle_open_source_e2e",
            task_completed=task_ok,
            native_details=native_details,
            turn_verdicts=turn_verdicts,
            ux_records=ux_records,
            backbrain_tokens=bb_tokens,
            num_turns=len(causal_turns),
            elapsed_sec=time.time() - t0,
        )
        summary["track"] = track
        summary["user_simulator"] = "agentic_v1"
        summary["user_sim_stats"] = {
            "tokens": user_sim.tokens,
            "observations": len(user_sim.observation_log),
            "notes_written": len(user_sim.opened_notes),
            "observation_log": user_sim.observation_log[:20],
            "opened_notes": user_sim.opened_notes[:20],
        }
        return summary
    finally:
        if sandbox is not None:
            try:
                sandbox.close()
            except Exception:
                pass


_WORKER_BACKEND: Any = None


def _worker_run(task_args: tuple[str, str, str, list[str], list[str], str | None, str | None, str, int]) -> dict[str, Any]:
    global _WORKER_BACKEND
    sdir_str, track, harness_id, endpoints, tts_endpoints, providers_config, backend_factory, work_base_str, idx = task_args
    sdir = Path(sdir_str)
    if _WORKER_BACKEND is None:
        _WORKER_BACKEND = _load_backend(backend_factory)
    profile = load_profile(harness_id)
    registry = ProviderRegistry.from_file(providers_config) if providers_config else ProviderRegistry.default_env_registry()
    rr_state: dict[str, Any] = {"lock": threading.Lock(), "idx": idx}
    try:
        return run_one_episode(
            sdir,
            track=track,
            profile=profile,
            endpoints=endpoints,
            tts_endpoints=tts_endpoints,
            registry=registry,
            backend=_WORKER_BACKEND,
            work_base=Path(work_base_str),
            rr_state=rr_state,
        )
    except Exception as exc:
        return {"sample_id": sdir.name, "track": track, "harness_id": harness_id, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Open-source WavAgentBench E2E Runner (Single & Multi, V1 AgenticUserSimulator).")
    ap.add_argument("--track", required=True, choices=["single_e2e", "multi_e2e"])
    ap.add_argument("--harness", required=True, choices=["gander", "realtime_venus", "amphionlive"])
    ap.add_argument("--data-root", type=Path, required=True, help="Path to decoupled huggingface/wavagentbench.")
    ap.add_argument("--endpoints", required=True, help="Comma-separated local Omni HTTP endpoints.")
    ap.add_argument("--tts-endpoints", default="", help="Optional comma-separated HTTP TTS endpoints.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--providers-config", default=None)
    ap.add_argument("--backend-factory", default=None, help="Optional `module:func` returning a ContainerBackend (default: LocalDockerBackend).")
    args = ap.parse_args()

    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    tts_endpoints = [e.strip() for e in args.tts_endpoints.split(",") if e.strip()]

    if args.track == "single_e2e":
        sdirs = sorted(p for p in (args.data_root / "single/e2e/samples").iterdir() if p.is_dir())
    else:
        sdirs = []
        for dom in ("code", "general"):
            ddir = args.data_root / "multi/e2e/samples" / dom
            if ddir.is_dir():
                sdirs.extend(sorted(p for p in ddir.iterdir() if p.is_dir()))
    if args.limit > 0:
        sdirs = sdirs[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if args.resume and args.out.is_file():
        for ln in args.out.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if not r.get("error"):
                done.add(r["sample_id"])

    todo = [d for d in sdirs if d.name not in done]
    print(f"[open-source E2E | {args.harness} | {args.track}] total={len(sdirs)} done={len(done)} todo={len(todo)} workers={args.workers}", flush=True)
    if not todo:
        return

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    work_base = args.out.parent / "_e2e_work"
    completed = len(done)
    tasks = [
        (str(d), args.track, args.harness, endpoints, tts_endpoints, args.providers_config, args.backend_factory, str(work_base), i)
        for i, d in enumerate(todo)
    ]

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futs = {pool.submit(_worker_run, t): t[0] for t in tasks}
        for fut in as_completed(futs):
            d_name = Path(futs[fut]).name
            try:
                rec = fut.result()
            except Exception as exc:
                rec = {"sample_id": d_name, "track": args.track, "harness_id": args.harness, "error": f"{type(exc).__name__}: {exc}"}
            with args.out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            completed += 1
            if rec.get("error"):
                print(f"  [{completed}/{len(sdirs)}] {d_name}: ERROR {rec['error']}", flush=True)
            else:
                tc = rec.get("task_completion") or {}
                ux = (rec.get("interaction_experience") or {}).get("overall_mean")
                lat = (rec.get("efficiency") or {}).get("wall_time_s")
                print(f"  [{completed}/{len(sdirs)}] {d_name}: score={tc.get('task_score')} done={tc.get('completed')} ux={ux} lat={lat}s", flush=True)


if __name__ == "__main__":
    main()

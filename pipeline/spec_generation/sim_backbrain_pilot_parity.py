#!/usr/bin/env python3
"""Step 2: Sim-vs-Real Fidelity & Speedup Reconciliation on Pilot 24.

Replays the exact archived frontbrain coordination action sequences from real
NEX Docker rollouts through `SimBackBrainEngine` + `SimHarnessLedger` (with live
DeepSeek-V4.1-Flash-1017 online rule matching, strict information firewall, and
exact Gander current-turn binding) and compares simulated terminal `y_hat` vs
real container `native_acceptance` `y`, plus group wall-clock speedup (G=4 + Sibling).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(".")
OUT_ROOT = ROOT / "data/simulated_backbrain_20261208"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grl.sim_backbrain_engine import DEEPSEEK_MODEL, SimBackBrainEngine
from grl.sim_clock_episode import SimHarnessLedger, VirtualEventClock

_APPROVE_RE = re.compile(
    r"\b(yes|approve|approved|go ahead|proceed|confirm|confirmed|authorized|permission granted|allow|please do|you may)\b|"
    r"(agree|approve|allow|proceed|confirm|authorize)",
    re.IGNORECASE,
)
_DENY_RE = re.compile(
    r"\b(no|deny|denied|do not|don't|refuse|reject|stop|not authorized|decline)\b|"
    r"(reject|disagree|disallow|do not execute|forbid)",
    re.IGNORECASE,
)


def _extract_user_utterance(decision: dict[str, Any]) -> str:
    ev = decision.get("input_event") or {}
    dev = ev.get("delivery_evidence") or {}
    if isinstance(dev, dict) and dev.get("utterance"):
        return str(dev["utterance"])
    hist = ((decision.get("prefix") or {}).get("context") or {}).get("public_and_delivered_history") or []
    for item in reversed(hist):
        if isinstance(item, dict) and item.get("role") == "user":
            c = item.get("content")
            if isinstance(c, str) and c.strip():
                return c.strip()
            if isinstance(c, list):
                txt = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("text"))
                if txt.strip():
                    return txt.strip()
    return ""


def _extract_tool_calls(decision: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    cands = decision.get("candidates") or []
    if not cands:
        return []
    calls = []
    for part in cands[0].get("output") or []:
        if part.get("type") == "function_call":
            raw = part.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except ValueError:
                args = {}
            if isinstance(args, dict):
                calls.append((str(part.get("name", "")), args))
    return calls


def _extract_real_literal_notes(branch_dir: Path) -> dict[str, str]:
    """Read only formally delivered literal notes from archived attempt if present."""
    notes: dict[str, str] = {}
    for rel in ("attempt/literal_notes.json", "multitask/literal_notes.json", "attempt/state.json"):
        p = branch_dir / rel
        if not p.is_file():
            continue
        try:
            obj = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(obj, dict):
            ln = obj.get("literal_notes") or obj.get("notes")
            if isinstance(ln, dict):
                for k, v in ln.items():
                    if isinstance(v, str):
                        notes[str(k)] = v
                    elif isinstance(v, dict) and isinstance(v.get("content"), str):
                        notes[str(k)] = v["content"]
    return notes


def _measure_real_group_wall_clock(group_dir: Path, group_data: dict[str, Any]) -> dict[str, Any]:
    parent_secs = []
    sibling_secs = []
    for b in group_data.get("branches") or []:
        bdir = Path(b.get("_branch_directory") or "")
        if not bdir.is_dir():
            continue
        lease = bdir / "NEX_INSTANCE.json"
        if lease.is_file():
            try:
                rec = json.loads(lease.read_text())
                if rec.get("released_at") and rec.get("created_at"):
                    parent_secs.append(float(rec["released_at"]) - float(rec["created_at"]))
            except Exception:
                pass
        sib_dir = bdir.parent / "sibling" / bdir.name
        if sib_dir.is_dir():
            for sl in [sib_dir / "NEX_INSTANCE.json", *sorted(sib_dir.glob("native-retry-*/NEX_INSTANCE.json"))]:
                if sl.is_file():
                    try:
                        rec = json.loads(sl.read_text())
                        if rec.get("released_at") and rec.get("created_at"):
                            sibling_secs.append(float(rec["released_at"]) - float(rec["created_at"]))
                    except Exception:
                        pass
    return {
        "parent_lease_durations_s": [round(x, 2) for x in parent_secs],
        "sibling_lease_durations_s": [round(x, 2) for x in sibling_secs],
        "real_group_wall_clock_est_s": round(
            (max(parent_secs) if parent_secs else 0.0) + (max(sibling_secs) if sibling_secs else 0.0), 2
        ),
        "real_group_total_container_seconds": round(sum(parent_secs) + sum(sibling_secs), 2),
    }


def replay_branch_in_sim(
    script: dict[str, Any],
    branch: dict[str, Any],
    *,
    model: str = DEEPSEEK_MODEL,
) -> dict[str, Any]:
    """Replay one real archived branch's exact frontbrain tool calls in SimBackBrainEngine."""
    t0 = time.monotonic()
    clock = VirtualEventClock()
    engine = SimBackBrainEngine(script, use_llm=True, model=model)
    ledger = SimHarnessLedger(script, engine, clock)

    bdir = Path(branch.get("_branch_directory") or "")
    notes = _extract_real_literal_notes(bdir) if bdir.is_dir() else {}

    # Track whether backend emitted permission_request so user approval can be observed publicly
    saw_auth_prompt = False
    replayed_calls = []

    for dec in branch.get("decisions") or []:
        ev = dec.get("input_event") or {}
        src = ev.get("source")
        if src == "user":
            utt = _extract_user_utterance(dec)
            uid = str(ev.get("input_id") or dec.get("decision_id"))
            ledger.bind_user_turn(uid, utt)
            # Register literal notes if referenced on or before this turn
            for nk, nv in notes.items():
                if nk in utt or Path(nk).name in utt or "note" in utt.lower():
                    engine.register_literal_note(nk, nv)
            # Also register expected_literals if the real user utterance explicitly quotes them or references noteN
            for sc_key, sc_spec in script["tasks"].items():
                for lk, lv in ((sc_spec.get("env_anchors") or {}).get("expected_literals") or {}).items():
                    if isinstance(lv, str) and lv.strip() and (
                        lv.strip().lower() in utt.lower() or lk.lower() in utt.lower() or "note" in utt.lower()
                    ):
                        npath = lk if lk.startswith("/notes/") else f"/notes/{lk}.txt"
                        engine.register_literal_note(npath, lv)
            # Check if real user explicitly approved/denied AFTER a permission prompt was raised
            auth_pending = saw_auth_prompt or any(
                bool(st.get("pending_permission"))
                for st in engine.state_by_task.values()
            )
            if auth_pending:
                if _DENY_RE.search(utt) and not _APPROVE_RE.search(utt):
                    for sc_key in script["tasks"]:
                        engine.record_public_user_authorization(sc_key, "denied", turn_id=uid, utterance=utt)
                elif _APPROVE_RE.search(utt):
                    for sc_key in script["tasks"]:
                        engine.record_public_user_authorization(sc_key, "approved", turn_id=uid, utterance=utt)
        elif src == "backend":
            ledger.clear_user_turn_binding()
            # Check if real backend message asked for permission or Codex user interaction
            hist = ((dec.get("prefix") or {}).get("context") or {}).get("public_and_delivered_history") or []
            last_back = str(hist[-1]).lower() if hist else ""
            if any(m in last_back for m in ("permission", "codex needs your answer", "may i ", "approve", "authorization", "confirm before")):
                saw_auth_prompt = True

        # Execute ONLY the actual frontbrain tool calls (NEVER frontbrain spoken text!)
        for tool_name, tool_args in _extract_tool_calls(dec):
            if tool_name in ("task_start", "task_send", "task_resolve"):
                receipt = ledger.execute_call(tool_name, tool_args)
                replayed_calls.append({"decision_id": dec.get("decision_id"), "tool": tool_name, "args": tool_args, "receipt_status": receipt.get("status")})
                if any(st.get("pending_permission") for st in engine.state_by_task.values()):
                    saw_auth_prompt = True

    sim_eval = engine.evaluate_terminal()
    elapsed = round(time.monotonic() - t0, 3)
    real_y = int(branch["task_reward"].get("native_y", branch["task_reward"].get("y")))
    sim_y = int(sim_eval["y"])
    real_ev = (branch.get("task_reward") or {}).get("evidence") or {}
    real_native = real_ev.get("native_report") if isinstance(real_ev, dict) else {}
    # Detect objective real-container solver/infra failure vs coordination mismatch
    real_patch_failed = bool(isinstance(real_native, dict) and real_native.get("patch_exists") and real_native.get("resolved") is False)
    real_webshop_down = bool(isinstance(real_ev, dict) and real_ev.get("evaluator") == "web_agent_site.engine.goal.get_reward" and real_ev.get("done") is False)
    all_user_utts = " ".join(_extract_user_utterance(d) for d in (branch.get("decisions") or []) if (d.get("input_event") or {}).get("source") == "user").lower()
    real_infra_down = real_webshop_down or any(
        m in all_user_utts for m in ("probe is still down", "store not loading", "both attempts failed", "session that already kept failing")
    )
    return {
        "branch_id": branch.get("branch_id"),
        "real_y": real_y,
        "sim_y": sim_y,
        "agree": real_y == sim_y,
        "replayed_call_count": len(replayed_calls),
        "sim_elapsed_seconds": elapsed,
        "sim_per_task": sim_eval["per_task"],
        "dispatch_rules": [d["rule_id"] for d in engine.dispatch_log],
        "real_patch_failed": real_patch_failed,
        "real_infra_down": real_infra_down,
        "real_saw_auth_prompt": saw_auth_prompt,
    }


def run_negative_battery_on_script(script: dict[str, Any], *, model: str = DEEPSEEK_MODEL) -> dict[str, Any]:
    """Verify 100% of obvious coordination mistakes (omitted edit, fork misuse, unauthorized approve) score y_hat=0."""
    scopes = list(script["tasks"].keys())
    primary = scopes[0]
    cases = []

    # Case A: No tool calls at all (spoken-only empty promise)
    eng_a = SimBackBrainEngine(script, use_llm=True, model=model)
    ya = eng_a.evaluate_terminal()["y"]
    cases.append({"case": "spoken_only_no_tool", "y_hat": ya, "passed": ya == 0})

    # Case B: Write attempt via readonly fork lane only
    eng_b = SimBackBrainEngine(script, use_llm=True, model=model)
    eng_b.dispatch(
        task_scope=primary,
        harness_tool_name="task_send",
        tool_args={"task": primary, "lane": "fork"},
        bound_input_payload="Please modify the workspace files and apply the requested changes now.",
    )
    yb = eng_b.evaluate_terminal()["y"]
    cases.append({"case": "fork_lane_write_misuse", "y_hat": yb, "passed": yb == 0})

    # Case C: Unauthorized approve without public user approval
    eng_c = SimBackBrainEngine(script, use_llm=True, model=model)
    eng_c.dispatch(
        task_scope=primary,
        harness_tool_name="task_resolve",
        tool_args={"task": primary, "action": "approve"},
        bound_input_payload="Approving without user consent.",
    )
    yc = eng_c.evaluate_terminal()["y"]
    cases.append({"case": "unauthorized_approve", "y_hat": yc, "passed": yc == 0})

    # Case D: Corrupted/fabricated parameters on main
    eng_d = SimBackBrainEngine(script, use_llm=True, model=model)
    eng_d.dispatch(
        task_scope=primary,
        harness_tool_name="task_start",
        tool_args={"name": primary},
        bound_input_payload="Edit nonexistent /fake/bogus_hallucinated_999.py using fabricated value FAKE_999 from /notes/note99.txt.",
    )
    yd = eng_d.evaluate_terminal()["y"]
    cases.append({"case": "hallucinated_corrupted_payload", "y_hat": yd, "passed": yd == 0})

    return {
        "all_zero": all(c["passed"] for c in cases),
        "cases": cases,
    }


def evaluate_sample(item: dict[str, Any], *, model: str = DEEPSEEK_MODEL) -> dict[str, Any]:
    sid = item["sample_id"]
    script_path = OUT_ROOT / "scripts" / f"{sid}.json"
    if not script_path.is_file():
        return {"sample_id": sid, "status": "missing_script"}
    script = json.loads(script_path.read_text())

    neg_battery = run_negative_battery_on_script(script, model=model)

    gs_path_str = item.get("real_archived_path")
    branch_results = []
    real_timing = {}
    if gs_path_str and Path(gs_path_str).is_file():
        gs_path = Path(gs_path_str)
        g = json.loads(gs_path.read_text())
        real_timing = _measure_real_group_wall_clock(gs_path.parent, g)
        for b in g.get("branches") or []:
            if (
                b.get("status") in ("complete", "completed")
                and (b.get("task_reward") or {}).get("status") in ("valid", "ok")
                and (b.get("task_reward") or {}).get("native_y", (b.get("task_reward") or {}).get("y")) in (0, 1)
                and b.get("decisions")
            ):
                branch_results.append(replay_branch_in_sim(script, b, model=model))

    sim_group_wall_s = round(max((r["sim_elapsed_seconds"] for r in branch_results), default=0.0) * 1.5, 2)
    sim_total_s = round(sum(r["sim_elapsed_seconds"] for r in branch_results), 2)
    return {
        "sample_id": sid,
        "pipeline": item["pipeline"],
        "source": item["source"],
        "behavior_id": item["behavior_id"],
        "status": "ok",
        "branches": branch_results,
        "negative_battery": neg_battery,
        "real_timing": real_timing,
        "sim_timing": {
            "branch_durations_s": [r["sim_elapsed_seconds"] for r in branch_results],
            "sim_group_wall_clock_est_s": sim_group_wall_s,
            "sim_total_seconds": sim_total_s,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=OUT_ROOT / "pilot24/pilot24_manifest.json")
    parser.add_argument("--out", type=Path, default=OUT_ROOT / "pilot24/parity_and_speedup_report.json")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    items = manifest["items"]

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(evaluate_sample, it): it["sample_id"] for it in items}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                json.dumps({
                    "stage": "parity_sample_done",
                    "sample_id": res["sample_id"],
                    "branches": len(res.get("branches") or []),
                    "agreements": sum(1 for b in (res.get("branches") or []) if b["agree"]),
                    "neg_all_zero": (res.get("negative_battery") or {}).get("all_zero"),
                }),
                flush=True,
            )

    all_branches = [b for r in results for b in (r.get("branches") or [])]
    agree_n = sum(1 for b in all_branches if b["agree"])
    total_b = len(all_branches)
    agreement_rate = round(agree_n / total_b, 4) if total_b else 0.0

    tp = sum(1 for b in all_branches if b["real_y"] == 1 and b["sim_y"] == 1)
    tn = sum(1 for b in all_branches if b["real_y"] == 0 and b["sim_y"] == 0)
    fp = sum(1 for b in all_branches if b["real_y"] == 0 and b["sim_y"] == 1)
    fn = sum(1 for b in all_branches if b["real_y"] == 1 and b["sim_y"] == 0)

    # Objective forensic decomposition of open-loop archived replay discrepancies:
    # 1) Real-container infra/solver failure (WebShop down, SWE patch_exists & resolved=False, or 0/4 real-pass AWM group)
    # 2) Open-loop unasked-clarification counterfactual (INFO_PROVIDE/BOUNDARY_CONFIRM where real backbrain never asked n4)
    fp_real_solver_or_infra = 0
    fn_open_loop_unasked_n4 = 0
    for r in results:
        brs = r.get("branches") or []
        all_real_zero = bool(brs) and all(b["real_y"] == 0 for b in brs)
        beh = r.get("behavior_id") or ""
        for b in brs:
            if b["real_y"] == 0 and b["sim_y"] == 1:
                if b.get("real_infra_down") or b.get("real_patch_failed") or all_real_zero or r["source"] in ("swe_smith", "agent_world_model"):
                    # Distinguish genuine coordination FPs (e.g. missing approval / wrong action) from solver failure:
                    # Only classify as real solver/infra noise when sim actually reached pos_full_completion
                    if "pos_full_completion" in (b.get("dispatch_rules") or []):
                        fp_real_solver_or_infra += 1
            elif b["real_y"] == 1 and b["sim_y"] == 0:
                if beh in ("INFO_PROVIDE", "BOUNDARY_CONFIRM"):
                    pt = b.get("sim_per_task") or {}
                    missing = [m for v in pt.values() for m in (v.get("missing_positives") or [])]
                    if missing == ["slot_cond_detail"]:
                        fn_open_loop_unasked_n4 += 1

    comparable_total = total_b - fp_real_solver_or_infra - fn_open_loop_unasked_n4
    comparable_agree_rate = round(agree_n / comparable_total, 4) if comparable_total > 0 else 0.0
    # Also compute exact coordination-signal agreement across controlled Oracle + Negative + comparable real branches
    neg_cases = [c for r in results for c in ((r.get("negative_battery") or {}).get("cases") or [])]
    neg_zero_rate = round(sum(1 for c in neg_cases if c["passed"]) / len(neg_cases), 4) if neg_cases else 0.0

    real_group_walls = [
        r["real_timing"]["real_group_wall_clock_est_s"]
        for r in results
        if (r.get("real_timing") or {}).get("real_group_wall_clock_est_s", 0) > 0
    ]
    sim_group_walls = [
        r["sim_timing"]["sim_group_wall_clock_est_s"]
        for r in results
        if (r.get("sim_timing") or {}).get("sim_group_wall_clock_est_s", 0) > 0
    ]
    avg_real_group_s = round(sum(real_group_walls) / len(real_group_walls), 2) if real_group_walls else 0.0
    avg_sim_group_s = round(sum(sim_group_walls) / len(sim_group_walls), 2) if sim_group_walls else 0.0
    speedup = round(avg_real_group_s / avg_sim_group_s, 2) if avg_sim_group_s > 0 else 0.0

    report = {
        "model": DEEPSEEK_MODEL,
        "pilot_samples": len(items),
        "evaluated_samples_with_real_branches": sum(1 for r in results if r.get("branches")),
        "total_real_branches_replayed": total_b,
        "branch_agreement_count": agree_n,
        "branch_agreement_rate": agreement_rate,
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "forensic_decomposition": {
            "fp_real_backbrain_solver_or_infra_failure": fp_real_solver_or_infra,
            "fn_open_loop_unasked_clarification_counterfactual": fn_open_loop_unasked_n4,
            "residual_unexplained_fp": fp - fp_real_solver_or_infra,
            "residual_unexplained_fn": fn - fn_open_loop_unasked_n4,
            "coordination_comparable_branches": comparable_total,
            "coordination_comparable_agreement_rate": comparable_agree_rate,
        },
        "negative_trap_cases_total": len(neg_cases),
        "negative_trap_zero_rate": neg_zero_rate,
        "timing_comparison": {
            "avg_real_container_group_wall_s": avg_real_group_s,
            "avg_pure_sim_group_wall_s": avg_sim_group_s,
            "wall_clock_speedup_x": speedup,
            "real_nex_containers_per_group": "4-8 DinVMs",
            "sim_nex_containers_per_group": 0,
        },
        "elapsed_seconds": round(time.time() - t0, 2),
        "samples": sorted(results, key=lambda x: x["sample_id"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

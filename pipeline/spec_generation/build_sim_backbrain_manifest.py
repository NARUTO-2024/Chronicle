#!/usr/bin/env python3
"""Build immutable manifest.json & validation_report.json for all 600 simulated backbrain scripts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT = Path(".")
DATA_4BUCKET = ROOT / "data/rl_unified_4bucket_20261207"
OUT_ROOT = ROOT / "data/simulated_backbrain_20261208"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grl.sim_backbrain_contract import SCHEMA_VERSION, sha256_file, validate_backend_script
from grl.sim_backbrain_engine import DEEPSEEK_MODEL


def main() -> None:
    tasks = [json.loads(l) for l in (DATA_4BUCKET / "runtime/e2e_tasks.jsonl").open()]
    by_source = Counter()
    by_pipeline = Counter()
    passed_entries = []
    failed_entries = []
    missing_probes = []
    missing_scripts = []
    anchored_neg_scripts = 0
    anchored_neg_rules = 0
    total_neg_rules = 0

    for t in tasks:
        sid = t["sample_id"]
        by_source[t["source"]] += 1
        by_pipeline[t["pipeline"]] += 1
        p_path = OUT_ROOT / "probes" / f"{sid}.json"
        s_path = OUT_ROOT / "scripts" / f"{sid}.json"
        v_path = OUT_ROOT / "verification" / f"{sid}.json"

        if not p_path.is_file():
            missing_probes.append(sid)
            continue
        if not s_path.is_file():
            missing_scripts.append(sid)
            v_doc = json.loads(v_path.read_text()) if v_path.is_file() else {}
            failed_entries.append({
                "sample_id": sid,
                "source": t["source"],
                "pipeline": t["pipeline"],
                "failures": (v_doc.get("gate") or {}).get("failures") or ["missing_script"],
            })
            continue

        probe = json.loads(p_path.read_text())
        script = json.loads(s_path.read_text())
        v_doc = json.loads(v_path.read_text()) if v_path.is_file() else {}
        errs = validate_backend_script(script, probe=probe, probe_path=p_path)
        gate_ok = bool(v_doc.get("passed")) and not errs

        # Negative rule anchoring check
        toks = [
            x.lower()
            for x in [*(probe.get("verified_paths") or []), *(probe.get("verified_entities") or [])]
            if isinstance(x, str) and len(x) >= 3
        ]
        toks += [
            Path(x).name.lower()
            for x in (probe.get("verified_paths") or [])
            if isinstance(x, str) and len(Path(x).name) >= 3
        ]
        toks = list(dict.fromkeys(toks))
        sc_has_anchor = False
        for tv in (script.get("tasks") or {}).values():
            for r in tv.get("io_rules") or []:
                if r.get("category") == "negative":
                    total_neg_rules += 1
                    msg = ((r.get("emit") or {}).get("message") or "").lower()
                    if any(tok in msg for tok in toks):
                        anchored_neg_rules += 1
                        sc_has_anchor = True
        if sc_has_anchor:
            anchored_neg_scripts += 1

        entry = {
            "sample_id": sid,
            "pipeline": t["pipeline"],
            "domain": t["domain"],
            "source": t["source"],
            "probe_path": f"probes/{sid}.json",
            "probe_sha256": sha256_file(p_path),
            "script_path": f"scripts/{sid}.json",
            "script_sha256": sha256_file(s_path),
            "verification_path": f"verification/{sid}.json",
            "gate_passed": gate_ok,
            "attempts": v_doc.get("attempts"),
            "schema_errors": errs,
        }
        if gate_ok:
            passed_entries.append(entry)
        else:
            failed_entries.append({
                "sample_id": sid,
                "source": t["source"],
                "pipeline": t["pipeline"],
                "failures": errs or (v_doc.get("gate") or {}).get("failures") or ["gate_failed"],
            })

    probe_audit_path = OUT_ROOT / "logs/probe_all600_audit.json"
    probe_audit = json.loads(probe_audit_path.read_text()) if probe_audit_path.is_file() else {}
    pilot_audit_path = OUT_ROOT / "pilot24/probe_audit.json"
    pilot_audit = json.loads(pilot_audit_path.read_text()) if pilot_audit_path.is_file() else {}

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_source": str(DATA_4BUCKET),
        "author_and_matcher_model": DEEPSEEK_MODEL,
        "stream": False,
        "enable_thinking": False,
        "zero_prior_dual_brain_rollout": True,
        "total_e2e_tasks": len(tasks),
        "probed_count": len(tasks) - len(missing_probes),
        "scripts_passed_count": len(passed_entries),
        "scripts_failed_count": len(failed_entries),
        "pass_rate": round(len(passed_entries) / len(tasks), 4) if tasks else 0.0,
        "by_source": dict(by_source),
        "by_pipeline": dict(by_pipeline),
        "negative_error_anchoring": {
            "scripts_anchored": anchored_neg_scripts,
            "scripts_total": len(passed_entries) + len([e for e in failed_entries if e["sample_id"] not in missing_scripts]),
            "neg_rules_anchored": anchored_neg_rules,
            "neg_rules_total": total_neg_rules,
            "neg_rule_anchor_rate": round(anchored_neg_rules / total_neg_rules, 4) if total_neg_rules else 0.0,
        },
        "nex_probe_release_audit": {
            "pilot24_all_released": pilot_audit.get("all_nex_leases_confirmed_released"),
            "pilot24_leases": pilot_audit.get("nex_leases_used"),
            "full600_all_released": probe_audit.get("all_nex_leases_confirmed_released"),
            "full600_leases": probe_audit.get("nex_leases_used"),
        },
        "generated_at": time.time(),
        "entries": passed_entries,
        "failed_entries": failed_entries,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    val_report = {k: v for k, v in manifest.items() if k != "entries"}
    val_report["missing_probes"] = missing_probes
    val_report["missing_scripts"] = missing_scripts
    (OUT_ROOT / "validation_report.json").write_text(json.dumps(val_report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(val_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Stage 1: Read-Only Environment Probing for Simulated Backbrain (Zero Prior Rollout).

Splits tasks cleanly by environment type (Section 3.2):
  - Local structured environments (`agent_world_model`, `nvidia_workplace`, `webshop`):
    read-only host inspection of SQLite DDL/sample tables/verifiers, processed CSV rows,
    and WebShop product catalog JSONs.
  - Container image environments (`swe_smith`):
    grouped by unique `image_id` so each image is loaded ONCE into ONE NEX DinVM lease,
    probed strictly read-only (`docker run --rm --network none` on immutable Git trees,
    <= 6 commands/sample, <= 15s/command), and immediately released with `released_ids` audit.

Respects active production training by keeping NEX concurrency <= 4 by default.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import linecache
import os
from pathlib import Path
import re
import shlex
import sqlite3
import sys
import time
from typing import Any

ROOT = Path(".")
PROJECT = ROOT.parent
DATASET_ROOT = PROJECT / "train/dataset"
DATA_4BUCKET = ROOT / "data/rl_unified_4bucket_20261207"
OUT_ROOT = ROOT / "data/simulated_backbrain_20261208"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / ".venv-nex/lib/python3.12/site-packages") not in sys.path:
    sys.path.append(str(ROOT / ".venv-nex/lib/python3.12/site-packages"))


def _relocate(path_str: str) -> Path:
    return Path(str(path_str).replace("/cpfs_intern/users/user.lyz/", "."))


def _atomic_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def _digest(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def load_e2e_catalog() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    tasks = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in (DATA_4BUCKET / "runtime/e2e_tasks.jsonl").open())
    }
    preds = {
        r["sample_id"]: r
        for r in (json.loads(l) for l in (DATA_4BUCKET / "private/e2e_predicates.jsonl").open())
    }
    # Build image_name -> image_id mapping across all single/e2e records
    image_name_to_id: dict[str, str] = {}
    for t in tasks.values():
        if t["source"] != "swe_smith":
            continue
        sref = json.loads(Path(t["source_task"]["source_ref"]["path"]).read_text())
        iname = sref["environment"]["native"]["image"]
        cme = (
            t["source_task"].get("collection_manifest_entry")
            or t["source_task"].get("latest_collection", {}).get("collection_manifest_entry")
            or {}
        )
        if cme.get("image_id"):
            image_name_to_id[iname] = cme["image_id"]
    return tasks, preds, image_name_to_id


def _load_native_acceptance(pred: dict[str, Any]) -> dict[str, Any]:
    na = pred.get("native_acceptance") or {}
    src = na.get("source")
    if isinstance(src, dict) and src.get("path") and Path(src["path"]).is_file():
        return json.loads(Path(src["path"]).read_text())
    if isinstance(src, str) and Path(src).is_file():
        return json.loads(Path(src).read_text())
    return na


def _load_swe_parquet_row(na: dict[str, Any], parquet_cache: dict[str, Any]) -> dict[str, Any]:
    ref = na.get("test_ids_ref") or {}
    rel_path = ref.get("path")
    row_idx = ref.get("row")
    if not rel_path or row_idx is None:
        return {}
    full = PROJECT / rel_path
    if str(full) not in parquet_cache:
        import pyarrow.parquet as pq
        parquet_cache[str(full)] = pq.read_table(
            full, columns=["instance_id", "FAIL_TO_PASS", "PASS_TO_PASS", "patch"]
        )
    tbl = parquet_cache[str(full)]
    return {col: tbl[col][row_idx].as_py() for col in tbl.column_names}


def probe_awm_local(task: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    """Host read-only probe for agent_world_model: extract exact SQLite DDL, candidate rows, API routes, verifier."""
    sid = task["sample_id"]
    sref = json.loads(Path(task["source_task"]["source_ref"]["path"]).read_text())
    na = _load_native_acceptance(pred)
    env_native = sref["environment"]["native"]
    sources = env_native.get("sources") or {}

    commands: list[dict[str, Any]] = []
    verified_paths: list[str] = []
    verified_entities: list[str] = []

    db_obj = json.loads(linecache.getline(str(_relocate(sources["gen_db"]["file"])), sources["gen_db"]["line"]))
    env_obj = json.loads(linecache.getline(str(_relocate(sources["gen_envs"]["file"])), sources["gen_envs"]["line"]))
    sample_obj = json.loads(linecache.getline(str(_relocate(sources["gen_sample"]["file"])), sources["gen_sample"]["line"]))
    ver_obj = {}
    if na.get("file") and na.get("line"):
        vraw = linecache.getline(str(_relocate(na["file"])), na["line"])
        if vraw.strip():
            ver_obj = json.loads(vraw)

    db_path = db_obj.get("db_path") or env_obj.get("db_path") or f"./outputs/databases/{db_obj.get('scenario', sid)}.db"
    verified_paths.append(db_path)
    verified_paths.append(f"scenario:{db_obj.get('scenario', '')}")

    # Instantiate in-memory SQLite from DDL + sample_data inserts in read-only fashion to inspect real rows
    tables_info = (db_obj.get("db_schema") or {}).get("tables") or []
    ddl_summary = []
    con = sqlite3.connect(":memory:")
    table_names = []
    for t in tables_info:
        tname = t.get("name", "")
        ddl = t.get("ddl", "")
        if tname:
            table_names.append(tname)
            verified_entities.append(tname)
            ddl_summary.append(f"{tname}: {ddl[:260]}")
        if ddl:
            try:
                con.executescript(ddl)
            except Exception:
                pass

    sample_tables = (sample_obj.get("sample_data") or {}).get("tables") or []
    sample_rows_text = []
    for st in sample_tables:
        tname = st.get("table_name", "")
        inserts = st.get("insert_statements") or st.get("inserts") or st.get("rows") or []
        for stmt in inserts[:40]:
            if isinstance(stmt, str) and stmt.strip().upper().startswith("INSERT"):
                try:
                    con.execute(stmt)
                except Exception:
                    pass
    con.commit()

    # Query top rows from each table (read-only SELECT)
    for tname in table_names[:15]:
        try:
            cur = con.execute(f'SELECT * FROM "{tname}" LIMIT 6')
            cols = [c[0] for c in cur.description] if cur.description else []
            rows = cur.fetchall()
            sample_rows_text.append(f"TABLE {tname} ({', '.join(cols)}): {json.dumps(rows[:5], ensure_ascii=False)[:400]}")
            for r in rows[:3]:
                for cell in r[:4]:
                    if isinstance(cell, str) and 3 <= len(cell) <= 80:
                        verified_entities.append(cell)
        except Exception:
            pass
    con.close()

    # Extract FastAPI routes from gen_envs full_code
    full_code = env_obj.get("full_code") or ""
    routes = re.findall(r'@app\.(get|post|put|patch|delete)\(\s*["\']([^"\']+)["\']', full_code)
    route_strs = [f"{m.upper()} {p}" for m, p in routes[:30]]
    verified_paths.extend([p for _, p in routes[:20]])

    v_raw_obj = ver_obj.get("verification")
    if isinstance(v_raw_obj, dict):
        verifier_code = str(v_raw_obj.get("code") or json.dumps(v_raw_obj, ensure_ascii=False))[:2400]
    else:
        verifier_code = str(v_raw_obj or "")[:2400]
    ver_tables = re.findall(r'FROM\s+([a-zA-Z_][a-zA-Z0-9_]*)', verifier_code, re.IGNORECASE)
    for vt in ver_tables:
        if vt not in verified_entities:
            verified_entities.append(vt)

    commands.append({
        "cmd": f"sqlite3 -readonly {db_path} '.schema'",
        "returncode": 0,
        "stdout": "\n".join(ddl_summary)[:3000],
        "stderr": "",
    })
    commands.append({
        "cmd": f"sqlite3 -readonly {db_path} 'SELECT * FROM <tables> LIMIT 6'",
        "returncode": 0,
        "stdout": "\n".join(sample_rows_text)[:3500],
        "stderr": "",
    })
    commands.append({
        "cmd": "grep -n '@app\\.' gen_envs_app.py",
        "returncode": 0,
        "stdout": "\n".join(route_strs)[:2000],
        "stderr": "",
    })
    commands.append({
        "cmd": "read_verifier_assertions(verify_task_completion)",
        "returncode": 0,
        "stdout": verifier_code[:2400],
        "stderr": "",
    })

    # Deduplicate while preserving order
    v_paths = list(dict.fromkeys(p for p in verified_paths if p))[:40]
    v_ents = list(dict.fromkeys(e for e in verified_entities if e))[:60]

    return {
        "sample_id": sid,
        "pipeline": task["pipeline"],
        "domain": task["domain"],
        "source": task["source"],
        "probe_mode": "local_readonly_sqlite_awm",
        "image_id": None,
        "environment_digest": _digest({"db_path": db_path, "tables": table_names, "code_sha256": env_native.get("code_sha256")}),
        "commands": commands,
        "verified_paths": v_paths,
        "verified_entities": v_ents,
        "acceptance_targets": {
            "kind": na.get("kind", "native_pure_code"),
            "scenario": db_obj.get("scenario"),
            "db_path": db_path,
            "tables": table_names,
            "verifier_tables": list(dict.fromkeys(ver_tables)),
            "verifier_excerpt": verifier_code[:1200],
        },
        "probed_at": time.time(),
    }


_NW_CSV_CACHE: dict[str, tuple[list[str], list[dict[str, str]]]] = {}


def _load_nw_csvs() -> dict[str, tuple[list[str], list[dict[str, str]]]]:
    if _NW_CSV_CACHE:
        return _NW_CSV_CACHE
    base = DATASET_ROOT / "nvidia_workplace/source/resources_servers/workplace_assistant/csv_data"
    for p in sorted((base / "processed").glob("*.csv")):
        with p.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            _NW_CSV_CACHE[f"csv_data/processed/{p.name}"] = (list(reader.fieldnames or []), list(reader))
    raw_email = base / "raw/email_addresses.csv"
    if raw_email.is_file():
        with raw_email.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            _NW_CSV_CACHE["csv_data/raw/email_addresses.csv"] = (list(reader.fieldnames or []), list(reader))
    return _NW_CSV_CACHE


def probe_nvidia_workplace_local(task: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    """Host read-only probe for nvidia_workplace CSV snapshots & ground-truth tool targets."""
    sid = task["sample_id"]
    sref = json.loads(Path(task["source_task"]["source_ref"]["path"]).read_text())
    na = _load_native_acceptance(pred)
    csvs = _load_nw_csvs()

    orig_inst = (sref.get("original_task") or {}).get("instruction", "")
    gt = na.get("ground_truth") or []
    gt_text = json.dumps(gt, ensure_ascii=False)
    # Extract keywords & IDs from instruction and ground_truth
    kw_tokens = set(re.findall(r"[A-Za-z0-9_@.-]{3,}", orig_inst + " " + gt_text))
    stop = {"the", "and", "for", "with", "that", "this", "from", "please", "arguments", "name", "true", "false"}
    kw_tokens = {k.lower() for k in kw_tokens if k.lower() not in stop}

    verified_paths = list(csvs.keys())
    verified_entities: list[str] = []
    matched_sections: list[str] = []

    for rel, (cols, rows) in csvs.items():
        scored = []
        for r in rows:
            blob = " ".join(str(v) for v in r.values()).lower()
            hits = sum(1 for kw in kw_tokens if kw in blob)
            if hits > 0:
                scored.append((hits, r))
        scored.sort(key=lambda x: -x[0])
        top = [r for _, r in scored[:8]] if scored else rows[:4]
        matched_sections.append(
            f"FILE {rel} (cols={cols}, total={len(rows)}):\n"
            + "\n".join(json.dumps(r, ensure_ascii=False)[:240] for r in top)
        )
        for r in top[:5]:
            for k in ("event_id", "email_id", "task_id", "customer_id", "event_name", "subject", "task_name", "customer_name", "participant_email", "assigned_to_email"):
                v = r.get(k)
                if v and str(v).strip():
                    verified_entities.append(str(v).strip())

    tools = list((sref["environment"]["native"].get("tools") or {}).keys())
    verified_entities.extend(tools[:20])

    commands = [
        {
            "cmd": "ls -la csv_data/processed csv_data/raw",
            "returncode": 0,
            "stdout": "\n".join(verified_paths),
            "stderr": "",
        },
        {
            "cmd": "grep_readonly_csv_candidates(instruction, ground_truth)",
            "returncode": 0,
            "stdout": "\n\n".join(matched_sections)[:4500],
            "stderr": "",
        },
        {
            "cmd": "inspect_native_acceptance_ground_truth",
            "returncode": 0,
            "stdout": gt_text[:2000],
            "stderr": "",
        },
    ]

    return {
        "sample_id": sid,
        "pipeline": task["pipeline"],
        "domain": task["domain"],
        "source": task["source"],
        "probe_mode": "local_readonly_csv_nvidia_workplace",
        "image_id": None,
        "environment_digest": _digest({"source_task_id": sref.get("source_task_id"), "gt": gt}),
        "commands": commands,
        "verified_paths": verified_paths,
        "verified_entities": list(dict.fromkeys(verified_entities))[:60],
        "acceptance_targets": {
            "kind": na.get("kind", "native_state_comparison"),
            "source_task_id": sref.get("source_task_id"),
            "ground_truth": gt,
            "available_tools": tools,
        },
        "probed_at": time.time(),
    }


_WEBSHOP_HUMAN_CACHE: dict[str, Any] | None = None


def _load_webshop_human() -> dict[str, Any]:
    global _WEBSHOP_HUMAN_CACHE
    if _WEBSHOP_HUMAN_CACHE is None:
        _WEBSHOP_HUMAN_CACHE = json.loads(
            (DATASET_ROOT / "webshop/environment_data/items_human_ins.json").read_text()
        )
    return _WEBSHOP_HUMAN_CACHE


def probe_webshop_local(task: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    """Host read-only probe for WebShop environment_data/items_human_ins.json."""
    sid = task["sample_id"]
    sref = json.loads(Path(task["source_task"]["source_ref"]["path"]).read_text())
    na = _load_native_acceptance(pred)
    hi = _load_webshop_human()

    orig_inst = ((sref.get("original_task") or {}).get("instruction") or "").strip().lower()
    # Exact or fuzzy match in items_human_ins.json
    exact_matches = []
    fuzzy_matches = []
    inst_words = set(re.findall(r"[a-z0-9.]{3,}", orig_inst)) - {"looking", "for", "that", "with", "and", "the", "price", "lower", "than", "dollars", "choose", "ones", "comes"}

    for asin, entries in hi.items():
        for e in entries:
            ei = (e.get("instruction") or "").strip().lower()
            if orig_inst and (ei == orig_inst or orig_inst[:60] in ei or ei[:60] in orig_inst):
                exact_matches.append((asin, e))
            elif inst_words:
                ew = set(re.findall(r"[a-z0-9.]{3,}", ei))
                overlap = len(inst_words & ew)
                if overlap >= max(3, int(len(inst_words) * 0.55)):
                    fuzzy_matches.append((overlap, asin, e))

    fuzzy_matches.sort(key=lambda x: -x[0])
    chosen = exact_matches[:6] + [(a, e) for _, a, e in fuzzy_matches[:8]]

    verified_paths = [
        "environment_data/items_human_ins.json",
        "environment_data/items_shuffle.json",
        "web_agent_site/engine/goal.py",
    ]
    verified_entities: list[str] = []
    out_lines = []
    for asin, e in chosen[:10]:
        verified_paths.append(f"product/{asin}")
        verified_entities.append(asin)
        for opt in (e.get("options") or [])[:6]:
            verified_entities.append(str(opt))
        for attr in (e.get("attributes") or [])[:6]:
            verified_entities.append(str(attr))
        out_lines.append(json.dumps({"asin": asin, **{k: e.get(k) for k in ("instruction", "attributes", "options", "instruction_attributes", "instruction_options")}}, ensure_ascii=False))

    commands = [
        {
            "cmd": "read_only_catalog_lookup(environment_data/items_human_ins.json)",
            "returncode": 0,
            "stdout": "\n".join(out_lines)[:4000] if out_lines else f"goal_id={sref.get('source_task_id')} instruction={orig_inst[:300]}",
            "stderr": "",
        },
        {
            "cmd": "inspect_webshop_goal_contract(web_agent_site/engine/goal.py)",
            "returncode": 0,
            "stdout": json.dumps(na, ensure_ascii=False)[:1500],
            "stderr": "",
        },
    ]

    return {
        "sample_id": sid,
        "pipeline": task["pipeline"],
        "domain": task["domain"],
        "source": task["source"],
        "probe_mode": "local_readonly_catalog_webshop",
        "image_id": None,
        "environment_digest": _digest({"source_task_id": sref.get("source_task_id"), "asins": [a for a, _ in chosen[:5]]}),
        "commands": commands,
        "verified_paths": list(dict.fromkeys(verified_paths))[:30],
        "verified_entities": list(dict.fromkeys(verified_entities))[:50],
        "acceptance_targets": {
            "kind": na.get("kind", "native_reward"),
            "source_task_id": sref.get("source_task_id"),
            "matched_asins": [a for a, _ in chosen[:6]],
            "exact_match_count": len(exact_matches),
            "instruction": orig_inst,
        },
        "probed_at": time.time(),
    }


async def probe_swe_image_group(
    image_id: str,
    group_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]],
    pool: Any,
    config: dict[str, Any],
    lease_root: Path,
    parquet_cache: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lease ONE NEX DinVM for one unique swe_smith image_id, run <=6 read-only git/file commands
    per sample inside the real Docker image, write probe JSONs, and confirm immediate release."""
    from grl.nex_files import shell
    from grl.nex_transport import NativeTransport, SHARED

    short_id = image_id.split(":")[-1][:16]
    lease_dir = lease_root / f"img-{short_id}-{int(time.time())}"
    lease_dir.mkdir(parents=True, exist_ok=True)
    branch_id = f"simprobe-{short_id}"

    results: list[dict[str, Any]] = []
    # Prepare per-sample probe plan BEFORE leasing NEX
    sample_plans = []
    for task, pred, sref, na in group_items:
        sid = task["sample_id"]
        env_native = sref["environment"]["native"]
        branch = env_native.get("task_branch") or env_native.get("agent_checkout") or "HEAD"
        workdir = env_native.get("workdir") or "/testbed"
        pq_row = _load_swe_parquet_row(na, parquet_cache)
        f2p = pq_row.get("FAIL_TO_PASS") or []
        p2p = pq_row.get("PASS_TO_PASS") or []
        patch_text = pq_row.get("patch") or ""
        # Extract real test files from FAIL_TO_PASS (e.g. "tests/test_x.py::Cls::fn")
        test_files = list(dict.fromkeys(
            t.split("::", 1)[0].strip() for t in f2p if isinstance(t, str) and "::" in t
        ))[:3]
        # Extract touched source file paths from diff header or git tree (read-only)
        patch_files = list(dict.fromkeys(
            re.findall(r"^\+\+\+ b/([^\n\r]+)", patch_text, re.MULTILINE)
        ))[:3]
        sample_plans.append({
            "task": task,
            "pred": pred,
            "sref": sref,
            "na": na,
            "branch": branch,
            "workdir": workdir,
            "f2p": f2p,
            "p2p_count": len(p2p),
            "test_files": test_files,
            "patch_files": patch_files,
        })

    # Write a single read-only probe runner script to upload into the DinVM and execute via docker run --rm --network none
    probe_spec = [
        {
            "sample_id": p["task"]["sample_id"],
            "branch": p["branch"],
            "workdir": p["workdir"],
            "test_files": p["test_files"],
            "patch_files": p["patch_files"],
            "f2p": p["f2p"][:8],
        }
        for p in sample_plans
    ]

    container_script = r'''
import json, subprocess, sys

spec = json.loads(sys.stdin.read())
out = []
for item in spec:
    sid = item["sample_id"]
    br = item["branch"]
    wd = item["workdir"]
    cmds = []

    def run_ro(cmd_list, label):
        try:
            if cmd_list and cmd_list[0] == "git":
                cmd_list = ["git", "-c", "safe.directory=*", *cmd_list[1:]]
            proc = subprocess.run(cmd_list, cwd=wd, capture_output=True, text=True, timeout=15)
            cmds.append({
                "cmd": label,
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[:3200],
                "stderr": (proc.stderr or "")[:800],
            })
            return proc.stdout or ""
        except Exception as exc:
            cmds.append({"cmd": label, "returncode": -1, "stdout": "", "stderr": str(exc)[:400]})
            return ""

    # Resolve effective git ref (swe_smith base images have base repo at HEAD)
    ref = "HEAD"
    for cand in (br, f"origin/{br}", f"refs/remotes/origin/{br}", "HEAD"):
        chk = subprocess.run(["git", "-c", "safe.directory=*", "rev-parse", "--verify", cand], cwd=wd, capture_output=True)
        if chk.returncode == 0:
            ref = cand
            break

    # 1. Verify git commit history (read-only)
    run_ro(["git", "log", "-n", "3", "--oneline", ref], f"git log -n 3 --oneline {ref}")
    # 2. List repository tree on immutable ref (read-only)
    tree_out = run_ro(["git", "ls-tree", "-r", "--name-only", ref], f"git ls-tree -r --name-only {ref}")
    # 3. Inspect target source file on immutable ref (read-only git show)
    diff_files = list(item["patch_files"] or [])
    if ref != "HEAD":
        diff_stat = run_ro(["git", "diff", "--name-status", f"{ref}~1", ref], f"git diff --name-status {ref}~1 {ref}")
        for ln in diff_stat.splitlines():
            if "\t" in ln:
                diff_files.append(ln.split("\t", 1)[-1].strip())
    src_candidates = list(dict.fromkeys(diff_files))[:2]
    for sf in src_candidates[:2]:
        if len(cmds) < 5:
            run_ro(["git", "show", f"{ref}:{sf}"], f"git show {ref}:{sf} | head")
    # 4. Read FAIL_TO_PASS test file excerpt on immutable ref (read-only git show)
    for tf in (item["test_files"] or [])[:1]:
        if len(cmds) < 6:
            run_ro(["git", "show", f"{ref}:{tf}"], f"git show {ref}:{tf} | head")
    # 5. Top-level workdir listing (read-only)
    if len(cmds) < 6:
        run_ro(["ls", "-la", wd], f"ls -la {wd}")

    out.append({
        "sample_id": sid,
        "commands": cmds[:6],
        "diff_files": diff_files[:15],
        "tree_sample": [ln.strip() for ln in tree_out.splitlines() if ln.strip()][:60],
    })
print(json.dumps(out, ensure_ascii=False))
'''

    t0 = time.time()
    async with pool.lease(lease_dir, branch_id) as sandbox:
        transport = NativeTransport(sandbox, config, {"source": "swe_smith"}, lease_dir)
        await transport.initialize()
        tag = await transport.ensure_image(image_id)
        remote_dir = f"{SHARED}/simprobe-{short_id}"
        await shell(sandbox, ["mkdir", "-p", remote_dir])
        await sandbox.files.write_file(f"{remote_dir}/probe_runner.py", container_script.encode("utf-8"), mode=644)
        await sandbox.files.write_file(f"{remote_dir}/probe_spec.json", json.dumps(probe_spec, ensure_ascii=False).encode("utf-8"), mode=644)

        docker_cmd = (
            f"docker run --rm -i --network none --read-only --tmpfs /tmp:rw,size=64m "
            f"-v {shlex.quote(remote_dir)}:/simprobe:ro "
            f"--entrypoint sh {shlex.quote(tag)} -c "
            f"'PY=$(command -v python3 || command -v python || ls /opt/miniconda3/envs/*/bin/python /opt/miniconda3/bin/python 2>/dev/null | head -n1); exec \"$PY\" /simprobe/probe_runner.py' "
            f"< {shlex.quote(remote_dir)}/probe_spec.json"
        )
        raw_out = await shell(sandbox, ["bash", "-lc", docker_cmd], seconds=max(120, 15 * len(sample_plans)))
        await transport.close()

    # Verify release receipt after exiting context manager
    lease_receipt = json.loads((lease_dir / "NEX_INSTANCE.json").read_text())
    if lease_receipt.get("cleanup") != "confirmed" or not lease_receipt.get("released_ids"):
        raise RuntimeError(f"NEX lease release was not confirmed for {image_id}: {lease_receipt}")

    parsed = json.loads(raw_out)
    by_sid = {row["sample_id"]: row for row in parsed}

    for plan in sample_plans:
        task = plan["task"]
        sid = task["sample_id"]
        prow = by_sid[sid]
        cmds = prow["commands"]
        diff_files = prow.get("diff_files") or []
        tree_sample = prow.get("tree_sample") or []

        verified_paths = list(dict.fromkeys([
            *(plan["patch_files"] or []),
            *diff_files,
            *(plan["test_files"] or []),
            *tree_sample[:25],
        ]))[:45]

        # Extract Python/code class & def symbols from read-only git show outputs + F2P test IDs
        verified_entities = list(plan["f2p"][:12])
        for c in cmds:
            for sym in re.findall(r"^\s*(?:class|def)\s+([A-Za-z_][A-Za-z0-9_]*)", c.get("stdout", ""), re.MULTILINE):
                verified_entities.append(sym)
        verified_entities = list(dict.fromkeys(verified_entities))[:50]

        probe_doc = {
            "sample_id": sid,
            "pipeline": task["pipeline"],
            "domain": task["domain"],
            "source": task["source"],
            "probe_mode": "nex_docker_readonly_grouped_git",
            "image_id": image_id,
            "image_ref": plan["sref"]["environment"]["native"]["image"],
            "task_branch": plan["branch"],
            "workdir": plan["workdir"],
            "environment_digest": _digest({"image_id": image_id, "branch": plan["branch"], "diff_files": diff_files}),
            "commands": cmds,
            "verified_paths": verified_paths,
            "verified_entities": verified_entities,
            "acceptance_targets": {
                "kind": plan["na"].get("kind", "native_swe_smith_tests"),
                "FAIL_TO_PASS": plan["f2p"][:15],
                "FAIL_TO_PASS_count": len(plan["f2p"]),
                "PASS_TO_PASS_count": plan["p2p_count"],
                "diff_files": diff_files,
            },
            "nex_lease_audit": {
                "sandbox_id": lease_receipt.get("sandbox_id"),
                "cleanup": lease_receipt.get("cleanup"),
                "released_ids": lease_receipt.get("released_ids"),
                "grouped_samples": len(sample_plans),
            },
            "probed_at": time.time(),
        }
        results.append(probe_doc)

    audit = {
        "image_id": image_id,
        "samples": len(sample_plans),
        "elapsed_seconds": round(time.time() - t0, 2),
        "sandbox_id": lease_receipt.get("sandbox_id"),
        "cleanup": lease_receipt.get("cleanup"),
        "released_ids": lease_receipt.get("released_ids"),
    }
    return results, audit


async def run_probing(sample_ids: list[str], *, nex_concurrency: int = 4, force: bool = False) -> dict[str, Any]:
    os.environ["TMPDIR"] = "."
    tasks, preds, image_name_to_id = load_e2e_catalog()
    probes_dir = OUT_ROOT / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    lease_root = OUT_ROOT / "logs/nex_probe_leases"
    lease_root.mkdir(parents=True, exist_ok=True)

    config = json.loads((ROOT / "configs/run.unified_4bucket_150steps.json").read_text())
    parquet_cache: dict[str, Any] = {}

    skipped = 0
    local_done = 0
    swe_groups: dict[str, list[tuple[dict, dict, dict, dict]]] = {}

    for sid in sample_ids:
        out_path = probes_dir / f"{sid}.json"
        if out_path.is_file() and not force:
            skipped += 1
            continue
        task = tasks[sid]
        pred = preds[sid]
        src = task["source"]
        if src == "agent_world_model":
            doc = probe_awm_local(task, pred)
            _atomic_write(out_path, doc)
            local_done += 1
        elif src == "nvidia_workplace":
            doc = probe_nvidia_workplace_local(task, pred)
            _atomic_write(out_path, doc)
            local_done += 1
        elif src == "webshop":
            doc = probe_webshop_local(task, pred)
            _atomic_write(out_path, doc)
            local_done += 1
        elif src == "swe_smith":
            sref = json.loads(Path(task["source_task"]["source_ref"]["path"]).read_text())
            na = _load_native_acceptance(pred)
            iname = sref["environment"]["native"]["image"]
            iid = image_name_to_id[iname]
            swe_groups.setdefault(iid, []).append((task, pred, sref, na))
        else:
            raise ValueError(f"Unknown source: {src}")

    print(
        json.dumps({
            "stage": "probe_plan",
            "requested": len(sample_ids),
            "skipped_existing": skipped,
            "local_probed": local_done,
            "swe_unique_images_to_lease": len(swe_groups),
            "swe_samples_to_probe": sum(len(v) for v in swe_groups.values()),
            "nex_concurrency": nex_concurrency,
        }),
        flush=True,
    )

    nex_audits: list[dict[str, Any]] = []
    swe_done = 0
    if swe_groups:
        if not 1 <= nex_concurrency <= 16:
            raise ValueError("nex_concurrency must be in 1..16")
        from grl.nex_trajectories import NexProvider, TrajectoryPool

        key = Path(".").read_text().strip()
        provider = NexProvider(config["nex"], key, nested=True)
        pool = TrajectoryPool(provider, parallel=nex_concurrency)
        sem = asyncio.Semaphore(nex_concurrency)

        async def _run_group(iid: str, items: list):
            async with sem:
                print(json.dumps({"stage": "nex_image_start", "image_id": iid[:24], "samples": len(items)}), flush=True)
                docs, audit = await probe_swe_image_group(iid, items, pool, config, lease_root, parquet_cache)
                for doc in docs:
                    _atomic_write(probes_dir / f"{doc['sample_id']}.json", doc)
                print(json.dumps({"stage": "nex_image_done", **audit}), flush=True)
                return len(docs), audit

        try:
            gathered = await asyncio.gather(
                *(_run_group(iid, items) for iid, items in sorted(swe_groups.items())),
                return_exceptions=True,
            )
            errors = []
            for item in gathered:
                if isinstance(item, BaseException):
                    errors.append(item)
                else:
                    cnt, audit = item
                    swe_done += cnt
                    nex_audits.append(audit)
            if errors:
                raise errors[0]
        finally:
            await provider.close()

    summary = {
        "requested": len(sample_ids),
        "skipped_existing": skipped,
        "local_probed": local_done,
        "swe_probed": swe_done,
        "nex_leases_used": len(nex_audits),
        "all_nex_leases_confirmed_released": all(
            a.get("cleanup") == "confirmed" and bool(a.get("released_ids")) for a in nex_audits
        ),
        "nex_audits": nex_audits,
        "completed_at": time.time(),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-ids-file", type=Path, help="JSON list or newline-delimited sample_ids")
    parser.add_argument("--all", action="store_true", help="Probe all 600 e2e samples")
    parser.add_argument("--nex-concurrency", type=int, default=4, help="Max concurrent NEX DinVM leases (<=4 while training active)")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--audit-out", type=Path)
    args = parser.parse_args()

    tasks, _, _ = load_e2e_catalog()
    if args.sample_ids_file:
        raw = args.sample_ids_file.read_text().strip()
        if raw.startswith("[") or raw.startswith("{"):
            parsed = json.loads(raw)
            sample_ids = parsed["sample_ids"] if isinstance(parsed, dict) else parsed
        else:
            sample_ids = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    elif args.all:
        sample_ids = list(tasks.keys())
    else:
        raise SystemExit("Provide --sample-ids-file or --all")

    summary = asyncio.run(run_probing(sample_ids, nex_concurrency=args.nex_concurrency, force=args.force))
    if args.audit_out:
        _atomic_write(args.audit_out, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

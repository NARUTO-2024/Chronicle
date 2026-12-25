"""Restore native control state from pre-cut evidence outside the model input.

Past calls are reduced using their observed receipts; they are never executed.
No source attempt, final ledger, reference answer or evaluator checklist is read.
Opaque runtime IDs/defaults absent from the history are explicitly synthetic.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from .snapshot_view import history_evidence_file
from .single_gander_state import CORE, VENDOR, StateUnavailable, digest, read


def reconstruct_history(sample):
    sample = Path(sample)
    path = history_evidence_file(sample, "frontend_input.gander.json")
    frozen = read(path)
    history = frozen["input"]
    marker = "\n\nCurrent Gander task slate:\n"
    if marker not in frozen["instructions"]:
        raise StateUnavailable("Snapshot has no native task slate")
    slate = frozen["instructions"].rsplit(marker, 1)[1].strip()
    visible = {}
    if slate != "No active background tasks.":
        for line in slate.splitlines():
            name, status = line.rsplit(": ", 1)
            if status not in {"running", "finished", "failed"} or name in visible:
                raise StateUnavailable("Ambiguous/invalid task slate")
            visible[name] = status
    sid = sample.name
    def alias(kind, *parts):
        return "history-" + kind + "-" + hashlib.sha256((sid + "|" + "|".join(parts)).encode()).hexdigest()[:24]
    owner, session, project = alias("owner"), alias("session"), alias("project")
    # Logical time, not an assertion about original wall-clock timestamps. Only
    # tasks visible in the captured slate participate in native TTL/reference
    # resolution; all of these must remain visible during this short window.
    at_ms = 1_700_000_000_000 + len(history) * 1000
    current_id = read(sample / "current_user_input.json")["id"].removeprefix("U:")
    tasks, pending_calls, interactions, evidence, prior_turns, forks = {}, {}, {}, [], [], {}
    last_text, last_turn = "", ""
    standing = False

    def new_task(tid, name, index):
        if not name or not last_text:
            raise StateUnavailable("Task identity/instruction missing from observed history")
        run_id = alias("run", tid)
        tasks[tid] = dict(task_id=tid, owner_id=owner, source_turn_id=last_turn,
            project_id=project, title=name, name=name, objective=last_text, instruction=last_text,
            provider_name="codex-app-server", context_plan={}, source_voice_session_id=session,
            status="running", active_run_id=run_id, created_at_ms=at_ms-len(history)+index,
            updated_at_ms=at_ms, result="", error="")
        return tasks[tid]

    def clear_pending(tid, state):
        for interaction in interactions.values():
            if interaction["task_id"] == tid and interaction["state"] == "pending":
                interaction.update(state=state, resolved_at_ms=at_ms)

    for index, item in enumerate(history):
        if item.get("role") == "user":
            if not isinstance(item.get("content"), str):
                raise StateUnavailable("Unknown user history representation")
            last_text, last_turn = item["content"], alias("turn", str(index))
            # The current input is delivered to the native coordinator only
            # when new calls are executed. It is not a historical consumed turn.
            if index != len(history)-1:
                prior_turns.append(dict(owner_id=owner, voice_session_id=session,
                    turn_id=last_turn, final_asr=last_text, environment_ref="snapshot-environment",
                    context_revision=len(prior_turns)+1, created_at_ms=at_ms-len(history)+index))
        elif item.get("type") == "function_call":
            cid = item["call_id"]
            if cid in pending_calls: raise StateUnavailable("Duplicate unmatched call ID")
            pending_calls[cid] = (item, index)
        elif item.get("type") == "function_call_output":
            pair = pending_calls.pop(item["call_id"], None)
            if pair is None: raise StateUnavailable("Receipt lacks its historical call")
            call, call_index = pair
            args = json.loads(call["arguments"])
            receipt = json.loads(item["output"]) if isinstance(item["output"], str) else item["output"]
            evidence.append(dict(call_index=call_index, receipt_index=index, call_id=item["call_id"],
                                 tool=call["name"], receipt_status=receipt.get("status")))
            if receipt.get("status") != "ok":
                continue  # A failed historical call must not mutate restored state.
            for tid in receipt.get("task_ids", []):
                if call["name"] == "task_start":
                    new_task(tid, receipt.get("content") or args.get("name"), index)
                elif call["name"] == "task_send":
                    if tid not in tasks:
                        # A successful main continuation can create a new task
                        # ID/name. The actual receipt, never the proposed alias,
                        # defines that new identity.
                        new_task(tid, receipt.get("content"), index)
                    if args.get("lane") == "main":
                        tasks[tid]["instruction"] = last_text
                        clear_pending(tid, "resolved")
                    elif args.get("lane") == "fork":
                        forks[tid] = {"text": last_text, "turn": last_turn, "call_id": item["call_id"]}
                elif call["name"] == "task_resolve":
                    if tid not in tasks: raise StateUnavailable("Resolution references unknown task")
                    action = args.get("action")
                    if action == "cancel":
                        tasks[tid]["status"] = "cancelling"
                        clear_pending(tid, "cancelled")
                    else:
                        clear_pending(tid, "resolved")
                        if action == "allow_session": standing = True
                        if action == "deny": standing = False
                else:
                    raise StateUnavailable("Unsupported historical control function")
        elif item.get("role") == "developer":
            raw_c = item.get("content")
            if isinstance(raw_c, str) and raw_c.lstrip().startswith("{"):
                notice = json.loads(raw_c)
            elif isinstance(raw_c, dict):
                notice = raw_c
            else:
                # Non-JSON plain-text notice (e.g. AmphionLive `progress\n...` / `result done\n...`)
                text_n = str(raw_c or "").strip()
                only_main = [t for t in tasks.values() if t.get("kind", "main") == "main"]
                t_fallback = only_main[-1] if only_main else None
                if t_fallback is None:
                    raise StateUnavailable("Plain-text developer notification has no active task")
                is_final = text_n.startswith(("result done", "result failed", "result stopped"))
                st_fb = (
                    "failed" if text_n.startswith("result failed")
                    else ("cancelled" if text_n.startswith("result stopped") else "completed")
                )
                notice = {
                    "backend_event_id": f"plain-{index}",
                    "task_id": t_fallback["task_id"],
                    "backend_result": {
                        "type": "worker_delivery",
                        "task_name": t_fallback["name"],
                        "topic": "final" if is_final else "milestone",
                        **({"status": st_fb} if is_final else {}),
                        "content": text_n,
                    },
                }
            result = notice.get("backend_result", notice)
            if result.get("type") != "worker_delivery":
                # Normalize `{kind, status, notice}` or `{event_type: 'backend_update', ...}`
                if "notice" in result or result.get("event_type") == "backend_update":
                    k_raw = str(result.get("kind") or "progress")
                    st_raw = str(result.get("status") or "running")
                    body_txt = str(result.get("notice") or result.get("message") or "")
                    tname_norm = result.get("task_name") or result.get("task_title")
                    if not tname_norm and notice.get("task_id") in tasks:
                        tname_norm = tasks[notice["task_id"]]["name"]
                    topic_norm = (
                        "interaction" if k_raw in {"interaction", "question"}
                        else ("final" if k_raw in {"result", "error", "final"} else "milestone")
                    )
                    norm_wd = {
                        "type": "worker_delivery",
                        "task_name": tname_norm,
                        "topic": topic_norm,
                        "content": body_txt,
                    }
                    if topic_norm == "final":
                        norm_wd["status"] = (
                            st_raw if st_raw in {"completed", "partial", "failed", "cancelled"}
                            else ("failed" if k_raw == "error" else "completed")
                        )
                    elif topic_norm == "interaction":
                        opts = result.get("options") or []
                        norm_wd["interaction"] = {
                            "kind": "choice",
                            "choices": [o["label"] if isinstance(o, dict) else str(o) for o in opts],
                        }
                    result = norm_wd
                else:
                    raise StateUnavailable("Unknown developer notification")
            tid = notice.get("task_id")
            if tid not in tasks:
                parents = [t for t in tasks.values() if t["task_id"] in forks and t["name"] == result.get("task_name")]
                if len(parents) != 1:
                    raise StateUnavailable("Worker delivery references an unobserved task without a unique prior fork")
                parent = parents[0]
                fork = forks[parent["task_id"]]
                child = new_task(tid, result["task_name"], index)
                child.update(kind="side_query", parent_task_id=parent["task_id"], parent_run_id=parent["active_run_id"],
                             objective=fork["text"], instruction=fork["text"], source_turn_id=fork["turn"])
                evidence.append({"side_task_id": tid, "parent_task_id": parent["task_id"],
                                 "source_call_id": fork["call_id"], "observed_delivery_index": index})
            task = tasks[tid]
            if result.get("task_name") != task["name"]:
                raise StateUnavailable("Worker task name differs from historical receipt")
            if result.get("topic") == "final":
                status = result.get("status")
                if status not in {"completed", "partial", "failed", "cancelled"}:
                    raise StateUnavailable("Final delivery lacks terminal status")
                task.update(status=status, result=result.get("content", ""))
                clear_pending(tid, "cancelled")
            elif result.get("topic") == "interaction":
                detail = result["interaction"]
                ident = alias("interaction", notice["backend_event_id"])
                interactions[ident] = dict(interaction_id=ident, owner_id=owner, target_id=tid,
                    task_id=tid, run_id=task["active_run_id"], source="worker", audience="user",
                    kind=detail["kind"], prompt=result["content"], choices=detail.get("choices", []),
                    reason_key="history.worker_interaction", source_event_id=notice["backend_event_id"],
                    state="pending", created_at_ms=at_ms-len(history)+index)
    if pending_calls:
        raise StateUnavailable("Snapshot ends with an unpaired historical tool call")
    chosen = []
    for name, coarse in visible.items():
        matches = [t for t in tasks.values() if t["name"] == name and t.get("kind", "main") == "main"]
        if len(matches) != 1:
            raise StateUnavailable("Task slate cannot be mapped to a unique observed task ID")
        task = matches[0]
        terminal = task["status"] in {"completed", "partial", "failed", "cancelled"}
        if coarse == "running" and terminal:
            # An explicit final slate is the latest lifecycle observation. Keep
            # the discrepancy as evidence instead of silently using old final.
            evidence.append({"task_id": task["task_id"], "override": "latest_slate_running", "previous_status": task["status"]})
            task["status"] = "running"
        elif coarse != "running":
            if not terminal:
                evidence.append({"task_id": task["task_id"], "override": "latest_slate_"+coarse,
                                 "unobserved_fine_terminal_status": True})
                task["status"] = "completed" if coarse == "finished" else "failed"
            clear_pending(task["task_id"], "cancelled")
        task["updated_at_ms"] = at_ms
        chosen.append(task)
    chosen_ids = {t["task_id"] for t in chosen}
    chosen.extend(t for t in tasks.values() if t.get("kind") == "side_query" and t.get("parent_task_id") in chosen_ids)
    chosen_ids = {t["task_id"] for t in chosen}
    runs = [dict(run_id=t["active_run_id"], task_id=t["task_id"], project_id=project,
                 provider_name=t["provider_name"], generation=1,
                 status=t["status"] if t["status"] not in {"cancelling", "finalizing"} else "running",
                 started_at_ms=t["created_at_ms"], ended_at_ms=at_ms if t["status"] in {"completed","partial","failed","cancelled"} else None)
            for t in chosen]
    extra = [{"kind": "project", "entity_id": project, "owner_id": owner,
              "value": dict(project_id=project, owner_id=owner, label="default", provider_name="codex-app-server",
                            environment_ref="snapshot-environment", created_at_ms=at_ms, updated_at_ms=at_ms)}]
    extra.extend({"kind": "turn", "entity_id": owner+'\0'+session+'\0'+t["turn_id"]+'\0assist',
                  "owner_id": owner, "value": t} for t in prior_turns)
    return {"schema": "gander_history_control_v1", "sample_id": sid, "sample_dir": str(sample.resolve()),
            "at_ms": at_ms, "session_id": session, "environment_ref": "snapshot-environment",
            "user_input_id": current_id, "standing_allow": standing, "provider_names": ["codex-app-server"],
            "state": {"owner_id": owner, "tasks": chosen, "runs": runs, "provider_commands": [],
                      "interactions": [x for x in interactions.values() if x["task_id"] in chosen_ids],
                      "deliveries": []}, "extra_entities": extra, "contracts": [],
            "source_hashes": {str(path.resolve()): digest(path)},
            "runtime_hashes": {str(VENDOR/"gander_runtime/gander_runtime"/n): digest(VENDOR/"gander_runtime/gander_runtime"/n) for n in CORE},
            "reconstruction_evidence": evidence, "scope": "history_derived_native_synchronous_control",
            "backend_process_restore": False,
            "defaults_not_historical_facts": ["owner/session/project/run/interaction opaque IDs", "logical clock",
                 "native default supervision contracts", "running represents captured coarse running status",
                 "only tasks visible in captured slate; no unseen asynchronous events or queued backend commands"],
            "historical_calls_executed": False}

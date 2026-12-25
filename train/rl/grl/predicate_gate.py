"""Pre-dispatch hook for a native rollout, executed after the user audio has been bound."""

import asyncio
import copy
import time
from pathlib import Path

from .contracts import canonical_hash
from .io import append, read, rows, write_new
from .predicate_curriculum import data
from .predicate_episode import _is_tool_first, _paired_receipt_followup, bind, observed_grade
from .predicate_recovery import (
    call_docker,
    copy_audio,
    ledger_checkpoint,
    ledger_state,
    persisted_state,
    slot,
)
from .predicate_order import FrameworkMatcherTape, OrderCoordinator, SingleE2ETape
from .predicate_sessions import rebind_provider_fields, session_bindings
from .predicate_tape import actors
from .runtime import atomic


class Gate:
    def __init__(self, config, branch):
        self.config = config
        self.branch = Path(branch)
        self.child = bool(config.get("sibling_cut"))
        self.folder = Path(config["sibling_cut"]) if self.child else slot(config, self.branch)
        self.script = data(config)[3][config["_predicate_sample_id"]]
        self.seen = set()
        self.cut = read(self.folder / "cut.json") if self.child else None
        self.injected = False
        self.frozen = False
        self.primary_cut_saved = False
        self.imperfect_cut_saved = False
        self._pending_tool_first = None
        self.actions = list(rows(self.folder / "policy.jsonl")) if self.child else []
        self.user_index = 0
        self.accepted = {}
        self.order = OrderCoordinator(self.folder, child=self.child)
        self.matcher_tape = FrameworkMatcherTape(self.folder, child=self.child)
        self.e2e_replay = SingleE2ETape(self.folder, child=self.child, order=self.order)
        actors.order = self.order
        actors.matcher_tape = self.matcher_tape
        actors.e2e_replay = self.e2e_replay

    async def audio(self, text, make):
        if self.child and not self.injected:
            tape = list(rows(self.folder / "user.jsonl"))
            record = tape[self.user_index]
            self.user_index += 1
            if record["text"] != text:
                raise ValueError("Simulator delivered a different utterance before cut")
            return copy_audio(record["audio"], self.branch / "replayed_audio")
        audio = await make()
        if not self.child and not self.frozen:
            append(
                self.folder / "user.jsonl", dict(text=text, audio=copy_audio(audio, self.folder / "audio"))
            )
        return audio

    def replay(self, index, prefix):
        if not self.child or self.injected:
            return None
        record = self.actions[index - 1]
        if record["audio_bounds"] != prefix["prefix"]["audio_bounds"]:
            raise ValueError("Restored audio alignment differs from Parent")
        if record["input_ids"] != prefix["prefix"]["input_ids"] or record["audio"] != [
            x["sha256"] for x in prefix["prefix"]["audio_inputs"]
        ]:
            raise ValueError("Restored multimodal prefix differs from Parent")
        context = prefix["prefix"]["context"]
        for key in ("instructions", "tools", "task_slate", "public_and_delivered_history"):
            if record["context"][key] != context[key]:
                raise ValueError("Restored frontend context changed: " + key)
        candidate = copy.deepcopy(record["candidate"])
        if candidate["policy_version"] != prefix["policy_version"]:
            raise ValueError("Stale shared prefix")
        candidate.update(
            replayed_parent_prefix_hash=candidate["prefix_hash"], prefix_hash=prefix["prefix_hash"]
        )
        return candidate

    @staticmethod
    def active_runs(state, frontend=None):
        # The frozen harness uses queued/running/waiting for non-terminal runs.
        # 1. A task with run_blocked=True is quiescent on a run-scoped backend
        #    interaction (requestUserInput / requestApproval) and will not send
        #    a Codex inference request until task_respond arrives.
        # 2. A native_fork side query runs an ephemeral Codex thread on
        #    provider_run._side_query without creating a ledger run; include
        #    its active thread so align_backend/covers_runs tracks both threads.
        blocked_runs = {
            t.get("active_run_id")
            for t in state["ledger"].get("list_tasks", [])
            if t.get("run_blocked") and t.get("active_run_id")
        }
        runs = [
            r
            for r in state["ledger"]["list_runs"]
            if r["status"] in {"queued", "running", "waiting"}
            and r.get("run_id") not in blocked_runs
        ]
        gateway = getattr(frontend, "gateway", None) if frontend is not None else None
        runtime_runs = getattr(gateway, "_runtime_runs", None)
        if isinstance(runtime_runs, dict):
            seen_threads = {r.get("backend_session_id") for r in runs if r.get("backend_session_id")}
            for run_id, worker_run in runtime_runs.items():
                provider_run = getattr(worker_run, "provider_run", None)
                side = getattr(provider_run, "_side_query", None)
                if side is None:
                    continue
                done = getattr(side, "done", None)
                if done is not None and done.done():
                    continue
                thread_id = getattr(side, "thread_id", None)
                if thread_id and thread_id not in seen_threads:
                    seen_threads.add(thread_id)
                    runs.append({"run_id": f"{run_id}:side_query", "backend_session_id": thread_id})
        return runs

    async def align_backend(self, decision, frontend):
        if self.frozen or self.injected or decision["input_event"]["source"] != "user":
            return
        ident = decision["input_event"]["input_id"]
        if not bind(self.script, decision, self.branch, set(self.seen), self.accepted.get(ident)):
            return
        if self.child and decision["input_event"]["delivery_seq"] != self.cut["seq"]:
            return
        actors.hold()
        # Allow a native shell/business operation already underway to reach its next
        # model request. Its output stays queued while this accepted USER is handled.
        deadline = time.monotonic() + self.config["rollout"]["no_progress_seconds"] / 2
        while time.monotonic() < deadline:
            state = self.state(frontend)
            if actors.covers_runs(self.active_runs(state, frontend)):
                break
            await asyncio.sleep(0.2)
        return True

    def state(self, frontend):
        queue = []
        for item in tuple(frontend._queue._queue):
            if not isinstance(item, dict):
                raise ValueError("Unserializable native delivery in queue")
            queue.append(
                {
                    k: (v.done() if isinstance(v, asyncio.Future) else copy.deepcopy(v))
                    for k, v in item.items()
                }
            )
        return {
            "ledger": simulator_witness(ledger_state(frontend)),
            "slate": frontend.coordinator.task_tools.system_prompt_slate(),
            "pending_deliveries": queue,
            "actor_offsets": dict(actors.offsets),
            "pending_actor_requests": {f"{role}-{i}": v for (role, i), v in actors.pending.items()},
        }

    def _snapshot_cut_directory(self, cut_dir: Path, cut_payload: dict, frontend):
        """Materialize a self-contained pre-dispatch cut directory under self.folder/cuts/<decision_id>."""
        import os
        import shutil

        cut_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name in (
            "policy.jsonl",
            "user.jsonl",
            "causal_order.jsonl",
            "clocks.jsonl",
            "event_clock_version",
            "framework_matcher.jsonl",
            "e2e_events.jsonl",
            "latest_state.json",
        ):
            src_file = self.folder / name
            if src_file.is_file():
                shutil.copyfile(src_file, cut_dir / name)
        for role_prefix in ("user_simulator-", "backbrain-"):
            for actor_file in self.folder.glob(f"{role_prefix}*.json"):
                if actor_file.is_file():
                    shutil.copyfile(actor_file, cut_dir / actor_file.name)
        src_docker = self.folder / "docker"
        dst_docker = cut_dir / "docker"
        dst_docker.mkdir(exist_ok=True, mode=0o700)
        for dname in ("bundle.tar", "archive.json"):
            sf = src_docker / dname
            df = dst_docker / dname
            if sf.is_file():
                df.unlink(missing_ok=True)
                try:
                    os.link(sf, df)
                except OSError:
                    shutil.copyfile(sf, df)
        src_ledger = self.folder / "ledger.sqlite"
        if src_ledger.is_file():
            shutil.copyfile(src_ledger, cut_dir / "ledger.sqlite")
        atomic(cut_dir / "cut.json", cut_payload)

    def _capture_pre_dispatch_cut(self, d, node, seq, frontend, before):
        """Save Docker + ledger + harness/simulator cut into cuts/<decision_id> (and root cut.json if primary or empty)."""
        cut_dir = self.folder / "cuts" / d["decision_id"]
        try:
            state = self.state(frontend)
            issues = []
            if state != before:
                issues.append("Native task progressed during checklist judgment")
            active = self.active_runs(state, frontend)
            if not actors.covers_runs(active):
                issues.append("Active backend runs lack matching pending Codex inference requests")
            saved = persisted_state(self.branch)
            ledger_hash = ledger_checkpoint(frontend, self.folder / "ledger.sqlite")
            call_docker(self.config, "grl-predicate-save")
            if self.state(frontend) != state:
                issues.append("Asynchronous state changed while saving cut")
            cut_payload = dict(
                seq=seq,
                wall_clock=time.time(),
                node_id=node["node_id"],
                decision_id=d["decision_id"],
                prefix_hash=d["prefix_hash"],
                harness=state,
                simulator_witness=simulator_witness(saved),
                simulator=saved,
                ledger_hash=ledger_hash,
                recovery_issues=issues,
                policy_version=d["candidates"][0]["policy_version"],
            )
            self._snapshot_cut_directory(cut_dir, cut_payload, frontend)
            if not (self.folder / "cut.json").is_file() or not issues:
                atomic(self.folder / "cut.json", cut_payload)
            if issues and not (self.folder / "cut.json").is_file():
                atomic(
                    self.branch / "cut_unavailable.json",
                    dict(node=node["node_id"], decision_id=d["decision_id"], reason="; ".join(issues)),
                )
            return issues
        except Exception as exc:
            cut_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            atomic(
                cut_dir / "cut_unavailable.json",
                dict(node=node["node_id"], decision_id=d["decision_id"], reason=str(exc)),
            )
            if not (self.folder / "cut.json").is_file():
                atomic(self.branch / "cut_unavailable.json", dict(node=node["node_id"], reason=str(exc)))
            return [str(exc)]

    def _fallback_budget_op(self, op: str) -> bool:
        """Coordinate batch-wide fallback Docker cut saves so at most cap sandboxes save fallback cuts,
        and zero speculative fallback saves run once any Tier-1 primary cut exists in the batch."""
        import fcntl
        import json

        cap = int(self.config.get("rollout", {}).get("max_fallback_siblings_per_batch", 8))
        if cap <= 0 and op != "mark_primary":
            return False
        step_dir = self.folder.parent
        step_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_file = step_dir / ".fallback_cut_budget.lock"
        state_file = step_dir / ".fallback_cut_budget.json"
        slot_id = self.folder.name
        with lock_file.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                data = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
            except Exception:
                data = {}
            has_any_primary = bool(data.get("has_any_primary", False))
            confirmed = set(data.get("confirmed", []))
            provisional = set(data.get("provisional", []))
            allowed = False
            if op == "mark_primary":
                has_any_primary = True
                provisional.discard(slot_id)
                confirmed.discard(slot_id)
                allowed = True
            elif op == "claim_provisional":
                if not has_any_primary and slot_id not in confirmed and (
                    slot_id in provisional or len(confirmed) + len(provisional) < cap
                ):
                    provisional.add(slot_id)
                    allowed = True
            elif op == "confirm_imperfect":
                provisional.discard(slot_id)
                if not has_any_primary and (slot_id in confirmed or len(confirmed) < cap):
                    confirmed.add(slot_id)
                    allowed = True
            elif op == "release_provisional":
                provisional.discard(slot_id)
                allowed = True
            atomic(
                state_file,
                {
                    "has_any_primary": has_any_primary,
                    "confirmed": sorted(confirmed),
                    "provisional": sorted(provisional),
                },
            )
            return allowed

    def _freeze_all_tapes(self):
        self.frozen = True
        self.order.freeze()
        self.matcher_tape.frozen = True
        self.e2e_replay.freeze()
        actors.resume()

    async def before_dispatch(self, d, frontend):
        seq = d["input_event"]["delivery_seq"]
        node = bind(self.script, d, self.branch, self.seen, self.accepted.get(d["input_event"]["input_id"]))
        if self.child:
            if self.injected or seq < self.cut["seq"]:
                return
            try:
                if not node or node["node_id"] != self.cut["node_id"] or seq != self.cut["seq"]:
                    raise ValueError("Restored native decision is not the same required node")
                if self.e2e_replay.active:
                    await self.e2e_replay.wait_until_drained(timeout=self.order.timeout)
                    await self.order.wait_until_drained(timeout=self.order.timeout)
                state = self.state(frontend)
                parent_harness = self.cut["harness"]
                bindings = session_bindings(parent_harness["ledger"]["list_runs"], state["ledger"]["list_runs"])
                expected_harness = rebind_provider_fields(parent_harness, bindings)
                if state != expected_harness:
                    atomic(self.branch / "restore_harness_diff.json",
                           {k: {"expected": expected_harness.get(k), "actual": state.get(k)}
                            for k in state.keys() | expected_harness.keys()
                            if state.get(k) != expected_harness.get(k)})
                    raise ValueError("Restored harness or actor cursor differs")
                current = persisted_state(self.branch)
                if simulator_witness(current) != self.cut["simulator_witness"]:
                    atomic(self.branch / "restore_simulator_diff.json",
                           {"expected": self.cut["simulator_witness"], "actual": simulator_witness(current)})
                    raise ValueError("Restored simulator facts, timers, or pending deliveries differ")
                # The native coordinator, simulator and relay share this worker's event loop.
                # Docker I/O is served by the independent NEX controller. Keep local delivery
                # quiescent until the entire pre-dispatch transaction has been restored.
                call_docker(self.config, "grl-predicate-restore")
                if self.state(frontend) != state:
                    raise ValueError("Asynchronous state changed during restore")
                ledger_digest = ledger_checkpoint(frontend, self.folder / "ledger.sqlite", restore=True,
                                                  session_ids=bindings, expected_digest=self.cut["ledger_hash"])
                if ledger_digest != self.cut["ledger_hash"]:
                    raise ValueError("Ledger recovery digest differs")
                native = getattr(frontend, "_grl_episode_state", None)
                if native is not None:
                    restored = copy.deepcopy(self.cut["simulator"]["state.json"])
                    restored["thread_id"] = native.data.get("thread_id")
                    native.data.clear()
                    native.data.update(restored)
                    native.save()
                demo = read(self.config["sibling_teacher"])
                candidate = d["candidates"][0]
                candidate.update(
                    token_ids=demo["token_ids"],
                    output=demo["output"],
                    teacher_injected=True,
                    old_logprobs=[],
                    policy_version=d["candidates"][0]["policy_version"],
                )
                candidate.update(
                    spans=copy.deepcopy(demo["spans"]),
                    benchmark_output=demo["benchmark_output"],
                    raw_text=demo["raw_text"],
                )
                for s in candidate["spans"]:
                    s["submitted"] = False
                self.injected = True
                actors.clock_offset = self.cut["wall_clock"] - time.time()
                actors.resume()
                self.order.release()
                self.e2e_replay.release()
                atomic(
                    self.branch / "injection.json",
                    dict(
                        teacher_hash=canonical_hash(demo),
                        seq=seq,
                        node_id=node["node_id"],
                        docker_archive=read(self.folder / "docker/archive.json")["sha256"],
                        harness_hash=canonical_hash(parent_harness),
                        backend_session_bindings=bindings,
                        simulator_hash=canonical_hash(self.cut["simulator_witness"]),
                    ),
                )
            except BaseException:
                self.order.release()
                self.e2e_replay.release()
                actors.abort()
                raise
            return
        # Resolve any pending tool-first (d1, d2) receipt-window grade before recording d2.
        if self._pending_tool_first is not None:
            pending_node, pending_d1, had_provisional_cut = self._pending_tool_first
            self._pending_tool_first = None
            paired = _paired_receipt_followup([pending_d1, d], 0)
            if paired is not None:
                _, receipts = paired
                p_path = self.branch / "predicates" / (pending_d1["decision_id"] + ".json")
                prev_cached = read(p_path) if p_path.is_file() else None
                if self.frozen:
                    upgraded = await asyncio.to_thread(
                        observed_grade, self.config, self.script, pending_node, pending_d1, followup=d, receipts=receipts
                    )
                else:
                    upgraded = observed_grade(
                        self.config, self.script, pending_node, pending_d1, followup=d, receipts=receipts
                    )
                if prev_cached is not None:
                    pre_p = self.branch / "predicates_pre_receipt" / (pending_d1["decision_id"] + ".json")
                    if not pre_p.exists():
                        write_new(pre_p, prev_cached)
                atomic(p_path, upgraded)
                if had_provisional_cut and not self.frozen:
                    up_primary = any(r["bits"] and 0 in r["bits"][2:] for r in upgraded["by_task"].values())
                    up_imperfect = any(r["bits"] and 0 in r["bits"] for r in upgraded["by_task"].values())
                    p_cut_file = self.folder / "cuts" / pending_d1["decision_id"] / "cut.json"
                    p_clean = p_cut_file.is_file() and not read(p_cut_file).get("recovery_issues")
                    if up_primary and p_clean:
                        atomic(self.folder / "cut.json", read(p_cut_file))
                        (self.branch / "cut_unavailable.json").unlink(missing_ok=True)
                        self.primary_cut_saved = True
                        self._fallback_budget_op("mark_primary")
                        self._freeze_all_tapes()
                    elif up_imperfect and not self.imperfect_cut_saved and p_clean and self._fallback_budget_op("confirm_imperfect"):
                        self.imperfect_cut_saved = True
                    else:
                        self._fallback_budget_op("release_provisional")
                        if not up_primary:
                            import shutil
                            shutil.rmtree(self.folder / "cuts" / pending_d1["decision_id"], ignore_errors=True)

        if not self.frozen:
            append(
                self.folder / "policy.jsonl",
                dict(
                    input_ids=d["prefix"]["input_ids"],
                    audio=[x["sha256"] for x in d["prefix"]["audio_inputs"]],
                    candidate=d["candidates"][0],
                    original_prefix_hash=d["prefix_hash"],
                    context=d["prefix"]["context"],
                    audio_bounds=d["prefix"]["audio_bounds"],
                    input_event=d["input_event"],
                ),
            )
            atomic(self.folder / "latest_state.json", persisted_state(self.branch))
        if not node:
            actors.release_hold()
            return
        path = self.branch / "predicates" / (d["decision_id"] + ".json")
        before = None
        if not self.frozen:
            actors.hold()
            before = self.state(frontend)
        try:
            if path.exists():
                event = read(path)
            else:
                if self.frozen:
                    event = await asyncio.to_thread(observed_grade, self.config, self.script, node, d)
                else:
                    event = observed_grade(self.config, self.script, node, d)
                write_new(path, event)
            if self.frozen:
                return
            is_tf = bool(d.get("candidates") and _is_tool_first(d["candidates"][0]))
            has_primary = any(r["bits"] and 0 in r["bits"][2:] for r in event["by_task"].values())
            has_imperfect = any(r["bits"] and 0 in r["bits"] for r in event["by_task"].values())
            if is_tf:
                had_cut = False
                if not self.primary_cut_saved:
                    if has_primary:
                        issues = self._capture_pre_dispatch_cut(d, node, seq, frontend, before)
                        had_cut = not bool(issues)
                    elif not self.imperfect_cut_saved and any(r["bits"] is not None for r in event["by_task"].values()):
                        if self._fallback_budget_op("claim_provisional"):
                            issues = self._capture_pre_dispatch_cut(d, node, seq, frontend, before)
                            had_cut = not bool(issues)
                            if not had_cut:
                                self._fallback_budget_op("release_provisional")
                self._pending_tool_first = (node, copy.deepcopy(d), had_cut)
                return
            if has_primary and not self.primary_cut_saved:
                issues = self._capture_pre_dispatch_cut(d, node, seq, frontend, before)
                if not issues:
                    (self.branch / "cut_unavailable.json").unlink(missing_ok=True)
                    self.primary_cut_saved = True
                    self._fallback_budget_op("mark_primary")
                    self._freeze_all_tapes()
                return
            if has_imperfect and not self.imperfect_cut_saved and not self.primary_cut_saved:
                if self._fallback_budget_op("claim_provisional"):
                    issues = self._capture_pre_dispatch_cut(d, node, seq, frontend, before)
                    if not issues and self._fallback_budget_op("confirm_imperfect"):
                        self.imperfect_cut_saved = True
                    else:
                        self._fallback_budget_op("release_provisional")
        finally:
            if not self.frozen:
                actors.release_hold()


def simulator_witness(state):
    """Compare logical state exactly, omitting only host wall-clock receipt timestamps."""
    clocks = {
        "created_at",
        "updated_at",
        "accepted_at",
        "started_at",
        "finished_at",
        "observed_at",
        "requested_at",
        "last_lookup_at",
        "deadline",
        "timestamp",
        "at",
        "last_updated_at",
        "api_seconds_excluded",
        "last_progress_at",
        "started_at_ms",
        "ended_at_ms",
        "updated_at_ms",
        "created_at_ms",
    }

    threads = {}

    def normalize(x):
        if isinstance(x, list):
            return [normalize(v) for v in x]
        if isinstance(x, dict):
            result = {}
            for k, v in sorted(x.items()):
                if k in clocks:
                    continue
                if k == "thread_id" and isinstance(v, str):
                    result[k] = threads.setdefault(v, len(threads))
                else:
                    result[k] = normalize(v)
            return result
        return x

    if not state:
        raise ValueError("No persisted native simulator state at cut")
    return normalize(state)

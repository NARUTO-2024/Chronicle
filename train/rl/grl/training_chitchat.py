"""Training overrides for the published idle runner. One process owns one rollout."""
from __future__ import annotations

from copy import deepcopy
from functools import wraps
from pathlib import Path

from .contracts import canonical_hash
from .io import read, rows


POLICY = {"nodes_per_script": 3, "idle_poll_seconds": 10, "probability_per_idle_poll": 0.05}


def selected_nodes(script):
    """Take the first three authored nodes in release order, retaining their IDs and text."""
    nodes = script.get("chitchat_nodes", [])
    if len(nodes) < POLICY["nodes_per_script"]:
        raise ValueError(f"Training script has only {len(nodes)} authored chitchat nodes")
    for node in nodes:
        if node.get("kind") != "chitchat" or any(
            not isinstance(node.get(key), str) or not node[key].strip() for key in ("id", "anchor", "user", "reply")
        ):
            raise ValueError("Incomplete authored chitchat node")
    if len({node["id"] for node in nodes}) != len(nodes):
        raise ValueError("Duplicate authored chitchat node ID")
    task_ids = {node.get("id", node.get("node_id")) for node in script.get("agenda", script.get("nodes", []))}
    if any(node["id"] in task_ids for node in nodes):
        raise ValueError("Chitchat node ID also appears in the task agenda")
    return deepcopy(nodes[:POLICY["nodes_per_script"]])


def report(source, nodes):
    return {**POLICY, "source_count": len(source["chitchat_nodes"]),
            "source_nodes_sha256": canonical_hash(source["chitchat_nodes"]),
            "selected_ids": [n["id"] for n in nodes], "selected_nodes_sha256": canonical_hash(nodes)}


def install_poll(benchmark):
    """Keep the benchmark runner, receipt protocol, clock and RNG; replace its poll threshold."""
    import os
    chitchat_bank = Path(__file__).resolve().parents[2] / "chitchat_sft/task_grounded_v2"
    if chitchat_bank.is_dir():
        os.environ.setdefault("GANDER_CHITCHAT_ROOT", str(chitchat_bank))
    if getattr(benchmark.IdlePoll, "_rl_policy", None) == POLICY:
        return
    if benchmark.PERIOD != POLICY["idle_poll_seconds"]:
        raise ValueError("Benchmark idle poll interval changed")

    class TrainingIdlePoll(benchmark.IdlePoll):
        _rl_policy = POLICY

        def choose(self, allowed, delivered):
            now = self.clock()
            if now < self.next_poll:
                return None
            self.next_poll = now + benchmark.PERIOD
            if not allowed or len(delivered) >= POLICY["nodes_per_script"]:
                return None
            unused = [node for node in self.nodes if node["id"] not in delivered]
            if unused and self.rng.random() < POLICY["probability_per_idle_poll"]:
                return self.rng.choice(unused)
            return None

    benchmark.IdlePoll = TrainingIdlePoll


def install_multitask(benchmark, audit):
    """The native collector imports attach at run time and freezes exactly what it receives."""
    install_poll(benchmark)
    original_attach = benchmark.attach

    @wraps(original_attach)
    def attach(script, group, sample_id, **kwargs):
        original = original_attach(script, group, sample_id, **kwargs)
        if group != "training":
            return original
        nodes = selected_nodes(original)
        audit(report(original, nodes))
        return {**original, "chitchat_nodes": nodes}

    benchmark.attach = attach


def accepted_references(directory, attempt, *, multitask):
    """Join a private reference to an actual accepted delivery, never to a similar question."""
    attempt = Path(attempt)
    if multitask:
        accepted = {}
        public = attempt / "public_dialogue.jsonl"
        for m in rows(public) if public.is_file() else ():
            if m.get("role") == "user" and m.get("speech_kind") == "chitchat":
                accepted[m["id"]] = (m["node_id"], m["text"])
        script_path = attempt / "frozen/script.json"
    else:
        state = attempt / "state.json"
        receipts = read(state).get("receipts", {}) if state.is_file() else {}
        accepted = {ident: (r["node_id"], r["utterance"]) for ident, r in receipts.items()
                    if r.get("purpose") == "chitchat" and r.get("accepted_at") is not None}
        script_path = Path(directory) / "effective_runtime_script.json"
    if not accepted:
        return {}
    nodes = {n["id"]: n for n in read(script_path)["chitchat_nodes"]}
    result = {}
    for ident, (node_id, text) in accepted.items():
        node = nodes[node_id]
        if text != node["user"]:
            raise ValueError("Accepted chitchat utterance differs from the frozen script")
        result[ident] = {"node_id": node_id, "question": text, "reference_reply": node["reply"]}
    return result

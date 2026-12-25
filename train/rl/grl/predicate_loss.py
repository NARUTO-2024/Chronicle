"""Export and reduce the five predicate/sibling training signals on native tokens."""

import math
from statistics import fmean, pstdev

from .contracts import canonical_hash, prefix_fingerprint
from .predicate_curriculum import LOSS

CHANNELS = ("independent", "node", "terminal", "sibling", "bc")
FIELDS = tuple("signal_" + c for c in CHANNELS)
SHARED_JOINT = "shared_joint"

# Duplex-only streaming frame tokens (chunk/turn boundaries) are illegal in
# turn-based modes (E2E, single_step, kaiyuan_qa). Never applied to duplex mode.
# Penalty is intentionally mild (-0.5, matching terminal reward scale, capped
# at 4 tokens/decision) to suppress E2E leakage without degrading duplex ability.
FORBIDDEN_TURN_BASED_TOKEN_IDS = frozenset({
    151716,  # <|turn_bos|>
    151717,  # <|turn_eos|>
    151718,  # <|chunk_eos|>
    151719,  # <|chunk_bos|>
    151720,  # <|chunk_tts_bos|>
    151721,  # <|chunk_tts_eos|>
})
FORBIDDEN_TURN_BASED_PENALTY = -0.5
MAX_PENALIZED_FORBIDDEN_TOKENS_PER_DECISION = 4
INCOMPLETE_GENERATION_PENALTY = -0.3
INCOMPLETE_GENERATION_TAIL_TOKENS = 256
CONTEXT_EXHAUSTED_PENALTY = -0.3
CONTEXT_EXHAUSTED_USER_LAST_TURNS = 2
CONTEXT_EXHAUSTED_NONUSER_MIN_TOKENS = 256
CONTEXT_EXHAUSTED_NONUSER_MAX_TURNS = 2
CONTEXT_EXHAUSTED_TAIL_TOKENS = 256
MIN_CHANNEL_TOKENS = {
    "independent": 256,
    "node": 2048,
    "terminal": 2048,
    "sibling": 512,
    "bc": 256,
}
BC_TOKEN_NLL_CAP = 5.0


def _tail_penalty_signal(length, penalty, tail_tokens):
    if length <= 0:
        return []
    if tail_tokens is None or tail_tokens <= 0 or length <= tail_tokens:
        return [penalty] * length
    prefix_zeros = length - tail_tokens
    return [0.0] * prefix_zeros + [penalty] * tail_tokens


def configure_multitask_terminal_reward(config, script, branch):
    """Record how this run assigns joint acceptance without modifying native per-task evidence."""
    if len(script["tasks"]) > 1 and config["predicate_sibling"].get("multitask_terminal_reward") == SHARED_JOINT:
        branch["task_reward"]["training_terminal_reward_source"] = SHARED_JOINT


def native_outcomes(script, branch):
    reward = branch.get("task_reward", {})
    if reward.get("status") not in ("valid", "ok"):
        return {}
    if len(script["tasks"]) > 1 and reward.get("training_terminal_reward_source") == SHARED_JOINT:
        if branch.get("status") not in {"complete", "completed", "succeeded", "record_complete"}:
            return {}
        values = dict.fromkeys(script["tasks"], reward.get("y"))
    elif len(script["tasks"]) == 1:
        values = {next(iter(script["tasks"])): reward.get("native_y", reward.get("y"))}
    else:
        # Releases without a shared-joint assignment require independent verifier receipts.
        values = {
            k: r.get("y")
            for k, r in (
                reward.get("per_task") or (reward.get("evidence") or {}).get("per_task", {})
            ).items()
            if k in script["tasks"] and r.get("status") == "valid" and r.get("evidence")
        }
    return {k: int(v) for k, v in values.items() if type(v) in (int, float) and v in (0, 1)}


def node_values(script, branch, task, *, alpha_pred=0.4, alpha_usr=0.0):
    seen = {v["node_id"]: v for v in branch.get("predicate_events", [])}
    values = {}
    for node in script["predicates"]:
        if task not in node["task_scope"]:
            continue
        ident = node["node_id"]
        w = node["weight_by_task"][task]
        event = seen.get(ident)
        if event is None:
            values[ident] = 0.0
            continue
        verdict = event.get("by_task", {}).get(task)
        if verdict is None or verdict.get("bits") is None:
            return None
        bits = verdict["bits"]
        if len(bits) != 4 or any(type(b) is not int or b not in (0, 1) for b in bits):
            raise ValueError("Invalid node checklist")
        q_val = fmean(bits)
        if alpha_usr > 0.0:
            uexp = event.get("user_experience")
            if not isinstance(uexp, dict) or uexp.get("score") is None:
                return None
            s_val = float(uexp["score"])
            if not (0.0 <= s_val <= 1.0):
                raise ValueError(f"Invalid user experience score: {s_val!r}")
            node_mix = alpha_pred * q_val + alpha_usr * s_val
        else:
            node_mix = alpha_pred * q_val
        values[ident] = (w["numerator"] / w["denominator"]) * node_mix
    return values


def first_error(script, branch):
    failed = {t for t, y in native_outcomes(script, branch).items() if y == 0}
    for event in sorted(branch.get("predicate_events", []), key=lambda v: v["delivery_seq"]):
        applicable = failed.intersection(event["task_scope"])
        if not applicable:
            continue
        judged = {t: event["by_task"].get(t) for t in applicable}
        errors = [t for t, r in judged.items() if r and r.get("bits") and 0 in r["bits"][2:]]
        if errors:
            return event, sorted(errors)
        if any(not r or not r.get("bits") for r in judged.values()):
            break
    return None


def first_imperfect_node(script, branch):
    """Fallback selector: on a y=0 branch, pick the first required node whose checklist is < 4/4."""
    failed = {t for t, y in native_outcomes(script, branch).items() if y == 0}
    for event in sorted(branch.get("predicate_events", []), key=lambda v: v["delivery_seq"]):
        applicable = failed.intersection(event["task_scope"])
        if not applicable:
            continue
        judged = {t: event["by_task"].get(t) for t in applicable}
        errors = [t for t, r in judged.items() if r and r.get("bits") and 0 in r["bits"]]
        if errors:
            return event, sorted(errors)
        if any(not r or not r.get("bits") for r in judged.values()):
            break
    return None


def sampled(decision, version, sampling):
    c = decision["candidates"][0]
    if (
        c.get("sampling") != sampling
        or c.get("teacher_injected")
        or not c.get("generation_complete")
        or c.get("policy_version") != version
        or c.get("prefix_hash") != decision["prefix_hash"]
    ):
        raise ValueError("Incomplete or stale sampled training action")
    return c


def collect_rows(batch, scripts, sampling, weights, max_length, *, config=None):
    if set(weights) != set(CHANNELS):
        raise ValueError("Specify all five loss coefficients")
    ablation = ((config or {}).get("sim_backbrain") or {}).get("ablation_mode")
    if ablation not in (None, "terminal_only", "no_graph_dep", "no_sibling"):
        raise ValueError(f"Unknown sim_backbrain.ablation_mode: {ablation!r}")
    out, audit = [], []
    version = batch["policy_version"]
    seen_decision_ids = set()
    forbidden_stats = {"rows": 0, "occurrences": 0, "penalized_tokens": 0, "token_counts": {}}

    def emit(ident, prefix, tokens, old, signals):
        if not tokens:
            return
        if old is not None and (
            len(tokens) != len(old) or any(not math.isfinite(x) or x > 1e-5 for x in old)
        ):
            raise ValueError("Invalid behavior-policy log probabilities")
        n = len(tokens)
        if any(len(xs) != n for xs in signals.values()):
            raise ValueError("Loss signals are not aligned to the sampled action")
        if "bc" not in signals:
            bad_indices = [i for i, tok in enumerate(tokens) if tok in FORBIDDEN_TURN_BASED_TOKEN_IDS]
            if bad_indices:
                signals = {name: list(xs) for name, xs in signals.items()}
                penalty_channel = "terminal" if "terminal" in signals else next(iter(signals))
                penalized = 0
                for rank, idx in enumerate(bad_indices):
                    tok_key = str(tokens[idx])
                    forbidden_stats["token_counts"][tok_key] = forbidden_stats["token_counts"].get(tok_key, 0) + 1
                    for xs in signals.values():
                        if xs[idx] > 0:
                            xs[idx] = 0.0
                    if rank < MAX_PENALIZED_FORBIDDEN_TOKENS_PER_DECISION:
                        signals[penalty_channel][idx] = min(
                            float(signals[penalty_channel][idx]),
                            FORBIDDEN_TURN_BASED_PENALTY,
                        )
                        penalized += 1
                forbidden_stats["rows"] += 1
                forbidden_stats["occurrences"] += len(bad_indices)
                forbidden_stats["penalized_tokens"] += penalized
        if not any(any(xs) for xs in signals.values()):
            return
        mask = [int(any(xs[i] for xs in signals.values())) for i in range(n)]
        if not any(mask[: max(0, max_length - len(prefix["input_ids"]))]):
            return
        row = dict(
            id=ident,
            policy_version=version,
            prefix=prefix,
            prefix_hash=prefix_fingerprint(prefix),
            token_ids=tokens,
            loss_version=LOSS,
            loss_mask=mask,
            advantages=mask,
            sampling=sampling,
            sampling_config_hash=canonical_hash(sampling),
        )
        if old is not None:
            row["old_logprobs"] = old
        for name, xs in signals.items():
            row["signal_" + name] = xs
        out.append(row)

    for g in batch["groups"]:
        if g.get("policy_version") != version:
            raise ValueError("Mixed policy versions")
        parents = g["branches"]
        if g.get("mode") == "independent":
            scored = [b for b in parents if b["task_reward"]["status"] == "valid"]
            scores = [b["task_reward"]["score"] for b in scored]
            if len(parents) != 8:
                raise ValueError("Expected eight fresh candidates")
            if len(scores) < 2 or pstdev(scores) == 0:
                continue
            for b, s in zip(scored, scores, strict=True):
                (a,) = b["prediction"]["actions"]
                n = len(a["token_ids"])
                if b["policy_version"] != version:
                    raise ValueError("Stale independent rollout")
                emit(
                    b["branch_id"],
                    a["prefix"],
                    a["token_ids"],
                    a["old_logprobs"],
                    {"independent": [(s - fmean(scores)) / pstdev(scores)] * n},
                )
            continue
        if len(parents) != 4:
            raise ValueError("Expected four autonomous parents")
        script = scripts[g["sample_id"]]
        if config is not None:
            for branch in parents:
                configure_multitask_terminal_reward(config, script, branch)
        if ablation == "terminal_only":
            valid_branches = []
            for b in parents:
                outcomes = native_outcomes(script, b)
                if not outcomes:
                    continue
                y = int(all(v == 1 for v in outcomes.values()))
                valid_branches.append((b, y))
                record = dict(
                    group=g["group_id"],
                    parent=b["branch_id"],
                    task="joint",
                    y=y,
                    nodes=None,
                    R=float(y),
                    ablation="terminal_only",
                )
                if b["task_reward"].get("training_terminal_reward_source") == SHARED_JOINT:
                    record["terminal_reward_source"] = SHARED_JOINT
                audit.append(record)
            if len(valid_branches) >= 2:
                ys = [y for _, y in valid_branches]
                mean_y = fmean(ys)
                std_y = pstdev(ys)
                if std_y > 1e-8:
                    for b, y in valid_branches:
                        adv = (y - mean_y) / (std_y + 1e-8)
                        for d in b["decisions"]:
                            if d["input_event"]["source"] not in ("user", "harness"):
                                continue
                            cands = d.get("candidates") or []
                            if not cands or not cands[0].get("generation_complete") or cands[0].get("teacher_injected"):
                                continue
                            c = sampled(d, version, sampling)
                            seen_decision_ids.add(d["decision_id"])
                            emit(
                                d["decision_id"],
                                d["prefix"],
                                c["token_ids"],
                                c["old_logprobs"],
                                {"terminal": [adv] * len(c["token_ids"])},
                            )
            continue
        if ablation == "no_graph_dep":
            group_flat = []
            for b in parents:
                outcomes = native_outcomes(script, b)
                if not outcomes:
                    continue
                y = int(all(v == 1 for v in outcomes.values()))
                obs_scores = []
                for ev in b.get("predicate_events", []):
                    ev_bits = [
                        fmean(v["bits"])
                        for v in (ev.get("by_task") or {}).values()
                        if isinstance(v, dict) and isinstance(v.get("bits"), list) and len(v["bits"]) == 4
                    ]
                    if ev_bits:
                        obs_scores.append(fmean(ev_bits))
                traj_node = 0.4 * fmean(obs_scores) if obs_scores else 0.0
                group_flat.append((b, y, traj_node))
            if group_flat:
                mean_y = fmean(y for _, y, _ in group_flat)
                mean_node = fmean(tn for _, _, tn in group_flat)
                scale = max(0.10, pstdev(0.6 * y + tn for _, y, tn in group_flat))
                for b, y, tn in group_flat:
                    base = 0.6 * (y - mean_y)
                    node_adv = (tn - mean_node) / scale
                    record = dict(
                        group=g["group_id"],
                        parent=b["branch_id"],
                        task="joint",
                        y=y,
                        nodes={"observed_mean": tn},
                        R=0.6 * y + tn,
                        ablation="no_graph_dep",
                    )
                    if b["task_reward"].get("training_terminal_reward_source") == SHARED_JOINT:
                        record["terminal_reward_source"] = SHARED_JOINT
                    audit.append(record)
                    pair = b.get("sibling") or {}
                    valid_sib = pair.get("status") == "valid"
                    flipped_any = bool(pair.get("flipped_tasks")) if valid_sib else False
                    for d in b["decisions"]:
                        if d["input_event"]["source"] != "user":
                            continue
                        c = sampled(d, version, sampling)
                        n = len(c["token_ids"])
                        terminal = [base] * n
                        if flipped_any and pair.get("decision_id") == d["decision_id"]:
                            err_idx = pair.get("error_indices") or []
                            if err_idx:
                                for i in err_idx:
                                    if 0 <= i < n:
                                        terminal[i] = -0.6
                            else:
                                terminal = [-0.6] * n
                        seen_decision_ids.add(d["decision_id"])
                        emit(
                            d["decision_id"],
                            d["prefix"],
                            c["token_ids"],
                            c["old_logprobs"],
                            {"terminal": terminal, "node": [node_adv] * n},
                        )
                    if valid_sib:
                        demo = pair["teacher"]
                        emit(
                            b["branch_id"] + "-teacher",
                            demo["prefix"],
                            demo["token_ids"],
                            None,
                            {"bc": demo["mask"]},
                        )
                        for d in pair["decisions"]:
                            c = sampled(d, version, sampling)
                            advantage = 0.6 if flipped_any else 0.0
                            seen_decision_ids.add(d["decision_id"])
                            emit(
                                d["decision_id"],
                                d["prefix"],
                                c["token_ids"],
                                c["old_logprobs"],
                                {"sibling": [advantage] * len(c["token_ids"])},
                            )
            continue
        ps_cfg = (config or {}).get("predicate_sibling") or {}
        alpha_pred = float(ps_cfg.get("alpha_pred", 0.4))
        alpha_usr = float(ps_cfg.get("alpha_usr", 0.0))
        if alpha_usr < 0.0 or alpha_pred <= 0.0 or abs((alpha_pred + alpha_usr) - 0.4) > 1e-6:
            raise ValueError(f"Expected alpha_pred + alpha_usr == 0.4 with alpha_pred > 0, got {alpha_pred}, {alpha_usr}")
        if alpha_usr > 0.0 and alpha_pred <= alpha_usr:
            raise ValueError(f"Expected alpha_pred > alpha_usr > 0, got {alpha_pred}, {alpha_usr}")
        terminal_gamma = float(ps_cfg.get("terminal_gamma", 1.0))
        if not (0.0 < terminal_gamma <= 1.0):
            raise ValueError(f"Expected terminal_gamma in (0, 1], got {terminal_gamma}")
        node_sigma_min = float(ps_cfg.get("node_sigma_min", 0.10))
        per_node_std = bool(ps_cfg.get("per_node_std", False))

        credits = {}
        for task in script["tasks"]:
            group = []
            for b in parents:
                y = native_outcomes(script, b).get(task)
                if y is not None:
                    group.append(
                        (b, y, node_values(script, b, task, alpha_pred=alpha_pred, alpha_usr=alpha_usr))
                    )
            if not group:
                continue
            mean_y = fmean(y for _, y, _ in group)
            good = [(b, y, v) for b, y, v in group if v is not None]
            scale = max(node_sigma_min, pstdev(0.6 * y + sum(v.values()) for _, y, v in good)) if good else node_sigma_min
            for b, y, values in group:
                if values is not None:
                    if per_node_std:
                        pred = {
                            n: (
                                (r - fmean(v[n] for _, _, v in good))
                                / max(node_sigma_min, pstdev(v[n] for _, _, v in good))
                            )
                            for n, r in values.items()
                        }
                    else:
                        pred = {n: (r - fmean(v[n] for _, _, v in good)) / scale for n, r in values.items()}
                else:
                    pred = {}
                credits[b["branch_id"], task] = (0.6 * (y - mean_y), pred)
                record = dict(
                    group=g["group_id"],
                    parent=b["branch_id"],
                    task=task,
                    y=y,
                    nodes=values,
                    R=0.6 * y + sum(values.values()) if values is not None else None,
                )
                if b["task_reward"].get("training_terminal_reward_source") == SHARED_JOINT:
                    record["terminal_reward_source"] = SHARED_JOINT
                audit.append(record)
        for b in parents:
            if not any(branch_id == b["branch_id"] for branch_id, _ in credits):
                continue
            events = {e["decision_id"]: e for e in b.get("predicate_events", [])}
            by_decision_id = {d["decision_id"]: d for d in b["decisions"]}
            pair = b.get("sibling") or {}
            valid = pair.get("status") == "valid"
            flipped = set(pair.get("flipped_tasks", [])) if valid else set()
            # Pre-index supervised frontbrain user turns so terminal_gamma^(K_i - k) decays cleanly
            supervised_turns = []
            for d in b["decisions"]:
                if d["input_event"]["source"] != "user":
                    continue
                e = events.get(d["decision_id"])
                scopes = e["task_scope"] if e else d["input_event"].get("task_scope")
                if not scopes and len(script["tasks"]) == 1:
                    scopes = list(script["tasks"])
                signals = [
                    credits[b["branch_id"], t] for t in scopes or [] if (b["branch_id"], t) in credits
                ]
                if signals:
                    supervised_turns.append((d, e, scopes, signals))
            k_total = len(supervised_turns)
            for k_idx, (d, e, scopes, signals) in enumerate(supervised_turns, start=1):
                c0 = (d.get("candidates") or [{}])[0]
                if c0.get("status") == "incomplete_generation":
                    tids = c0.get("token_ids") or []
                    old = c0.get("old_logprobs")
                    if (
                        tids
                        and old
                        and len(old) == len(tids)
                        and c0.get("sampling") == sampling
                        and not c0.get("teacher_injected")
                        and c0.get("policy_version") == version
                        and c0.get("prefix_hash") == d.get("prefix_hash")
                        and all(math.isfinite(x) and x <= 1e-5 for x in old)
                    ):
                        seen_decision_ids.add(d["decision_id"])
                        emit(
                            d["decision_id"],
                            d["prefix"],
                            tids,
                            old,
                            {"terminal": _tail_penalty_signal(len(tids), INCOMPLETE_GENERATION_PENALTY, INCOMPLETE_GENERATION_TAIL_TOKENS)},
                        )
                    continue
                c = sampled(d, version, sampling)
                n = len(c["token_ids"])
                decay = terminal_gamma ** (k_total - k_idx)
                base = decay * fmean(s[0] for s in signals)
                if b.get("context_exhausted_penalized"):
                    if k_total - k_idx < CONTEXT_EXHAUSTED_USER_LAST_TURNS:
                        floor_val = min(base, decay * CONTEXT_EXHAUSTED_PENALTY)
                        terminal = _tail_penalty_signal(n, floor_val, CONTEXT_EXHAUSTED_TAIL_TOKENS)
                        if n > CONTEXT_EXHAUSTED_TAIL_TOKENS:
                            terminal[: n - CONTEXT_EXHAUSTED_TAIL_TOKENS] = [base] * (n - CONTEXT_EXHAUSTED_TAIL_TOKENS)
                    else:
                        terminal = [base] * n
                else:
                    terminal = [base] * n
                if flipped and pair["decision_id"] == d["decision_id"]:
                    for i in pair["error_indices"]:
                        terminal[i] = fmean(
                            -0.6 if t in flipped else decay * credits[b["branch_id"], t][0]
                            for t in scopes
                            if (b["branch_id"], t) in credits
                        )
                pred = [s[1][e["node_id"]] for s in signals if e and e["node_id"] in s[1]]
                node_adv = fmean(pred) if pred else 0
                seen_decision_ids.add(d["decision_id"])
                emit(
                    d["decision_id"],
                    d["prefix"],
                    c["token_ids"],
                    c["old_logprobs"],
                    {"terminal": terminal, "node": [node_adv] * n},
                )
                receipt_did = e.get("receipt_decision_id") if e else None
                if receipt_did and receipt_did in by_decision_id:
                    d2 = by_decision_id[receipt_did]
                    if d2["input_event"].get("source") == "harness":
                        c2 = sampled(d2, version, sampling)
                        n2 = len(c2["token_ids"])
                        d2_term = [base] * n2
                        if flipped and pair["decision_id"] == d["decision_id"] and not pair["error_indices"]:
                            d2_val = fmean(
                                -0.6 if t in flipped else decay * credits[b["branch_id"], t][0]
                                for t in scopes
                                if (b["branch_id"], t) in credits
                            )
                            d2_term = [d2_val] * n2
                        seen_decision_ids.add(d2["decision_id"])
                        emit(
                            d2["decision_id"],
                            d2["prefix"],
                            c2["token_ids"],
                            c2["old_logprobs"],
                            {"terminal": d2_term, "node": [node_adv] * n2},
                        )
            if valid:
                demo = pair["teacher"]
                emit(
                    b["branch_id"] + "-teacher",
                    demo["prefix"],
                    demo["token_ids"],
                    None,
                    {"bc": demo["mask"]},
                )
                for d in pair["decisions"]:
                    c = sampled(d, version, sampling)
                    scopes = d["input_event"].get("task_scope") or (
                        list(script["tasks"]) if len(script["tasks"]) == 1 else []
                    )
                    applicable = set(scopes).intersection(pair["compared_tasks"])
                    advantage = (
                        0.6 * len(applicable.intersection(flipped)) / len(applicable) if applicable else 0.0
                    )
                    seen_decision_ids.add(d["decision_id"])
                    emit(
                        d["decision_id"],
                        d["prefix"],
                        c["token_ids"],
                        c["old_logprobs"],
                        {"sibling": [advantage] * len(c["token_ids"])},
                    )
        # Catch-all turn-based guard: penalize forbidden duplex control tokens (e.g. <|chunk_eos|>),
        # incomplete_generation (2048 unclosed) across all sources, and verbose non-user turns
        # on context_exhausted (40k overflow) trajectories.
        for b in parents:
            ctx_pen = bool(b.get("context_exhausted_penalized"))
            ctx_verbose_ids = set()
            if ctx_pen:
                verbose_dids = [
                    d.get("decision_id")
                    for d in b.get("decisions", [])
                    if d.get("decision_id")
                    and d.get("decision_id") not in seen_decision_ids
                    and len(((d.get("candidates") or [{}])[0].get("token_ids") or []))
                    >= CONTEXT_EXHAUSTED_NONUSER_MIN_TOKENS
                ]
                ctx_verbose_ids = set(verbose_dids[-CONTEXT_EXHAUSTED_NONUSER_MAX_TURNS:])
            for d in b.get("decisions", []):
                did = d.get("decision_id")
                if not did or did in seen_decision_ids:
                    continue
                cands = d.get("candidates") or []
                if not cands:
                    continue
                c = cands[0]
                tids = c.get("token_ids") or []
                is_incomplete_gen = c.get("status") == "incomplete_generation" and bool(tids)
                is_ctx_verbose = did in ctx_verbose_ids and bool(tids) and bool(c.get("generation_complete"))
                if (
                    not is_incomplete_gen
                    and not is_ctx_verbose
                    and not any(tok in FORBIDDEN_TURN_BASED_TOKEN_IDS for tok in tids)
                ):
                    continue
                old = c.get("old_logprobs")
                if (
                    c.get("sampling") != sampling
                    or c.get("teacher_injected")
                    or c.get("policy_version") != version
                    or c.get("prefix_hash") != d.get("prefix_hash")
                    or not old
                    or len(old) != len(tids)
                    or any(not math.isfinite(x) or x > 1e-5 for x in old)
                ):
                    continue
                seen_decision_ids.add(did)
                if is_incomplete_gen:
                    init_term = _tail_penalty_signal(len(tids), INCOMPLETE_GENERATION_PENALTY, INCOMPLETE_GENERATION_TAIL_TOKENS)
                elif is_ctx_verbose:
                    init_term = _tail_penalty_signal(len(tids), CONTEXT_EXHAUSTED_PENALTY, CONTEXT_EXHAUSTED_TAIL_TOKENS)
                else:
                    init_term = [0.0] * len(tids)
                emit(
                    did,
                    d["prefix"],
                    tids,
                    old,
                    {"terminal": init_term},
                )
    if len({r["id"] for r in out}) != len(out):
        raise ValueError("Duplicate generated row")
    counts = denominators(out, max_length)
    parents = [b for g in batch["groups"] if g.get("mode") != "independent" for b in g["branches"]]
    pairs = [b["sibling"] for b in parents if b.get("sibling")]
    bit_rows = [
        r["bits"]
        for b in parents
        for event in b.get("predicate_events", [])
        for r in event["by_task"].values()
        if r.get("bits")
    ]
    shared_joint = [v for v in audit if v.get("terminal_reward_source") == SHARED_JOINT]
    native = [v for v in audit if v.get("terminal_reward_source") != SHARED_JOINT]
    metrics = dict(
        checklist_count=len(bit_rows),
        bit_accuracy=[fmean(b[i] for b in bit_rows) for i in range(4)] if bit_rows else None,
        parents=len(parents),
        native_valid_subtasks=len(native),
        native_success_subtasks=sum(v["y"] for v in native),
        sibling_attempts=len(pairs),
        valid_pairs=sum(v["status"] == "valid" for v in pairs),
        rescued_parents=sum(bool(v.get("flipped_tasks")) for v in pairs),
        invalid_reasons=[
            {"parent": v["parent"], "reason": v["reason"]} for v in pairs if v["status"] == "invalid"
        ],
        incomplete_generation_penalized_parents=sum(
            bool(b.get("incomplete_generation_penalized")) for b in parents
        ),
        context_exhausted_penalized_parents=sum(
            bool(b.get("context_exhausted_penalized")) for b in parents
        ),
    )
    if shared_joint:
        metrics["shared_joint_subtask_assignments"] = len(shared_joint)
        metrics["shared_joint_success_assignments"] = sum(v["y"] for v in shared_joint)
    if forbidden_stats["rows"] > 0:
        metrics["forbidden_turn_token_penalty"] = forbidden_stats
    if ablation is not None:
        metrics["ablation_mode"] = ablation
    return {
        "rows": out,
        "audit": audit,
        "stats": {
            "mode": LOSS,
            "rows": len(out),
            "counts": counts,
            **metrics,
            "valid_tokens": sum(counts.values()),
            "local_valid_groups": sum(
                any(b.get("task_reward", {}).get("status") == "valid" for b in g["branches"])
                for g in batch["groups"]
            ),
        },
    }


def denominators(rows, limit):
    return {
        c: sum(
            sum(v != 0 for v in r.get("signal_" + c, [])[: max(0, limit - len(r["prefix"]["input_ids"]))])
            for r in rows
        )
        for c in CHANNELS
    }


def objective(current, old, batch, counts, weights, scale, clip, *, dual_clip_c=3.0, stats=None,
              min_channel_tokens=None, bc_nll_cap=BC_TOKEN_NLL_CAP):
    import torch

    if dual_clip_c is not None and float(dual_clip_c) <= 1.0 + float(clip):
        raise ValueError("dual_clip_c must exceed 1 + clip_epsilon")
    floors = MIN_CHANNEL_TOKENS if min_channel_tokens is None else min_channel_tokens
    total = current.sum() * 0
    for name in CHANNELS:
        if not counts[name]:
            continue
        a = batch["signal_" + name][:, : current.shape[1]]
        mask = a != 0
        if not bool(mask.any()):
            continue
        logp = current[mask].float()
        if not torch.isfinite(logp).all():
            raise ValueError(f"Non-finite active logprob in predicate channel {name}")
        if name == "bc":
            nll = -logp
            if bc_nll_cap is not None and float(bc_nll_cap) > 0:
                nll = nll.clamp(max=float(bc_nll_cap))
            value = nll.sum()
        else:
            old_lp = old[:, : current.shape[1]][mask].float().detach()
            adv = a[mask].float().detach()
            if not (torch.isfinite(old_lp).all() and torch.isfinite(adv).all()):
                raise ValueError(f"Non-finite old_logprobs or advantage in predicate channel {name}")
            log_ratio = (logp - old_lp).clamp(-20.0, 20.0)
            ratio = log_ratio.exp()
            unclipped = ratio * adv
            clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * adv
            surrogate = torch.minimum(unclipped, clipped)
            if dual_clip_c is not None:
                dual_floor = float(dual_clip_c) * adv
                dual_mask = (adv < 0) & (surrogate < dual_floor)
                surrogate = torch.where(adv < 0, torch.maximum(surrogate, dual_floor), surrogate)
            else:
                dual_mask = torch.zeros_like(mask[mask], dtype=torch.bool)
            value = -surrogate.sum()
            if stats is not None:
                outside = (ratio < 1.0 - clip) | (ratio > 1.0 + clip)
                stats["active_tokens"] = stats.get("active_tokens", 0.0) + float(adv.numel())
                stats["clipped_tokens"] = stats.get("clipped_tokens", 0.0) + float(outside.sum().item())
                stats["dual_clipped_tokens"] = stats.get("dual_clipped_tokens", 0.0) + float(dual_mask.sum().item())
                rmax = float(ratio.detach().max().item()) if ratio.numel() else 1.0
                stats["ratio_max"] = max(stats.get("ratio_max", 1.0), rmax)
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite predicate loss in channel {name}")
        denom = max(int(counts[name]), int(floors.get(name, 1)))
        total = total + value * weights[name] * scale / denom
    if not torch.isfinite(total).all():
        raise FloatingPointError("Non-finite total predicate RL loss")
    return total

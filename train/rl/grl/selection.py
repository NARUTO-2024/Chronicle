"""Select input-defined decision locations, without consulting model outputs."""
from __future__ import annotations

import random
from .contracts import ContractError

TAG_PRIORITY = {
    "initial_task": 1, "first_task_instruction": 1, "main_interaction": 1,
    "main_interaction_input": 1,
    "information_request": 2, "authorization_request": 2,
    "backend_information_request": 2, "backend_authorization_request": 2,
    "backend_progress": 3, "backend_result": 3, "progress": 3, "final_result": 3,
    "ordinary": 4, "ordinary_dialogue": 4,
}
INITIAL_TAGS = {"initial_task", "first_task_instruction"}
MAIN_TAGS = {"main_interaction", "main_interaction_input"}


def decision_priority(decision: dict) -> int:
    event = decision.get("input_event", {})
    if not event.get("triggers_decision", True):
        raise ContractError("ordinary receipt/log cannot be a candidate decision")
    tags = set(event.get("tags", []))
    return min((TAG_PRIORITY.get(tag, 4) for tag in tags), default=4)


def select_decisions(decisions: list[dict], seed: int, max_nodes: int = 4,
                     strategy: str = 'priority') -> dict:
    """P1 is mandatory; excess mandatory P1 is an explicit coverage error.

    At equal priority the available slots are sampled uniformly using the saved
    seed. We never inspect scores, outputs, calls, or terminal outcomes.
    """
    if not 1 <= max_nodes <= 4:
        raise ContractError("max_nodes must be in 1..4")
    ordered = sorted(decisions, key=lambda d: d["input_event"]["delivery_seq"])
    seen_ids, seen_inputs, priorities = set(), set(), {}
    first_initial = None
    for decision in ordered:
        did, event = decision["decision_id"], decision["input_event"]
        if did in seen_ids or event["input_id"] in seen_inputs:
            raise ContractError("duplicate decision/input identity")
        seen_ids.add(did)
        seen_inputs.add(event["input_id"])
        priority = decision_priority(decision)
        if set(event.get("tags", [])) & INITIAL_TAGS:
            if first_initial is None:
                first_initial = did
            elif not set(event.get("tags", [])) & MAIN_TAGS:
                # Only the first task instruction is a mandatory initial node.
                priority = 4
        priorities[did] = priority
    p1 = [d["decision_id"] for d in ordered if priorities[d["decision_id"]] == 1]
    if strategy not in {'priority', 'uniform_trunk'}:
        raise ContractError('Unknown local node selection strategy')
    if strategy == 'priority' and len(p1) > max_nodes:
        raise ContractError(f"mandatory first/main-interaction inputs exceed {max_nodes} slots; resolve the input marking rather than silently dropping one")
    rng = random.Random(seed)
    if strategy == 'uniform_trunk':
        selected = rng.sample(list(priorities), min(max_nodes, len(priorities)))
    else:
        selected = list(p1)
        for priority in (2, 3, 4):
            pool = [d["decision_id"] for d in ordered if priorities[d["decision_id"]] == priority]
            remaining = max_nodes - len(selected)
            if remaining <= 0:
                break
            selected.extend(pool if len(pool) <= remaining else rng.sample(pool, remaining))
    selected_set = set(selected)
    selected = [d["decision_id"] for d in ordered if d["decision_id"] in selected_set]
    main_ids = [d["decision_id"] for d in ordered if set(d["input_event"].get("tags", [])) & MAIN_TAGS]
    return {"selected_ids": selected, "priorities": priorities, "seed": seed,
            "coverage": {"first_instruction_id": first_initial,
                         "main_interaction_input_ids": main_ids,
                         "main_interaction_occurred": bool(main_ids),
                         "main_interaction_missing_reason": None if main_ids else "no marked main-interaction input was actually delivered"}}

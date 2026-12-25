"""Version-three revision invariants and deterministic checklist assignments.

These checks validate shape and identity, not semantic task quality. Native
acceptance remains independently preserved by the batch/revision controller.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random


CHECKLIST_DIMENSIONS = (
    'function_trigger_and_constraints', 'function_arguments',
    'persona_communication', 'backend_summary_fidelity',
)

_FOCI = {
    'function_trigger_and_constraints': (
        'Determine whether the real interaction requires a coordination function, select the actual available function, and honor its authorization and timing constraints.',
        'Check that the frontend distinguishes a needed backend action from a reply-only interaction and avoids duplicate, premature, or unauthorized calls.',
        'Match the chosen coordination operation to the user intent and current task state while preserving previously valid permissions and execution boundaries.',
        'Verify the call or justified no-call decision at the actual interaction turn, including the public premise and applicable runtime function restrictions.',
    ),
    'function_arguments': (
        'Check that arguments transmit the exact new information and constraints, identify the correct task, and preserve unaffected requirements without inventing values.',
        'Verify that argument fields express the requested update at the right scope using the real function schema and known task state.',
        'Check completeness and consistency of identifiers, user-provided values, authorization scope, and references needed by the backend to act on this interaction.',
        'Verify that the frontend translates the actual user request into grounded, schema-valid parameters without losing constraints or adding unsupported work.',
    ),
    'persona_communication': (
        'Assess whether the frontend directly addresses this interaction with natural spoken English, appropriate detail, and the fixed persona communication preferences.',
        'Check clarity, brevity, tone, and terminology against the persona expertise and stated preferences without demanding catchphrases or stereotypes.',
        'Assess whether the user receives an understandable and relevant explanation of the interaction outcome with a level of detail suited to this persona.',
        'Check that the frontend response is conversational, useful for this user next step, and aligned with the persona while avoiding irrelevant technical narration.',
    ),
    'backend_summary_fidelity': (
        'Check whether frontend claims faithfully reflect available backend facts, evidence, uncertainty, and blockers; the backend summary is evidence only, never a separate scored output.',
        'Verify that the frontend reports only outcomes supported by backend information available before the reply and preserves distinctions between plans, attempts, and confirmed results.',
        'Assess whether the frontend accurately conveys relevant backend changes and limitations without omitting material blockers or inflating completion claims.',
        'Compare the frontend account of this interaction with the actual backend return, preserving qualifications and avoiding invented facts or unsupported certainty.',
    ),
}

CHECKLIST_VARIANTS = {
    dimension: tuple({'id': f'{dimension}.v{index}', 'focus': focus}
                     for index, focus in enumerate(_FOCI[dimension], 1))
    for dimension in CHECKLIST_DIMENSIONS
}


def select_evaluation_rules(rules, mode):
    """Select score categories without mutating source rules or embedding modes."""
    if not isinstance(rules, dict) or not isinstance(rules.get('task_success'), dict):
        raise ValueError('rules need task_success')
    if mode not in {'text', 'backend_only', 'dualbrain', 'dual_brain'}:
        raise ValueError('mode must be text, backend_only, or dualbrain')
    selected = {'task_success': copy.deepcopy(rules['task_success'])}
    if mode in {'dualbrain', 'dual_brain'}:
        if not isinstance(rules.get('frontend_interaction_checklist'), dict):
            raise ValueError('dualbrain evaluation needs frontend_interaction_checklist')
        selected['frontend_interaction_checklist'] = copy.deepcopy(rules['frontend_interaction_checklist'])
    return selected


def sample_checklist_variants(sample_id, seed=20261020):
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError('sample_id must be a nonempty string')
    result = {}
    for dimension in CHECKLIST_DIMENSIONS:
        digest = hashlib.sha256(json.dumps([seed, sample_id, dimension], sort_keys=True).encode()).digest()
        rng = random.Random(int.from_bytes(digest, 'big'))
        result[dimension] = copy.deepcopy(rng.choice(CHECKLIST_VARIANTS[dimension]))
    return result


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value, label):
    _require(isinstance(value, str) and bool(value.strip()), label + ' must be nonempty text')


def _strings(value, label):
    _require(isinstance(value, list) and all(isinstance(x, str) for x in value), label + ' must be a list of strings')


def validate_revision_script(script, original):
    """Accept an original sample or original script; preserve fixed identities."""
    _require(isinstance(script, dict) and isinstance(original, dict), 'script/original must be objects')
    old = original.get('script', original)
    _require(script.get('schema_version') == 3, 'revision script requires schema_version 3')
    for field in ('id', 'task_id', 'persona_id', 'behavior_id', 'planned_turn_count'):
        _require(field in old and script.get(field) == old[field], 'immutable script field changed: ' + field)
    for field in ('task', 'persona', 'behavior'):
        if field in script:
            expected = old.get(field, original.get(field))
            _require(expected is not None and script[field] == expected, 'immutable script object changed: ' + field)
    turns, old_turns = script.get('turns'), old.get('turns')
    _require(isinstance(turns, list) and isinstance(old_turns, list)
             and len(turns) == len(old_turns) == script['planned_turn_count'], 'revision turn count changed')
    for turn, previous in zip(turns, old_turns):
        _require(isinstance(turn, dict) and isinstance(previous, dict), 'turn must be an object')
        for field in ('id', 'role'):
            _require(turn.get(field) == previous.get(field), 'immutable turn field changed: ' + field)
        _strings(turn.get('background'), 'turn.background')
    return script


def validate_checklist_rules(rules, context):
    _require(isinstance(rules, dict) and rules.get('schema_version') == 3, 'rules require schema_version 3')
    allowed_top = {'schema_version', 'id', 'script_id', 'task_id', 'interaction_turn_id',
                   'native_evaluation_reference', 'acceptance_supplements', 'task_success',
                   'frontend_interaction_checklist', 'generation_metadata'}
    _require(not set(rules) - allowed_top, 'schema v3 contains unknown top-level scoring or metadata fields')
    forbidden_mode_keys = {'evaluation_mode', 'applies_to', 'backend_only', 'dual_brain', 'mode'}

    def reject_mode_keys(value, root=False):
        if isinstance(value, dict):
            _require(not set(value) & forbidden_mode_keys, 'schema v3 rules cannot contain model-mode keys')
            for key, child in value.items():
                if root and key == 'native_evaluation_reference':
                    continue  # Preserve the original reference policy verbatim.
                reject_mode_keys(child)
        elif isinstance(value, list):
            for child in value:
                reject_mode_keys(child)

    reject_mode_keys(rules, root=True)
    script = context['script']
    for field, expected in (('id', context['rule_slot']['id']), ('script_id', script['id']),
                            ('task_id', context['task']['id'])):
        _require(rules.get(field) == expected, 'immutable rule identity changed: ' + field)
    interactions = [t['id'] for t in script['turns'] if t['role'] == 'interaction']
    _require(len(interactions) == 1, 'script needs exactly one designated interaction turn')
    interaction = interactions[0]
    _require(rules.get('interaction_turn_id') == interaction, 'rule interaction turn changed')
    _require(not {'frontend_call', 'frontend_reply', 'backend_return', 'backend_summary_score'} & rules.keys(),
             'schema v3 has only task_success and frontend_interaction_checklist scoring parts')
    _require(rules.get('native_evaluation_reference') == context.get('native_evaluation_reference')
             and isinstance(rules.get('native_evaluation_reference'), dict), 'native evaluation reference changed or missing')
    supplements = rules.get('acceptance_supplements')
    _require(isinstance(supplements, list), 'acceptance_supplements must be a list')
    for item in supplements:
        _require(isinstance(item, dict), 'acceptance supplement must be an object')
        for field in ('source_requirement', 'clarification', 'rationale'):
            _text(item.get(field), 'acceptance supplement.' + field)
        _strings(item.get('evidence'), 'acceptance supplement.evidence')
    task = rules.get('task_success')
    _require(isinstance(task, dict), 'task_success must be an object')
    _require(not {'applies_to', 'evaluation_mode'} & task.keys(),
             'schema v3 task_success must not contain evaluation-mode fields')
    criteria = task.get('criteria')
    _require(isinstance(criteria, list) and bool(criteria), 'task_success needs criteria')
    ids = set()
    for criterion in criteria:
        _require(isinstance(criterion, dict), 'task criterion must be an object')
        for field in ('id', 'criterion', 'pass_condition'):
            _text(criterion.get(field), 'task criterion.' + field)
        _strings(criterion.get('evidence'), 'task criterion.evidence')
        _require(criterion['id'] not in ids, 'duplicate task criterion ID')
        ids.add(criterion['id'])
    block = rules.get('frontend_interaction_checklist')
    _require(isinstance(block, dict), 'frontend_interaction_checklist must be an object')
    _require(set(block) == {'applicability', 'evidence_scope', 'items'},
             'frontend_interaction_checklist permits only applicability, evidence_scope, and items')
    _text(block.get('applicability'), 'checklist.applicability')
    _strings(block.get('evidence_scope'), 'checklist.evidence_scope')
    items = block.get('items')
    _require(isinstance(items, list) and len(items) == 4, 'checklist requires exactly four items')
    assignments = context.get('checklist_variants')
    _require(isinstance(assignments, dict) and set(assignments) == set(CHECKLIST_DIMENSIONS),
             'context requires one assigned variant per checklist dimension')
    dimensions, item_ids = set(), set()
    for item in items:
        _require(isinstance(item, dict), 'checklist item must be an object')
        for field in ('id', 'dimension', 'variant_id', 'criterion', 'pass_condition', 'fail_condition',
                      'not_applicable_when', 'turn_id'):
            _text(item.get(field), 'checklist item.' + field)
        _strings(item.get('evidence'), 'checklist item.evidence')
        dimension = item['dimension']
        _require(dimension in CHECKLIST_DIMENSIONS and dimension not in dimensions, 'unknown or duplicate checklist dimension')
        _require(item['id'] not in item_ids, 'duplicate checklist item ID')
        _require(item['variant_id'] == assignments[dimension]['id'], 'assigned checklist variant changed')
        _require(item['turn_id'] == interaction, 'checklist item targets wrong interaction turn')
        dimensions.add(dimension)
        item_ids.add(item['id'])
    return rules

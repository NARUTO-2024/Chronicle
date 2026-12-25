"""Apply a pinned edit to a SWE task's disclosed repair request before simulation."""
import copy
import hashlib
import json
from pathlib import Path

from .contracts import canonical_hash


def read_revision(reference, sample_id):
    raw = Path(reference['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('SWE script revision digest mismatch')
    revision = json.loads(raw)
    if revision['sample_id'] != sample_id:
        raise ValueError('SWE script revision sample ID mismatch')
    return revision


def apply_revision(record, reference):
    revision = read_revision(reference, record['sample_id'])
    script = record['script']
    source_hash = canonical_hash({k: v for k, v in script.items() if k != 'chitchat_nodes'})
    if (revision['source_script_sha256'] != source_hash
            or record['source'] != 'swe_smith' or record['pipeline'] != 'single'
            or script['behavior_id'] != 'INFO_PROVIDE'):
        raise ValueError('SWE script revision does not match the frozen source')
    revised = copy.deepcopy(script)
    initial = revision['initial_fact_id']
    if initial not in script['initial_disclosure'] or initial not in script['agenda'][0]['required_fact_ids']:
        raise ValueError('Expected an already public and required opening fact')
    fact = next(fact for fact in revised['user_facts'] if fact['fact_id'] == initial)
    fact['text'] += ' ' + revision['deliverable']
    edits = revision['content_nodes']
    if set(edits) != {node['node_id'] for node in revised['agenda'] if node['kind'] == 'content'}:
        raise ValueError('SWE revision must address exactly the authored content nodes')
    for node in revised['agenda']:
        if node['kind'] == 'content':
            edit = edits[node['node_id']]
            node['generation_requirements'] = edit['generation_requirements']
            node['fallback'] = edit['fallback']
    return {**record, 'script': revised}


def revised_predicates(scripts, references):
    updated = scripts.copy()
    for sample_id, reference in references.items():
        revision = read_revision(reference, sample_id)
        row = copy.deepcopy(scripts[sample_id])
        if row['pipeline'] != 'single' or set(row['tasks']) != {'T1'}:
            raise ValueError('SWE predicate revision requires one task')
        fact = revision['initial_fact_id']
        for predicate in row['predicates']:
            node = predicate['node_id']
            if node in revision['content_nodes']:
                context = predicate['target']['node_context']
                context['authored_user_delivery'] = revision['content_nodes'][node]['generation_requirements']
                if fact in context['required_disclosure']:
                    context['required_disclosure'][fact] += ' ' + revision['deliverable']
        updated[sample_id] = row
    return updated

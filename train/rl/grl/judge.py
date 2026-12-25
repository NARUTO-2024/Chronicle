"""Fixed benchmark rubrics, blinded candidate judging, and experience reward."""
from __future__ import annotations

import json
import random
import sys

from .contracts import canonical_hash, parse_judge_reply
from .io import append, read, write_new
from .openai_retry import Exhausted
from .benchmark_local import (
    DIMENSIONS, PROTOCOL, benchmark_root, candidate_input, canonical_checklist, evidence_mode,
    input_kind, protocol_metadata, validate_verdict, judge_prompt,
)

def validate_judge_config(config):
    from pathlib import Path
    path = config['benchmark_source']
    frozen = protocol_metadata(Path(path).resolve().parent, mode=config.get('evidence_mode','snapshot_proposals'))
    if config.get('protocol') != PROTOCOL:
        raise ValueError('New local judging requires an explicit benchmark reward protocol')
    if config.get('benchmark_source_sha256') != frozen['benchmark_source_sha256']:
        raise ValueError('Benchmark judge source differs from the run-pinned source hashes')
    if config.get('evidence_mode') not in {'snapshot_proposals', 'snapshot_receipt_window'}:
        raise ValueError('Select snapshot_proposals or snapshot_receipt_window explicitly')
    return frozen


def backend(config):
    path = config['benchmark_source']
    frozen = validate_judge_config(config)
    if path not in sys.path:
        sys.path.insert(0, path)
    from .openai_actors import QWEN_MODEL, WIRE_MODEL, fixed_judge
    from .openai_chat import active_models
    # Archived configs use the original vendor catalog name for their fixed Qwen judge.
    if config.get('model') == WIRE_MODEL and WIRE_MODEL not in active_models():
        config = {**config, 'model': QWEN_MODEL}
    if config.get('transport') != 'maas_chat' or config.get('model') not in active_models():
        raise ValueError('Online judging requires an explicitly selected MaaS model')
    result = fixed_judge(config)
    result._grl_benchmark_source = path
    result._grl_benchmark_source_sha256 = frozen['benchmark_source_sha256']
    result._grl_reward_protocol = PROTOCOL
    # There is deliberately no implicit choice between actual execution and
    # snapshot proposal scoring. The run configuration must state its contract.
    result._grl_evidence_mode = config.get('evidence_mode')
    return result


def _verify_pinned_benchmark(judge, metadata):
    expected = getattr(judge, '_grl_benchmark_source_sha256', None)
    if expected is not None and expected != metadata['benchmark_source_sha256']:
        raise ValueError('Benchmark rubric source changed during this run')
    if getattr(judge, '_grl_reward_protocol', PROTOCOL) != PROTOCOL:
        raise ValueError('Judge reward protocol changed during this run')


def public_output(candidate):
    """Never expose execution identity, future effects, scores, or logprobs."""
    result = []
    for part in candidate['output']:
        if part.get('type') == 'message':
            result.append({'kind': 'speech', 'text': '\n'.join(p.get('text', '') for p in part['content']
                           if p.get('type') in {'output_text', 'text'})})
        elif part.get('type') == 'function_call':
            result.append({'kind': 'proposed_call', 'name': part['name'], 'arguments': part['arguments']})
    return result


def build_checklist(decision, *, persona, main_rules, judge, directory):
    """Bind the official fixed rubric without a checklist-generation API call.

    ``main_rules`` is retained for caller compatibility but intentionally unused:
    a different online prefix cannot inherit future marked-interaction rules.
    """
    from pathlib import Path
    path = Path(directory) / 'checklist.json'
    source, mode, root = input_kind(decision), evidence_mode(judge), benchmark_root(judge)
    metadata = protocol_metadata(root, source, mode)
    _verify_pinned_benchmark(judge, metadata)
    rubric = canonical_checklist(decision, persona, root)
    criteria = [item['criterion'] for item in rubric['checklist']]
    checklist = {**metadata, 'source': source, 'evidence_mode': mode,
                 'criterion_ids': list(DIMENSIONS[source]), 'criteria': criteria,
                 'sample_checklist': rubric,
                 'prefix_hash': decision['prefix_hash'], 'persona_sha256': canonical_hash(persona),
                 'created_without_candidate_answers': True, 'dynamic_checklist_generation': False}
    checklist['version'] = canonical_hash(checklist)
    if path.exists():
        saved = read(path)
        if saved != checklist:
            raise ValueError('Persisted rubric differs from the fixed benchmark protocol; use a new run directory')
        return saved
    write_new(path, checklist)
    return checklist


def score_candidates(decision, *, persona, judge, directory, seed, retries=3):
    from pathlib import Path
    directory = Path(directory)
    candidates = list(decision['candidates'])
    random.Random(seed).shuffle(candidates)
    checklist = decision['checklist']
    root = benchmark_root(judge)
    source, mode = input_kind(decision), evidence_mode(judge)
    metadata = protocol_metadata(root, source, mode)
    _verify_pinned_benchmark(judge, metadata)
    expected = {'protocol': PROTOCOL, 'source': source, 'evidence_mode': mode,
                'criterion_ids': list(DIMENSIONS[source]), 'prefix_hash': decision['prefix_hash'],
                'persona_sha256': canonical_hash(persona), 'prompt_sha256': metadata['prompt_sha256'],
                'benchmark_source_sha256': metadata['benchmark_source_sha256']}
    if any(checklist.get(key) != value for key, value in expected.items()):
        raise ValueError('Candidate scoring cannot reuse a different or legacy reward rubric')
    if checklist.get('sample_checklist') != canonical_checklist(decision, persona, root):
        raise ValueError('Candidate rubric differs from the canonical current-prefix benchmark contract')
    if checklist.get('version') != canonical_hash({k: v for k, v in checklist.items() if k != 'version'}):
        raise ValueError('Fixed rubric content no longer matches its version hash')
    prompt = judge_prompt(root, source, mode)
    for candidate in candidates:
        if mode == 'snapshot_receipt_window' and candidate.get('local_window',{}).get('status') != 'complete':
            candidate['judge'] = {'status':'window_error'}
            continue
        path = directory / (candidate['candidate_id'] + '.judge.json')
        alias = canonical_hash([seed, candidate['candidate_id']])[:24]
        payload = candidate_input(decision, candidate, persona=persona, alias=alias, mode=mode, root=root)
        input_hash = canonical_hash(payload)
        parse_arguments = {'candidate_id': candidate['candidate_id'], 'checklist_version': checklist['version'],
                           'reward_protocol': PROTOCOL, 'input_kind': source,
                           'prompt_sha256': metadata['prompt_sha256'], 'evidence_mode': mode,
                           'input_sha256': input_hash}
        if path.exists():
            candidate['judge'] = parse_judge_reply(read(path), **parse_arguments)
            continue
        messages = [{'role': 'system', 'content': prompt},
                    {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
        request_path = directory / (candidate['candidate_id'] + '.benchmark_request.json')
        packet = {'protocol': PROTOCOL, 'evidence_mode': mode, 'source': source,
                  'prompt_sha256': metadata['prompt_sha256'], 'input_sha256': input_hash,
                  'messages': messages, 'temperature': 0, 'enable_thinking': False,
                  'response_format': {'type': 'json_object'}}
        if request_path.exists():
            if read(request_path) != packet:
                raise ValueError('Frozen benchmark judge request changed on resume')
        else:
            write_new(request_path, packet)
        for attempt in range(retries + 1):
            try:
                response = judge(messages=messages, json_output=True)
                append(directory / (candidate['candidate_id'] + '.benchmark_responses.jsonl'),
                       {'attempt': attempt, 'input_sha256': input_hash, 'response': response})
                verdict = validate_verdict(response['content'], source, root,
                    candidate=payload['interaction']['candidate'] if source == 'CHITCHAT' else None)
                ordered = {item['id']: item for item in verdict['items']}
                dimensions = DIMENSIONS[source]
                envelope = {'protocol': PROTOCOL, 'source': source, 'evidence_mode': mode,
                            'candidate_id': candidate['candidate_id'], 'checklist_version': checklist['version'],
                            'prompt_sha256': metadata['prompt_sha256'], 'input_sha256': input_hash,
                            'benchmark_result': verdict,
                            'bits': [ordered[name]['score'] for name in dimensions],
                            'evidence': [ordered[name]['evidence'] for name in dimensions],
                            'reward': verdict['accuracy']}
                parsed = parse_judge_reply(envelope, **parse_arguments)
                write_new(path, parsed)
                candidate['judge'] = parsed
                break
            except Exception as error:
                append(directory / 'judge_errors.jsonl', {'candidate_alias': alias, 'attempt': attempt,
                       'error_type': type(error).__name__, 'counts_as_model_failure': False})
                if attempt == retries or isinstance(error, Exhausted):
                    candidate['judge'] = {'status': 'judge_error'}
                    break


def experience(branch, *, persona, judge, directory):
    """Read the benchmark's online same-simulator-session experience ledger."""
    from .benchmark_experience import experience_from_ledger
    return experience_from_ledger(branch, persona=persona, judge=judge, directory=directory,
                                  benchmark_root=benchmark_root(judge))

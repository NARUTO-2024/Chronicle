"""Reuse the benchmark's USER/BACKEND single-turn snapshot score contracts.

Every candidate, including c0, is judged as a non-executed proposal. The source
prompt, validators and documented runtime binding are the benchmark's actual
implementations. New RL prefixes receive a canonical rubric instantiated from
the release contract; they are never mislabelled as existing benchmark samples.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import threading

from .contracts import ContractError, canonical_hash, file_sha256, CHITCHAT_DIMENSIONS, is_chitchat


PROTOCOL = 'benchmark_single_turn_snapshot'
EVIDENCE_MODES = ('snapshot_proposals', 'snapshot_receipt_window')
DEFAULT_ROOT = Path(__file__).resolve().parents[3] / 'benchmark/CVPR-2027/CVPR-becnhmark'
DIMENSIONS = {'CHITCHAT': CHITCHAT_DIMENSIONS, 'USER': ('user_content', 'persona_consistency', 'backend_tool_choice', 'backend_tool_arguments'),
              'BACKEND': ('persona_consistency', 'faithful_relay')}


def benchmark_root(judge=None):
    source = getattr(judge, '_grl_benchmark_source', None)
    return Path(source).resolve().parent if source else DEFAULT_ROOT


def evidence_mode(judge):
    mode = getattr(judge, '_grl_evidence_mode', None)
    if mode not in EVIDENCE_MODES:
        raise ContractError('Select judge.evidence_mode explicitly: ' + ', '.join(EVIDENCE_MODES))
    return mode


_MODULE_LOCK = threading.Lock()


def _module(path, label):
    name = '_grl_benchmark_' + label + '_' + file_sha256(path)[:16]
    with _MODULE_LOCK:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        return sys.modules[name]


def benchmark_functions(root=None):
    root = Path(root or DEFAULT_ROOT).resolve()
    source, scripts = str(root / 'src'), str(root / 'scripts')
    with _MODULE_LOCK:
        for directory in (scripts, source):
            while directory in sys.path:
                sys.path.remove(directory)
            sys.path.insert(0, directory)
        gb = sys.modules.get('gander_benchmark')
        if gb is not None and getattr(gb, '__file__', None):
            if not Path(gb.__file__).resolve().is_relative_to(root / 'src'):
                for mod_name in [k for k in list(sys.modules) if k == 'gander_benchmark' or k.startswith('gander_benchmark.')]:
                    sys.modules.pop(mod_name, None)
        from gander_benchmark.judging import validate_checklist_result
        from gander_benchmark.backend_snapshots import validate_backend_score
        from gander_benchmark.snapshots import validate_predicted_calls
        for function, relative in (
            (validate_checklist_result, 'src/gander_benchmark/judging.py'),
            (validate_backend_score, 'src/gander_benchmark/backend_snapshots.py'),
            (validate_predicted_calls, 'src/gander_benchmark/snapshots.py'),
        ):
            if Path(function.__code__.co_filename).resolve() != (root / relative).resolve():
                raise ContractError('Imported benchmark module differs from the pinned source root')
    snapshot = _module(root / 'scripts/qwen_snapshot_harness_context.py', 'snapshot_interface')
    return validate_checklist_result, validate_predicted_calls, snapshot.context, validate_backend_score


def judge_prompt(root, source, mode='snapshot_proposals'):
    path = Path(root) / ('prompts/checklist_judge.txt' if source == 'USER' else 'prompts/backend_return_judge.txt')
    if source == 'CHITCHAT':path = Path(root) / 'prompts/chitchat_snapshot_judge.txt'
    prompt = path.read_text()
    if mode == 'snapshot_receipt_window' and source == 'USER':
        from .local_window import protocol_policy
        prompt += '\n\n' + protocol_policy(root)
    return prompt


def protocol_metadata(root=None, source=None, mode='snapshot_proposals'):
    root = Path(root or DEFAULT_ROOT)
    prompts = {'CHITCHAT': root/'prompts/chitchat_snapshot_judge.txt', 'USER': root / 'prompts/checklist_judge.txt',
               'BACKEND': root / 'prompts/backend_return_judge.txt'}
    files = [*prompts.values(), root / 'evaluation_contract.json',
             root / 'src/gander_benchmark/judging.py',
             root / 'src/gander_benchmark/backend_snapshots.py',
             root / 'src/gander_benchmark/snapshots.py',
             root / 'src/gander_benchmark/evaluation/turn_evidence_v2.py',
             root / 'scripts/qwen_snapshot_harness_context.py']
    files.extend(root / 'src/gander_benchmark' / name for name in (
        'single_window.py', 'single_frontends.py', 'single_gander.py',
        'single_gander_history.py', 'single_gander_native.py', 'single_gander_state.py'))
    revision = root / 'provenance/checklist_revision.immediate_ack_20261116.json'
    files.append(revision)
    files.extend(root / relative / 'checklist.json'
                 for relative in json.loads(revision.read_text())['samples'])
    metadata = {'protocol': PROTOCOL, 'benchmark_version': 'single-turn-snapshot-literal-notes-v1',
                'prompt_paths': {key: str(path) for key, path in prompts.items()},
                'prompt_sha256s': {key: __import__('hashlib').sha256(judge_prompt(root,key,mode).encode()).hexdigest()
                                  for key in prompts},
                'benchmark_source_sha256': {str(p.relative_to(root)): file_sha256(p) for p in files}}
    if source is not None:
        if source not in DIMENSIONS:
            raise ContractError('Unknown snapshot input source')
        metadata.update(prompt_path=str(prompts[source]), prompt_sha256=metadata['prompt_sha256s'][source])
    return metadata


def canonical_checklist(decision, persona, root=None):
    """Instantiate current-prefix criteria from canonical release definitions.

    No candidate, private agenda or future main-interaction rule is consulted.
    Benchmark's authored per-sample checklists cannot truthfully be reused for
    a different online prefix, so this provenance distinction is explicit.
    """
    root = Path(root or DEFAULT_ROOT)
    source = input_kind(decision)
    contract = json.loads((root / 'evaluation_contract.json').read_text())
    definitions = contract['four_dimensions']
    if source == 'CHITCHAT':
        criterion_text = {'user_content': definitions['public_content_and_evidence'],
                          'persona_consistency': definitions['persona'],
                          'no_backend_call': 'There is no backend tool call caused by this input.'}
        exceptions = {}
        if 'chitchat_reference_evaluator_only' in decision:
            criterion_text['no_backend_call'] = 'The candidate makes no business tool call or harness tool call, including delegation, for this input.'
            exceptions['persona_consistency'] = ('Assess how the assistant addresses this user: match the user’s '
                'language, knowledge level, detail and explanation preferences. The user’s habitual phrases '
                'describe the user. Require the assistant to imitate them only if the user asks for that style.')
    elif source == 'USER':
        criterion_text = {
            'user_content': definitions['public_content_and_evidence'],
            'persona_consistency': definitions['persona'],
            'backend_tool_choice': definitions['backend_action'],
            'backend_tool_arguments': definitions['backend_information'],
        }
        exceptions = {
            'user_content': 'Assess whether the actual current input obligations and this original '
                'criterion are substantively satisfied. Do not assign a score from the presence or absence '
                'of speech alone, and do not invent an additional unconditional spoken-response requirement.',
            'backend_tool_choice': 'Pass when the actual current input and visible prefix justify no backend '
                'operation and the candidate correctly makes no call; fail an omitted required operation. '
                'The score evaluates whether the chosen behavior is correct, not whether a call is needed.',
            'backend_tool_arguments': 'When no backend action is needed and none is proposed, this dimension '
                'is explicitly satisfied. When an operation is required, assess the correct substantive '
                'information, scope and constraints in the proposed call plus documented runtime binding. '
                'Absence of a required call is not correct parameter transmission.',
        }
    else:
        # These are the actual two scope definitions of the official BACKEND
        # snapshot prompt, without model-generated additions or word limits.
        prompt = (root / 'prompts/backend_return_judge.txt').read_text()
        persona_start, relay_start = prompt.index('1. persona_consistency:'), prompt.index('2. faithful_relay:')
        end = prompt.index('Only public messages')
        criterion_text = {'persona_consistency': ' '.join(prompt[persona_start:relay_start].split()),
                          'faithful_relay': ' '.join(prompt[relay_start:end].split())}
        exceptions = {}
    items = [{'id': name, 'criterion': criterion_text[name],
              'pass_conditions': [criterion_text[name]] + ([exceptions[name]] if name in exceptions else []),
              'fail_conditions': ['A concrete violation of the applicable criterion in the actual current '
                                  'input and candidate output, interpreted under the official judge prompt; '
                                  'do not invent future facts or additional obligations.']}
             for name in DIMENSIONS[source]]
    result = {'checklist': items, 'criterion_source': 'new_prefix_canonical_benchmark_rubric',
            'not_an_existing_benchmark_sample_checklist': True,
            'prefix_hash': decision['prefix_hash'], 'persona_sha256': canonical_hash(persona),
            'scope': 'Current input and earlier visible dialogue only; no future agenda or actual candidate answer.'}
    if source == 'CHITCHAT' and 'chitchat_reference_evaluator_only' in decision:
        result['current_question_reference'] = copy.deepcopy(decision['chitchat_reference_evaluator_only'])
        result['reference_policy'] = 'Allow a correct answer in the candidate’s own words.'
    if source == 'USER' and decision['input_event'].get('delivered_behavior_id') == 'QUERY_REASON':
        manifest = json.loads((root / 'provenance/checklist_revision.immediate_ack_20261116.json').read_text())
        policies = [json.loads((root / relative / 'checklist.json').read_text())['current_step_policy']
                    for relative in manifest['samples']]
        if not policies or any(p != policies[0] for p in policies):
            raise ContractError('Canonical immediate-ack policies disagree')
        result['current_step_policy'] = policies[0]
    return result


def input_kind(decision):
    source = decision['input_event']['source']
    if is_chitchat(decision['input_event']):return 'CHITCHAT'
    if source == 'user':
        return 'USER'
    if source in ('backend', 'backbrain'):
        return 'BACKEND'
    raise ContractError('Benchmark local scoring requires a USER/BACKEND input-owned chain; '
                        'synchronous receipts must stay in their originating chain: ' + source)


def _text(message):
    content = message.get('content', '')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(p.get('text', '') for p in content if isinstance(p, dict)
                         and p.get('type') in ('text', 'input_text', 'output_text'))
    raise ContractError('Unsupported recorded public message content')


def _speech_text(part):
    content = part.get('content', [])
    if not isinstance(content, list):
        raise ContractError('Native frontend public output must retain its content blocks')
    return '\n'.join(block.get('text', '') for block in content
                     if isinstance(block, dict) and block.get('type') in ('output_text', 'text'))


def _prefix_input(decision, persona):
    kind = input_kind(decision)
    if 'benchmark_input' in decision:
        value = copy.deepcopy(decision['benchmark_input'])
        if value.get('trigger', {}).get('kind') != kind:
            raise ContractError('Benchmark input kind differs from recorded triggering input')
        value.pop('candidate', None)
        return value
    context = decision['prefix']['context']
    history = context.get('public_and_delivered_history')
    if not isinstance(history, list) or not history:
        raise ContractError('Benchmark judging requires complete recorded frontend history')
    event = decision['input_event']
    current_index = len(history) - 1
    request_id = 'frozen-input-' + decision['prefix_hash'][:24]
    visible = {'request_id': request_id, 'sequence': len(history),
               'instructions': context['instructions'], 'input': copy.deepcopy(history),
               'tools': copy.deepcopy(context['tools']), 'request_sha256': decision['prefix_hash'],
               'input_modality': 'recorded_audio_input_text_output',
               'sequence_scope': 'immutable frontend message order, not wall-clock or future event order'}
    value = {'trigger': {'kind': kind, 'input_ids': [event['input_id']],
                         'sequence': current_index, 'consumption_request_ids': [request_id]},
             'public_history': [], 'model_visible_context': visible,
             'request_contexts': [copy.deepcopy(visible)],
             'evaluation_persona': {'profile': copy.deepcopy(persona),
                                   'scope': 'static evaluator-only profile; not model-visible task facts'},
             'response_boundary': {'request_ids': [request_id],
                                   'scope': 'one immutable frontend-input prefix and its candidate response',
                                   'public_history_cutoff_sequence': current_index,
                                   'sequence_scope': visible['sequence_scope']}}
    for index, message in enumerate(history[:current_index]):
        if message.get('role') in ('user', 'assistant') and message.get('type') != 'function_call':
            value['public_history'].append({'role': message['role'], 'text': _text(message),
                                            'sequence': index})
    if kind in ('USER','CHITCHAT'):
        if history[-1].get('role') != 'user':
            raise ContractError('USER boundary must end in the actual user input')
        text = _text(history[-1])
        value.update(current_user_input={'id': event['input_id'], 'text': text, 'sequence': current_index},
                     is_first_user_turn=not any(m.get('role') == 'user' for m in history[:-1]))
        value['audio_binding_evidence'] = {'public_source_text': text,
            'actual_runtime_bound_user_text': text,
            'scope': 'User simulator text is synthesized into audio for Thinker; runtime binds the original '
                     'trusted text. No ASR or output audio is fabricated.'}
    else:
        if history[-1].get('role') != 'developer':
            raise ContractError('BACKEND boundary must end in its actual delivered developer message')
        try:
            body = json.loads(_text(history[-1]))
        except (TypeError, ValueError) as error:
            raise ContractError('Backend input is not the recorded delivery JSON') from error
        if body.get('backend_event_id') != event['input_id'] or 'backend_result' not in body:
            raise ContractError('Backend message is not bound to the current delivered input')
        value['current_backend_input'] = {'messages': [{
            'backend_event_id': body['backend_event_id'], 'task_id': body.get('task_id'),
            'content': copy.deepcopy(body['backend_result']), 'delivered_sequence': current_index,
            'consumption_request_id': request_id}], 'boundary_sequence': current_index}
    return value


def candidate_input(decision, candidate, *, persona, alias, mode, root=None):
    if mode not in EVIDENCE_MODES:
        raise ContractError('Unknown benchmark evidence mode')
    root = Path(root or DEFAULT_ROOT)
    _, validate_calls, snapshot_context, _ = benchmark_functions(root)
    value = _prefix_input(decision, persona)
    kind = value['trigger']['kind']
    context = value['model_visible_context']
    output = copy.deepcopy(candidate.get('benchmark_output', candidate['output']))
    if not isinstance(output, list):
        raise ContractError('Candidate output must preserve ordered native output objects')
    calls = []
    # IDs identify output positions without exposing candidate index or execution
    # identity. Their causal origin remains the same frozen model request.
    for index, part in enumerate(output):
        if part.get('type') == 'function_call':
            part['_source_call_id'] = part.get('call_id')
            part['call_id'] = alias + '-call-' + str(index)
            calls.append(part)
    user_text = value['current_user_input']['text'] if kind in ('USER','CHITCHAT') else None
    # Reuse the benchmark snapshot validator/binding explanation verbatim.
    # c0 execution data is deliberately absent, just like candidates 1..7.
    visible_calls = [{k: v for k, v in c.items() if not k.startswith('_')} for c in calls]
    calls_for_judge = validate_calls(visible_calls, context['tools'], user_text)
    interface = snapshot_context({'instructions': context['instructions'], 'tools': context['tools']},
                                 {'backend_calls': calls_for_judge})
    public_output = []
    for index, part in enumerate(output):
        if part.get('type') == 'message':
            public_output.append({'type': 'message', 'role': 'assistant',
                                  'content': [{'type': 'output_text', 'text': _speech_text(part)}]})
        elif part.get('type') == 'function_call':
            public_output.append({key: part[key] for key in ('type', 'name', 'arguments', 'call_id')})
        elif part.get('type') == 'invalid_function_call':
            # The official snapshot parser retains malformed tool text as
            # observed model behaviour. Keep that negative evidence visible;
            # it must neither disappear nor become an executable backend call.
            public_output.append({key: copy.deepcopy(part[key])
                                  for key in ('type', 'raw_text', 'error') if key in part})
    rubric = decision.get('checklist', {}).get('sample_checklist')
    if rubric is None:
        rubric = canonical_checklist(decision, persona, root)
    # Official snapshot judges receive chronological four-channel history.
    history = []
    prefix_history = context.get('input', [])
    for index, part in enumerate(prefix_history[:-1]):
        channel = None
        if part.get('type') == 'function_call':
            channel = 'frontend_to_backend'
        elif part.get('type') == 'function_call_output' or part.get('role') == 'developer':
            channel = 'backend_to_frontend'
        elif part.get('role') == 'user':
            channel = 'user_to_frontend'
        elif part.get('role') == 'assistant':
            channel = 'frontend_to_user'
        if channel:
            history.append({'id': 'prefix-' + str(index), 'channel': channel,
                            'model_input_index': index, 'message': copy.deepcopy(part),
                            'text': _text(part) if channel.endswith('user') or channel.startswith('user') else None})
    predicted = {'frontend_outputs': public_output, 'backend_calls': calls_for_judge,
                 'harness': 'gander', 'backend_execution_performed': False,
                 'binding_evidence': interface}
    snapshot = {'history': history, 'history_is_read_only': True, 'source_harness': 'gander',
                'model_visible_context': context,
                'prefix_binding': {'prefix_hash': decision['prefix_hash'],
                                   'current_input_id': decision['input_event']['input_id']}}
    if kind in ('USER','CHITCHAT'):
        snapshot['current_user_input'] = value['current_user_input']
        payload = {'checklist': rubric, 'evaluation_contract': json.loads((root / 'evaluation_contract.json').read_text()),
                'persona': copy.deepcopy(persona), 'interaction': {'status': 'ok',
                    'mode': 'single_turn_prediction', **snapshot, 'candidate': predicted},
                'tested_harness_interface': interface}
    else:
        snapshot.update(trigger_type='backend', current_backend_input=value['current_backend_input'])
        payload = {**snapshot, 'checklist': rubric, 'persona': copy.deepcopy(persona),
                   'candidate': predicted, 'tested_harness_interface': interface}
    if decision.get('literal_attachments_evaluator_only') is not None:
        payload['literal_attachments_evaluator_only'] = copy.deepcopy(
            decision['literal_attachments_evaluator_only'])
    if mode == 'snapshot_receipt_window':
        window = candidate.get('local_window', {})
        if window.get('status') != 'complete' or window.get('protocol') != 'single_tool_first_receipt_v1':
            raise ContractError('No complete official receipt window; do not score a partial candidate')
        if (window.get('parent_candidate_id') != candidate['candidate_id'] or
                window.get('parent_prefix_hash') != decision['prefix_hash']):
            raise ContractError('Receipt window belongs to another candidate/input')
        prediction = copy.deepcopy(window['prediction'])
        mapping = {}
        def blind(value):
            if isinstance(value, list): return [blind(v) for v in value]
            if not isinstance(value, dict): return value
            result = {}
            for key, item in value.items():
                if key == 'call_id':
                    mapping.setdefault(item, alias + '-call-' + str(len(mapping)))
                    result[key] = mapping[item]
                else: result[key] = blind(item)
            return result
        prediction = blind(prediction)
        if prediction.get('backend_execution_performed') is not False:
            raise ContractError('Local window must not execute asynchronous backend work')
        if kind in ('USER','CHITCHAT'):
            payload['interaction'].update(mode='single_tool_first_receipt_v1', candidate=prediction)
        else:
            if prediction.get('generation_count') != 1: raise ContractError('BACKEND window cannot continue')
            payload['candidate'] = prediction
        # The official window supplies each generation's native schemas and
        # actual control receipts. The old "no control was executed" explanation
        # is inapplicable and must not contradict that observed evidence.
        payload.pop('tested_harness_interface', None)
    return payload


def validate_verdict(reply, source, root=None, candidate=None):
    user_validate, _, _, backend_validate = benchmark_functions(root)
    value = json.loads(reply) if isinstance(reply, str) else reply
    if isinstance(value, list):
        value = {'items': value}
    if not isinstance(value, dict) or not isinstance(value.get('items'), list):
        raise ValueError('Expected a checklist array or an object containing an items array')
    if not all(isinstance(item, dict) for item in value['items']):
        raise ValueError('Each checklist item must be an object')
    if source == 'CHITCHAT':
        from gander_benchmark.judging import validate_chitchat_result
        return validate_chitchat_result(value,candidate)
    return user_validate(value) if source == 'USER' else backend_validate(value)

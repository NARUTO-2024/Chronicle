"""Eight independent benchmark receipt windows; never resume backend workers."""
from __future__ import annotations
import ast
import copy
import json
from pathlib import Path
import time

from .contracts import canonical_hash
from .io import append, post_json, read, require_complete_candidate, write_new

MODE = 'snapshot_receipt_window'
PROTOCOL = 'single_tool_first_receipt_v1'


def protocol_policy(root):
    """Read the exact official score_window suffix, not a maintained paraphrase."""
    path = Path(root) / 'src/gander_benchmark/single_window.py'
    function = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'score_window')
    assignments = [n for n in function.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'policy' for t in n.targets)]
    if len(assignments) != 1:
        raise ValueError('Official single-window judge policy changed shape')
    return ast.literal_eval(assignments[0].value)


def generation(candidate):
    from gander_benchmark.single_frontends import turn_text_generation
    if not isinstance(candidate.get('raw_text'), str):
        raise ValueError('Receipt windows require original decoded text, not a reconstructed answer')
    result = turn_text_generation(candidate['raw_text'], complete=candidate['status'] == 'ok')
    # Stable private IDs replace random transport IDs; sampled text is untouched.
    for i, part in enumerate(result.outputs):
        if 'call_id' in part:
            part['call_id'] = 'window-' + canonical_hash([candidate['candidate_id'], i])[:24]
    return result


def prepare_window_state(decision, directory):
    """Same history-only restoration as the released single-turn evaluation."""
    from gander_benchmark.single_gander_history import reconstruct_history
    from gander_benchmark.single_gander import native_process, SLATE
    folder = Path(directory) / 'frozen_control_input'
    folder.mkdir(parents=True, exist_ok=True)
    context = decision['prefix']['context']
    interface = {'input': context['public_and_delivered_history'],
                 'instructions': context['instructions'], 'tools': context['tools']}
    for name, value in [('frontend_input.gander.json', interface),
                        ('current_user_input.json', {'id': decision['input_event']['input_id']})]:
        path = folder / name
        if path.exists():
            if read(path) != value: raise ValueError('Frozen local input changed')
        else: write_new(path, value)
    if interface['input'][-1].get('role') != 'user':
        raise ValueError('Only actual USER inputs support receipt continuation')
    path = folder / 'RESTORED.json'
    if path.exists():
        result = read(path)
        if result['prefix_hash'] != decision['prefix_hash']: raise ValueError('Restored prefix mismatch')
        return result
    capsule = reconstruct_history(folder)
    restored = native_process(capsule)
    if (restored['interface_before']['tools'] != interface['tools'] or
            restored['interface_before']['slate'].strip() != interface['instructions'].rsplit(SLATE, 1)[1].strip()):
        raise ValueError('Restored native interface differs from the frozen policy input')
    result = {'prefix_hash': decision['prefix_hash'], 'capsule': capsule,
              'interface': interface, 'restore_check': restored}
    write_new(path, result)
    return result


def complete_window(decision, candidate, *, config, directory, endpoint, state=None):
    """Reuse first generation; conditional second generation uses its own prefix."""
    from gander_benchmark.single_gander import GanderSnapshotHarness
    from gander_benchmark.single_window import predict_window
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = {k: candidate[k] for k in ('candidate_id', 'policy_version', 'prefix_hash',
                                        'seed', 'token_ids', 'old_logprobs', 'raw_text')}
    binding = canonical_hash({'source': source, 'mode': MODE, 'prefix_hash': decision['prefix_hash']})
    completed = directory / 'COMPLETE.json'
    if completed.exists():
        result = read(completed)
        if result['binding'] != binding: raise ValueError('Local window cache belongs to another sample')
        return result
    first = generation(candidate)
    continuation = decision['input_event']['source'] == 'user'
    if continuation and first.tool_first and state is None:
        raise ValueError('No restored harness state for tool-first candidate')
    interface = {'instructions': decision['prefix']['context']['instructions'],
                 'tools': decision['prefix']['context']['tools']}
    continuations = []
    class Harness(GanderSnapshotHarness):
        def prepare(self):
            self.capsule = copy.deepcopy(state['capsule']) if state is not None else None
            self.interfaces = [copy.deepcopy(interface)]
            self.binding = ({'text': decision['prefix']['context']['public_and_delivered_history'][-1]['content'],
                             'trusted_user_input_source': 'actual_rl_simulator_tts_source',
                             'user_text_fed_to_model': False} if continuation else {'trigger_type': 'backend'})
            return copy.deepcopy(decision['prefix']['sample'])
    class Frontend:
        count = 0
        def generate(self, payload, path):
            self.count += 1
            if self.count == 1: return first
            if self.count != 2: raise ValueError('Single-turn window exceeded two generations')
            path.mkdir(parents=True, exist_ok=False)
            pref = post_json(endpoint + '/prefix', {'sample': payload,
                'context': {'scope': 'isolated_native_harness_receipt_continuation',
                            'parent_prefix_hash': decision['prefix_hash'],
                            'parent_candidate_id': candidate['candidate_id'],
                            'backend_execution_performed': False}})
            if pref['policy_version'] != candidate['policy_version']: raise ValueError('Continuation policy changed')
            cid = candidate['candidate_id'] + '-receipt'
            request = {**pref, 'candidate_id': cid, 'decision_id': decision['decision_id'],
                'index': candidate['index'], 'seed': int(canonical_hash([candidate['seed'], 'receipt-v1'])[:15], 16),
                'sampling': config['sampling']}
            write_new(path / 'request.json', request)
            answer = None
            for attempt in range(config['rollout'].get('candidate_retries', 2) + 1):
                try:
                    answer = post_json(endpoint + '/sample', request)
                    append(path / 'responses.jsonl', {'attempt': attempt, 'candidate': answer})
                    require_complete_candidate(answer, path / 'incomplete.jsonl')
                    if (answer['prefix_hash'] != pref['prefix_hash'] or
                            answer['policy_version'] != candidate['policy_version']):
                        raise ValueError('Continuation identity changed')
                    break
                except Exception as error:
                    append(path / 'errors.jsonl', {'attempt': attempt, 'error_type': type(error).__name__})
                    if attempt == config['rollout'].get('candidate_retries', 2): raise
            continuations.append({'prefix': pref['prefix'], 'prefix_hash': pref['prefix_hash'], 'candidate': answer})
            return generation(answer)
    attempt = 0
    while (directory / ('attempt-' + str(attempt))).exists(): attempt += 1
    output = directory / ('attempt-' + str(attempt))
    harness = Harness(sample_dir=directory, directory=output / 'harness')
    prediction = predict_window(harness=harness, frontend=Frontend(),
                                directory=output / 'window', continuation=continuation)
    result = {'binding': binding, 'protocol': PROTOCOL, 'status': 'complete',
        'prediction': prediction, 'continuations': continuations,
        'parent_candidate_id': candidate['candidate_id'], 'parent_prefix_hash': decision['prefix_hash'],
        'state_source': 'same_benchmark_history_restoration',
        'backend_execution_performed': False, 'at': time.time()}
    write_new(completed, result)
    return result

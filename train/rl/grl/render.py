"""The existing turn-SFT renderer, with frozen audio and native token boundaries."""
from __future__ import annotations

import copy
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import re

from .contracts import canonical_hash, prefix_fingerprint
from .io import sha256_file

PREPROCESSING = 'mcpmft-turn-single-assistant-per-input-audio-v2'


@lru_cache(maxsize=1)
def _snapshot_protocol():
    """Load the exact pinned single-turn output parser without model imports."""
    path = (Path(__file__).resolve().parents[3] /
            'benchmark/CVPR-2027/scripts/gander_boundary1087_single_16ppu_20261107/protocol.py')
    spec = importlib.util.spec_from_file_location('_grl_boundary1087_snapshot_protocol', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def benchmark_output_from_tokens(token_ids, tokenizer):
    """Exact published snapshot interpretation, including malformed outputs.

    The final im_end is a boundary, as in benchmark runtime.generate. Internal
    headers/thinking and malformed tool spans remain exactly what its parser
    observes; they are not repaired or silently erased from the reward packet.
    This view has no execution receipts and never replaces native token IDs.
    """
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    if text.endswith('<|im_end|>'):
        text = text[:-len('<|im_end|>')]
    result = []
    for index, part in enumerate(_snapshot_protocol().output_parts(text)):
        if part['kind'] == 'speech':
            result.append({'type': 'message', 'role': 'assistant',
                           'content': [{'type': 'output_text', 'text': part['text']}]})
        elif part['kind'] == 'tool':
            result.append({'type': 'function_call', 'name': part['call']['name'],
                           'arguments': json.dumps(part['call']['arguments'], ensure_ascii=False),
                           'call_id': 'snapshot-proposal-' + str(index)})
        else:
            result.append({'type': 'invalid_function_call', 'raw_text': part['text'],
                           'error': part['error']})
    return result


def bind_sampled_action_ids(candidate_id, output, spans):
    """Bind proposed tool identities before execution, without adding receipts.

    The output-index hash matches the original policy call-ID convention. Both
    actual candidate zero and nonexecuting alternatives need these identities;
    only the real frontend may later add submission status and delivery results.
    This helper must never be applied to an already submitted action.
    """
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError('Sampled actions require a nonempty candidate identity')
    coordinates = {}
    for span in spans:
        if span.get('submitted') or any(key in span for key in
                ('delivery_result', 'action_seq', 'native_unit_id', 'native_unit_size')):
            raise ValueError('Cannot assign sampled identities to execution evidence')
        if span.get('kind') == 'coordination':
            location = (span['start'], span['end'])
            if location in coordinates:
                raise ValueError('Duplicate coordination token span')
            coordinates[location] = span
    assignments = []
    seen = set()
    for index, part in enumerate(output):
        if part.get('type') != 'function_call':
            continue
        location = (part['start'], part['end'])
        if location not in coordinates or location in seen:
            raise ValueError('Every proposed call must match exactly one coordination span')
        seen.add(location)
        identity = 'rlcall-' + canonical_hash([candidate_id, index])[:24]
        span = coordinates[location]
        if part.get('call_id') not in (None, identity) or span.get('action_id') not in (None, identity):
            raise ValueError('Existing proposed action identity differs from its sampled candidate')
        assignments.append((part, span, identity))
    if seen != set(coordinates):
        raise ValueError('Every coordination span must have a proposed call')
    for part, span, identity in assignments:
        part['call_id'] = identity
        span['action_id'] = identity
        span['submitted'] = False


def repair_counterfactual_action_ids(candidate):
    """Return an independent copy with missing proposed IDs filled, or fail.

    This migration is restricted to never-executed alternatives (indices 1..7).
    It changes no sampled token, logprob, proposed argument or judge score and
    cannot repair or fabricate any real candidate-zero execution evidence.
    """
    if type(candidate.get('index')) is not int or not 1 <= candidate['index'] <= 7:
        raise ValueError('Action-ID recovery is only for counterfactual candidates 1..7')
    if candidate.get('delivered') or any(value != 0 for value in candidate.get('delivery_counts', {}).values()):
        raise ValueError('Counterfactual recovery cannot contain actual deliveries')
    result = copy.deepcopy(candidate)
    bind_sampled_action_ids(result['candidate_id'], result['output'], result['spans'])
    return result


def history_sample(history, instructions, tools, user_audio, *, sample_id, text_user=False, rejected_calls=None):
    """Convert delivered Responses history, never queued events or final task state.

    user_audio maps the original message index to the actual WAV reference. Text
    used by the harness for trusted binding is not passed to the Thinker.
    """
    turns = [{'role': 'system', 'text': instructions, 'meta': {'supervise': False}}]
    for index, item in enumerate(history):
        kind, role = item.get('type'), item.get('role')
        if role == 'user':
            if text_user:
                if not isinstance(item.get('content'), str) or index in user_audio:
                    raise ValueError('Expected an unambiguous direct user instruction')
                turns.append({'role':'user','text':item['content'],'meta':{'supervise':False}})
                continue
            if index not in user_audio:
                content = item.get('content')
                if isinstance(content, str) and content.lstrip().startswith('<backend>'):
                    turns.append({'role': 'user', 'text': content, 'meta': {'supervise': False}})
                    continue
                raise ValueError(f'Missing delivered user audio at history index {index}')
            audio = user_audio[index]
            turns.append({'role': 'user', 'audio_in': {k: v for k, v in audio.items()
                          if k in {'path', 'sample_rate', 'start_ms', 'end_ms', 'channel'}},
                          'meta': {'supervise': False}})
        elif role == 'developer' or kind == 'function_call_output':
            value = item.get('output', item.get('content', ''))
            turns.append({'role': 'tool', 'tool_response': value, 'meta': {'supervise': False}})
        elif kind == 'function_call':
            raw_args = item.get('arguments', '{}')
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                arguments = None
            if item.get('name') == '__invalid_tool_call__' or not isinstance(arguments, dict):
                # This is already rejected history. The SFT tool encoder only accepts
                # executable schemas. Keep the actual malformed tokens in the prior
                # assistant turn, followed by the native rejection at its own position.
                raw = (rejected_calls or {}).get(item.get('call_id'))
                if raw is None:
                    body = raw_args if item.get('name') == '__invalid_tool_call__' and isinstance(raw_args, str) else json.dumps(
                        {'name': item.get('name'), 'arguments': raw_args}, ensure_ascii=False)
                    raw = '<tool_call>\n' + body + '\n</tool_call>'
                turns.append({'role': 'assistant', 'text': raw, 'meta': {'supervise': False}})
                continue
            turns.append({'role': 'assistant', 'tool_calls': [
                {'id': item.get('call_id'), 'name': item.get('name'), 'arguments': arguments}],
                'meta': {'supervise': False}})
        elif role == 'assistant' or kind == 'message':
            content = item.get('content', '')
            text = content if isinstance(content, str) else '\n'.join(
                part.get('text', '') for part in content if part.get('type') in {'text', 'output_text'})
            if text:
                turns.append({'role': 'assistant', 'text': text, 'meta': {'supervise': False}})
        else:
            raise ValueError(f'Unsupported delivered history item: {kind}/{role}')
    normalized_tools = []
    for tool in tools:
        value = tool.get('function', tool)
        normalized_tools.append({'type': 'function', 'function': {
            'name': value['name'], 'description': value.get('description', ''),
            'parameters': value.get('parameters', value.get('inputSchema', {}))}})
    return {'id': sample_id, 'turns': turns, 'tools': normalized_tools,
            'caps': {'has_audio_in': bool(user_audio), 'has_text_out': True, 'has_tools': bool(tools)},
            'meta': {'paradigm': 'turn'}}


def render_prefix(sample, tokenizer, *, context=None):
    from mcpmft.data.sample import OmniSample
    from mcpmft.data.serialize_turn import serialize_turn_sample
    item = serialize_turn_sample(OmniSample.from_dict(sample), tokenizer, max_seq_length=10**12,
                                 turn_boundary_protocol='single_assistant_per_input_v1')
    prompt = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    input_ids = item.input_ids + tokenizer.encode(prompt, add_special_tokens=False)
    audios = []
    for ref in item.audio_inputs:
        audios.append({k: v for k, v in vars(ref).items() if not k.startswith('_') and v is not None})
        audios[-1]['sha256'] = sha256_file(ref.path)
    prefix = {'input_ids': input_ids, 'audio_bounds': [list(b) for b in item.audio_bounds],
              'audio_inputs': audios, 'sample': copy.deepcopy(sample),
              'context': copy.deepcopy(context or {}), 'preprocessing_version': PREPROCESSING}
    return prefix, prefix_fingerprint(prefix)


def output_from_tokens(token_ids, tokenizer):
    """Map each coordination region to ORIGINAL sampled token offsets.

    Exact decoded prefixes identify offsets; output text is never retokenized.
    Any token straddling a boundary is rejected instead of silently assigning a
    public word terminal credit. Invalid JSON remains a proposed invalid call.
    """
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    boundaries = {}
    for index in range(len(token_ids) + 1):
        decoded_prefix = tokenizer.decode(token_ids[:index], skip_special_tokens=False)
        # A token may contain only the first byte(s) of a Unicode character.
        # Its temporary replacement character can have the SAME string length
        # as the completed character, yet does not identify a valid boundary.
        # Accept only prefixes that agree with the final decoded output itself.
        if text.startswith(decoded_prefix):
            boundaries.setdefault(len(decoded_prefix), index)
    # Template controls are separate from public text, even when the tokenizer
    # represents the literal role name or think markers using ordinary IDs.
    pattern = re.compile(r'<tool_call>.*?(?:</tool_call>|\Z)|'
                         r'<\|im_start\|>assistant\s*|<think>.*?(?:</think>\s*|\Z)|<\|[^>]+\|>', re.S)
    marked = []
    for match in pattern.finditer(text):
        if match.start() not in boundaries or match.end() not in boundaries:
            raise ValueError('Tool boundary straddles native tokens; no approximate credit mapping')
        start, end = boundaries[match.start()], boundaries[match.end()]
        marked.append((start, end, 'coordination' if match.group().startswith('<tool_call>') else 'control'))
    spans, offset, output = [], 0, []
    for start, end, kind in marked:
        if offset < start:
            spans.append({'start': offset, 'end': start, 'kind': 'public', 'submitted': False})
        spans.append({'start': start, 'end': end, 'kind': kind, 'submitted': False})
        offset = end
    if offset < len(token_ids):
        spans.append({'start': offset, 'end': len(token_ids), 'kind': 'public', 'submitted': False})
    for span in spans:
        raw = tokenizer.decode(token_ids[span['start']:span['end']], skip_special_tokens=False)
        if span['kind'] == 'coordination':
            body = raw.removeprefix('<tool_call>').removesuffix('</tool_call>').strip()
            try:
                # The benchmark parser invokes this same SFT protocol helper.
                # In particular nested function objects, stringified argument
                # objects and whitespace in names have one shared meaning.
                _snapshot_protocol()
                from mcpmft.tool_protocol import parse_tool_calls
                value = parse_tool_calls(raw)[0]
                name = value['name']
                arguments = json.dumps(value['arguments'], ensure_ascii=False)
            except (ValueError, TypeError, AttributeError):
                name, arguments = '__invalid_tool_call__', body
                span['rejected_history_text'] = raw
            output.append({'type': 'function_call', 'name': name, 'arguments': arguments,
                           'start': span['start'], 'end': span['end']})
        elif span['kind'] == 'public' and raw.strip():
            output.append({'type': 'message', 'role': 'assistant', 'start': span['start'], 'end': span['end'],
                           'content': [{'type': 'output_text', 'text': raw.strip()}]})
        elif span['kind'] == 'public':
            span['kind'] = 'control'
    return output, spans

"""Loss-aware Qwen Responses/Chat history bridge; no transport or model calls.

The caller must forward ``preserve_thinking`` to Qwen Chat.  Its native
assistant ``reasoning_content`` field preserves readable prior reasoning while
``enable_thinking=False`` controls only generation of new reasoning.  The
frozen Responses bridge remains the authority for tool wire names and custom
tool encoding; it is supplied explicitly and is never modified.
"""
from __future__ import annotations

import copy
import json
import time

VERSION = 'qwen-context-bridge-v1'


class ProtocolError(ValueError):
    """The requested context cannot be represented without information loss."""


def _require(condition, message):
    if not condition:
        raise ProtocolError(message)


def _reasoning_text(item):
    allowed = {'type', 'id', 'status', 'summary', 'content', 'encrypted_content'}
    _require(not set(item) - allowed, 'Unsupported reasoning item fields: ' + ', '.join(sorted(set(item) - allowed)))
    _require(item.get('encrypted_content') in (None, ''), 'Opaque encrypted reasoning cannot be translated to Qwen Chat')
    texts = []
    for field, kind in (('summary', 'summary_text'), ('content', 'reasoning_text')):
        parts = item.get(field)
        if parts is None:
            parts = []
        _require(isinstance(parts, list), 'Reasoning ' + field + ' must be an array')
        for part in parts:
            _require(isinstance(part, dict) and set(part) == {'type', 'text'}
                     and part['type'] == kind and isinstance(part['text'], str),
                     'Unsupported readable reasoning ' + field + ' part')
            if part['text']:
                texts.append(part['text'])
    return texts


def _attach_reasoning(message, texts):
    if texts:
        previous = message.get('reasoning_content')
        message['reasoning_content'] = '\n\n'.join(([previous] if previous else []) + texts)


def _format(value):
    _require(isinstance(value, dict), 'Output format must be an object')
    kind = value.get('type')
    if kind in {'text', 'json_object'}:
        _require(set(value) == {'type'}, 'Unsupported fields for output format ' + kind)
        return copy.deepcopy(value)
    _require(kind == 'json_schema', 'Unsupported output format type')
    allowed = {'type', 'name', 'schema', 'strict', 'description', 'json_schema'}
    _require(not set(value) - allowed, 'Unsupported JSON-schema format fields')
    flat = {key: copy.deepcopy(value[key]) for key in ('name', 'schema', 'strict', 'description') if key in value}
    nested = value.get('json_schema', {})
    _require(isinstance(nested, dict), 'json_schema must be an object')
    _require(not set(nested) - {'name', 'schema', 'strict', 'description'}, 'Unsupported nested JSON-schema format fields')
    merged = copy.deepcopy(nested)
    for key, item in flat.items():
        _require(key not in merged or merged[key] == item, 'Conflicting flat/nested JSON-schema field: ' + key)
        merged[key] = item
    _require(isinstance(merged.get('schema'), dict), 'JSON-schema output requires an object schema')
    # The Responses variant used by the primary permits an absent schema name;
    # Chat requires one.  Supply only this wire identifier, never schema rules.
    merged.setdefault('name', 'response_schema')
    _require(isinstance(merged['name'], str) and bool(merged['name']), 'Schema name must be nonempty text')
    _require('strict' not in merged or type(merged['strict']) is bool, 'Schema strict must be boolean')
    _require('description' not in merged or isinstance(merged['description'], str), 'Schema description must be text')
    return {'type': 'json_schema', 'json_schema': merged}


def convert_request(body, base_bridge):
    """Return (Chat kwargs, frozen-bridge tool specs), without mutating body.

    Reasoning before an assistant output belongs to that output.  A reasoning
    item after an outstanding tool call cannot retain its causal position in
    Chat's single assistant reasoning field; reject it rather than moving it
    before the call or inserting a message before the pending tool results.
    """
    _require(isinstance(body, dict), 'Responses request must be an object')
    body = copy.deepcopy(body)
    _require(body.get('model', 'qwen3.8-max') == 'qwen3.8-max', 'This bridge only serves qwen3.8-max')
    _require(not body.get('previous_response_id') and not body.get('conversation'), 'Full explicit input history is required')
    tools, specs = base_bridge.convert_tools(copy.deepcopy(body.get('tools', [])))
    for source, wire in zip(body.get('tools', []), tools):
        if 'strict' in source:
            _require(type(source['strict']) is bool, 'Tool strict must be boolean')
            wire['function']['strict'] = source['strict']
    by_name = {spec['name']: spec for spec in specs.values()}
    messages, buffered, pending, seen = [], [], {}, set()
    pending_assistant, results_started = None, False
    if body.get('instructions'):
        messages.append({'role': 'system', 'content': base_bridge.text_content(body['instructions'])})
    items = body.get('input', [])
    if isinstance(items, str):
        items = [{'role': 'user', 'content': items}]
    _require(isinstance(items, list), 'input must be an array or string')
    # A read-only fork can inherit completed calls to tools it cannot invoke.
    # Encode those calls as history without advertising them as current tools.
    historical = list(copy.deepcopy(body.get('tools', [])))
    historical_names = set(by_name)
    for item in items:
        if isinstance(item, dict) and item.get('type') in {'function_call', 'custom_tool_call'}:
            name = item.get('name')
            _require(isinstance(name, str) and bool(name), 'History tool name must be nonempty text')
            if name not in historical_names:
                historical.append({'type': 'custom' if item['type'] == 'custom_tool_call' else 'function',
                                   'name': name})
                historical_names.add(name)
    _, historical_specs = base_bridge.convert_tools(historical)
    history_by_name = {spec['name']: spec for spec in historical_specs.values()}
    for item in items:
        _require(isinstance(item, dict), 'Input item must be an object')
        kind = item.get('type', 'message' if 'role' in item else None)
        if kind == 'reasoning':
            texts = _reasoning_text(item)
            if pending:
                _require(not texts, 'Reasoning after an outstanding tool call is not representable without reordering')
            else:
                buffered.extend(texts)
            continue
        if kind == 'message':
            _require(not pending, 'Message precedes outstanding tool results')
            role = item.get('role')
            role = 'system' if role == 'developer' else role
            _require(role in {'user', 'assistant', 'system'}, 'Unsupported message role')
            if buffered and role != 'assistant':
                thought = {'role': 'assistant', 'content': ''}
                _attach_reasoning(thought, buffered)
                messages.append(thought)
                buffered = []
            message = {'role': role, 'content': base_bridge.text_content(item.get('content', ''))}
            if buffered:
                _attach_reasoning(message, buffered)
                buffered = []
            messages.append(message)
        elif kind in {'function_call', 'custom_tool_call'}:
            _require(not pending or not results_started, 'New tool call precedes outstanding parallel tool results')
            spec = history_by_name.get(item.get('name'))
            _require((kind == 'custom_tool_call') == (spec['kind'] == 'custom'), 'History tool kind differs from its declaration')
            call_id = item.get('call_id')
            _require(isinstance(call_id, str) and call_id and call_id not in seen, 'Tool call IDs must be nonempty and unique')
            seen.add(call_id)
            if kind == 'custom_tool_call':
                _require(isinstance(item.get('input'), str), 'Custom tool input must be text')
                arguments = json.dumps({'input': item['input']}, ensure_ascii=False)
            else:
                arguments = item.get('arguments')
                base_bridge.parse_arguments(arguments)
            call = {'id': call_id, 'type': 'function', 'function': {'name': spec['wire'], 'arguments': arguments}}
            if pending_assistant is None:
                # A new reasoning item after an existing assistant message
                # starts the next assistant block; never attach it backwards.
                if buffered or not messages or messages[-1]['role'] != 'assistant':
                    messages.append({'role': 'assistant', 'content': ''})
                pending_assistant = len(messages) - 1
            _attach_reasoning(messages[pending_assistant], buffered)
            buffered = []
            messages[pending_assistant].setdefault('tool_calls', []).append(call)
            pending[call_id] = kind
        elif kind in {'function_call_output', 'custom_tool_call_output'}:
            call_id = item.get('call_id')
            expected = 'custom_tool_call' if kind == 'custom_tool_call_output' else 'function_call'
            _require(pending.pop(call_id, None) == expected, 'Tool result has no matching call of the correct kind')
            messages.append({'role': 'tool', 'tool_call_id': call_id, 'content': base_bridge.text_content(item.get('output', ''))})
            results_started = True
            if not pending:
                pending_assistant, results_started = None, False
        else:
            raise ProtocolError('Unsupported Responses input item: ' + str(kind))
    _require(not pending, 'Missing outputs for outstanding tool calls')
    if buffered:
        message = {'role': 'assistant', 'content': ''}
        _attach_reasoning(message, buffered)
        messages.append(message)
    _require(messages, 'At least one input message is required')
    kwargs = {'model': 'qwen3.8-max', 'messages': messages, 'result_format': 'message',
              'enable_search': False, 'enable_thinking': False, 'preserve_thinking': True,
              'temperature': body.get('temperature', 0.2)}
    for key in ('top_p', 'seed', 'stop', 'parallel_tool_calls'):
        if key in body:
            kwargs[key] = copy.deepcopy(body[key])
    _require('parallel_tool_calls' not in kwargs or type(kwargs['parallel_tool_calls']) is bool, 'parallel_tool_calls must be boolean')
    if body.get('max_output_tokens') is not None:
        kwargs['max_tokens'] = body['max_output_tokens']
    if tools:
        kwargs['tools'] = tools
        choice = body.get('tool_choice', 'auto')
        if isinstance(choice, dict):
            spec = by_name.get(choice.get('name'))
            _require(choice.get('type') in {'function', 'custom'} and spec is not None, 'Unsupported tool_choice')
            choice = {'type': 'function', 'function': {'name': spec['wire']}}
        else:
            _require(choice in {'auto', 'required', 'none'}, 'Unsupported tool_choice')
        kwargs['tool_choice'] = choice
    formats = []
    if 'text' in body:
        _require(isinstance(body['text'], dict) and not set(body['text']) - {'format'}, 'Unsupported Responses text options')
        if 'format' in body['text']:
            formats.append(_format(body['text']['format']))
    if 'response_format' in body:
        formats.append(_format(body['response_format']))
    if formats:
        _require(all(value == formats[0] for value in formats), 'Conflicting text.format and response_format')
        kwargs['response_format'] = formats[0]
    return kwargs, specs


def convert_response(raw, specs, base_bridge, request_body=None):
    """Preserve actual B reasoning, text, calls and requested response metadata."""
    raw = copy.deepcopy(raw)
    request_body = copy.deepcopy(request_body or {})
    choices = raw.get('output', {}).get('choices', [])
    _require(len(choices) == 1, 'Qwen must return exactly one choice')
    choice = choices[0]
    finish = choice.get('finish_reason')
    _require(finish in {'stop', 'tool_calls', 'length'}, 'Unsupported finish_reason')
    message = choice.get('message', {})
    reasoning = message.get('reasoning_content')
    _require(reasoning is None or isinstance(reasoning, str), 'Qwen reasoning_content must be text')
    content = message.get('content', '')
    if isinstance(content, list):
        _require(all(isinstance(part, dict) and isinstance(part.get('text'), str) for part in content), 'Qwen returned non-text content')
        content = ''.join(part['text'] for part in content)
    content = '' if content is None else content
    _require(isinstance(content, str), 'Qwen returned invalid message content')
    output, seen = [], set()
    if reasoning:
        output.append({'id': base_bridge.uid('rs_'), 'type': 'reasoning', 'status': 'completed',
                       'summary': [{'type': 'summary_text', 'text': reasoning}]})
    if content:
        output.append({'id': base_bridge.uid('msg_'), 'type': 'message', 'status': 'completed', 'role': 'assistant',
                       'content': [{'type': 'output_text', 'text': content, 'annotations': [], 'logprobs': []}]})
    for call in message.get('tool_calls', []):
        _require(call.get('type', 'function') == 'function', 'Qwen returned non-function tool call')
        function = call.get('function', {})
        spec = specs.get(function.get('name'))
        _require(spec is not None, 'Qwen returned an undeclared tool')
        arguments = function.get('arguments')
        parsed = base_bridge.parse_arguments(arguments)
        call_id = call.get('id') or base_bridge.uid('call_')
        _require(isinstance(call_id, str) and bool(call_id) and call_id not in seen, 'Qwen returned invalid/duplicate tool call IDs')
        seen.add(call_id)
        common = {'call_id': call_id, 'name': spec['name'], 'status': 'completed'}
        if spec['kind'] == 'custom':
            _require(set(parsed) == {'input'} and isinstance(parsed['input'], str), 'Custom tool requires exactly one string input')
            output.append({'id': base_bridge.uid('ctc_'), 'type': 'custom_tool_call', 'input': parsed['input'], **common})
        else:
            output.append({'id': base_bridge.uid('fc_'), 'type': 'function_call', 'arguments': arguments, **common})
    _require(finish != 'tool_calls' or message.get('tool_calls'), 'tool_calls finish_reason has no calls')
    _require(content or message.get('tool_calls'), 'Qwen returned neither text nor tool calls; reasoning alone is not a completion')
    usage = raw.get('usage', {})
    incoming, outgoing = usage.get('input_tokens', 0), usage.get('output_tokens', 0)
    details = copy.deepcopy(usage.get('output_tokens_details', usage.get('completion_tokens_details', {})))
    response = {'id': base_bridge.uid('resp_'), 'object': 'response', 'created_at': int(time.time()),
        'status': 'incomplete' if finish == 'length' else 'completed', 'error': None,
        'incomplete_details': {'reason': 'max_output_tokens'} if finish == 'length' else None,
        'model': request_body.get('model', 'qwen3.8-max'), 'output': output,
        'parallel_tool_calls': request_body.get('parallel_tool_calls', True),
        'usage': {'input_tokens': incoming, 'output_tokens': outgoing,
                  'total_tokens': usage.get('total_tokens', incoming + outgoing),
                  'input_tokens_details': copy.deepcopy(usage.get('input_tokens_details', {'cached_tokens': 0})),
                  'output_tokens_details': details}}
    if 'metadata' in request_body:
        response['metadata'] = copy.deepcopy(request_body['metadata'])
    if 'text' in request_body:
        response['text'] = copy.deepcopy(request_body['text'])
    return response


def response_events(response, base_bridge=None):
    """Emit complete Responses SSE event dictionaries, including reasoning."""
    sequence = 0
    def event(kind, **fields):
        nonlocal sequence
        value = {'type': kind, 'sequence_number': sequence, **copy.deepcopy(fields)}
        sequence += 1
        return value
    initial = {**response, 'status': 'in_progress', 'output': [], 'usage': None}
    yield event('response.created', response=initial)
    yield event('response.in_progress', response=initial)
    for index, item in enumerate(response['output']):
        kind = item['type']
        _require(kind in {'reasoning', 'message', 'function_call', 'custom_tool_call'}, 'Unsupported Responses output item')
        field = {'reasoning': 'summary', 'message': 'content', 'function_call': 'arguments', 'custom_tool_call': 'input'}[kind]
        started = {**item, 'status': 'in_progress', field: [] if kind in {'reasoning', 'message'} else ''}
        yield event('response.output_item.added', output_index=index, item=started)
        common = {'output_index': index, 'item_id': item['id']}
        if kind == 'reasoning':
            for summary_index, part in enumerate(item['summary']):
                _require(part.get('type') == 'summary_text' and isinstance(part.get('text'), str), 'Unsupported reasoning summary output')
                extra = {**common, 'summary_index': summary_index}
                yield event('response.reasoning_summary_part.added', **extra, part={**part, 'text': ''})
                yield event('response.reasoning_summary_text.delta', **extra, delta=part['text'])
                yield event('response.reasoning_summary_text.done', **extra, text=part['text'])
                yield event('response.reasoning_summary_part.done', **extra, part=part)
        elif kind == 'message':
            for content_index, part in enumerate(item['content']):
                extra = {**common, 'content_index': content_index}
                yield event('response.content_part.added', **extra, part={**part, 'text': ''})
                yield event('response.output_text.delta', **extra, delta=part['text'], logprobs=[])
                yield event('response.output_text.done', **extra, text=part['text'], logprobs=[])
                yield event('response.content_part.done', **extra, part=part)
        else:
            prefix = 'response.function_call_arguments' if kind == 'function_call' else 'response.custom_tool_call_input'
            yield event(prefix + '.delta', **common, delta=item[field])
            yield event(prefix + '.done', **common, **{field: item[field]})
        yield event('response.output_item.done', output_index=index, item=item)
    yield event('response.incomplete' if response['status'] == 'incomplete' else 'response.completed', response=response)

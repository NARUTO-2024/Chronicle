"""Primary-first Qwen Max transport; fallback keeps model, history and tools."""
import asyncio
import ast
import copy
import json
import os
from pathlib import Path
import uuid
from common import WORKSPACE, append, bootstrap


def retry_options():
    from gander_benchmark.runtime import technical_retry as retry
    if os.environ.get('E2E_MULTI_USE_MAAS') == '1':
        return retry.settings({'technical_retry': {'backoff_seconds': 12, 'backoff_max_seconds': 45, 'attempt_timeout_seconds': 120}})
    return retry.settings({'technical_retry': {
        'fallback_credential_script': str(WORKSPACE / 'scripts/qwen3-flash.py')}})


class RetryAudit:
    """Adapter to the reference retry driver; it never executes actor tools."""
    def __init__(self, directory, role):
        self.audit_path = Path(directory) / 'transport.jsonl'
        self.role = role
        self._client = None

    def _audit(self, event, **fields):
        append(self.audit_path, {'event': event, 'role': self.role, **fields})


def chat_envelope(result):
    """Normalize only transport completion, not JSON/tool-argument correctness."""
    from gander_benchmark.runtime.technical_retry import InvalidUpstreamResponse
    message = result.get('message')
    if (result.get('finish_reason') not in {'stop', 'tool_calls'} or not isinstance(message, dict)
            or not (message.get('content') or message.get('tool_calls'))):
        raise InvalidUpstreamResponse('chat_incomplete_or_empty_response')
    return 'application/json', json.dumps({
        'status': 'completed', 'output': [message], 'chat_result': result}, ensure_ascii=False).encode()


def secondary_settings():
    tree = ast.parse((WORKSPACE / 'scripts/qwen3-flash.py').read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'OpenAI']
    if len(calls) != 1:
        raise ValueError('Ambiguous fallback constructor')
    return {k.arg: ast.literal_eval(k.value) for k in calls[0].keywords if k.arg in {'api_key', 'base_url'}}


class QwenChat:
    """Official OpenAI API chat transport for multi-task E2E judging and simulation.

    Default model: `gpt-6.2-sol` (https://developers.openai.com/zh-Hans/api/docs/models/gpt-6.2-sol).
    Configure credentials via `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`, `JUDGE_MODEL`).
    """

    def __init__(self, directory, role):
        bootstrap()
        self.directory, self.role = Path(directory), role
        self.model = os.environ.get('JUDGE_MODEL', os.environ.get('OPENAI_MODEL', 'gpt-6.2-sol')).strip() or 'gpt-6.2-sol'
        self.base_url = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
        self.secondary = None
        self.retry = RetryAudit(directory, role)
        self.options = retry_options()

    def _openai_call(self, messages, tools, json_mode):
        from openai import OpenAI
        api_key = (os.environ.get('OPENAI_API_KEY') or os.environ.get('JUDGE_API_KEY') or '').strip()
        if not api_key:
            raise RuntimeError('Missing OpenAI API key: export OPENAI_API_KEY before running evaluation.')
        if self.secondary is None:
            self.secondary = OpenAI(api_key=api_key, base_url=self.base_url, timeout=240, max_retries=0)
        kw = dict(
            model=self.model,
            messages=messages,
            max_completion_tokens=4096,
            temperature=0.0,
        )
        if tools:
            kw['tools'] = tools
            kw['tool_choice'] = 'auto'
            kw['parallel_tool_calls'] = False
        elif json_mode:
            kw['response_format'] = {'type': 'json_object'}
        result = self.secondary.chat.completions.create(**kw)
        return {
            'message': result.choices[0].message.model_dump(exclude_none=True),
            'finish_reason': result.choices[0].finish_reason,
            'request_id': result.id,
        }

    def _primary(self, messages, tools, json_mode):
        return self._openai_call(messages, tools, json_mode)

    def _fallback(self, messages, tools, json_mode):
        return self._openai_call(messages, tools, json_mode)

    async def call(self, messages, tools=None, json_mode=True, *, route='primary'):
        from gander_benchmark.runtime import technical_retry as retry
        ident = uuid.uuid4().hex
        append(self.directory / 'model_requests.jsonl', {'id': ident, 'role': self.role,
               'messages': messages, 'tools': tools, 'model': self.model})
        selected = None

        async def primary(*unused):
            nonlocal selected
            selected = 'primary'
            return chat_envelope(await asyncio.to_thread(self._primary, messages, tools, json_mode))

        async def fallback(*unused):
            nonlocal selected
            selected = 'fallback'
            try:
                result = await asyncio.to_thread(self._fallback, messages, tools, json_mode)
            except Exception as exc:
                if hasattr(exc, 'status_code'):
                    exc.http_status = exc.status_code
                raise
            return chat_envelope(result)

        self.retry._technical_route = route
        encoded = json.dumps({'messages': messages, 'tools': tools, 'json_mode': json_mode},
                             ensure_ascii=False).encode()
        _, payload = await retry.complete_request(self.retry, ident, encoded, self.options,
                                                   primary=primary, fallback=fallback)
        result = json.loads(payload)['chat_result']
        append(self.directory / 'model_responses.jsonl', {'id': ident, 'role': self.role,
               'route': selected, **result})
        return result['message']

    async def close(self):
        if self.secondary is not None:
            await asyncio.to_thread(self.secondary.close)


def parse_json(text):
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError('Expected a JSON object')
    return result


def install_backend_fallback():
    if os.environ.get('E2E_MULTI_USE_MAAS') == '1':
        return
    from gander_benchmark.runtime import technical_retry as retry
    from qwen_stdio_relay import QwenStdioRelay
    options = retry_options()
    retry.validate_fallback(options)
    retry.install_relay(QwenStdioRelay, options)


class FrontendTransport:
    def __init__(self, directory, trace):
        from snapshot_runtime.qwen_frontend import NativeQwenResponsesClient
        self.native = NativeQwenResponsesClient(trace=trace, max_http_attempts=1, timeout=240)
        self.directory, self.trace = Path(directory), trace
        self.options = retry_options()
        self.native.audit_path = self.directory / 'frontend_transport.jsonl'
        self.native._audit = lambda event, **fields: append(self.native.audit_path, {'event': event, **fields})

    @property
    def exhausted(self):
        return bool(getattr(self.native, '_technical_exhaustions', 0))

    async def complete(self, body):
        from gander_benchmark.runtime import technical_retry as retry
        # Multi-task input may dispatch several actions in ONE original Gander batch.
        body = copy.deepcopy(body)
        body['parallel_tool_calls'] = True
        self.trace('frontend_wire_request', body=body)
        with self.trace.progress.inference():
            _, payload = await retry.complete_request(self.native, uuid.uuid4().hex,
                json.dumps(body, ensure_ascii=False).encode(), self.options)
        events = []
        for frame in payload.decode().replace('\r\n', '\n').split('\n\n'):
            data = '\n'.join(line[5:].lstrip() for line in frame.splitlines() if line.startswith('data:'))
            if data and data != '[DONE]':
                events.append(json.loads(data))
        response = next(e['response'] for e in events if e.get('type') == 'response.completed')
        return {'response': response, 'events': events}

    async def close(self):
        await self.native.close()

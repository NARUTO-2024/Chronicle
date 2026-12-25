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
    def __init__(self, directory, role):
        bootstrap()
        self.directory, self.role = Path(directory), role
        self.secondary = None
        self.retry = RetryAudit(directory, role)
        self.options = retry_options()

    def _maas_call(self, messages, tools, json_mode):
        from urllib.request import Request, urlopen
        from urllib.error import HTTPError
        key = os.environ.get('CHRONICLE_API_KEY', '').strip()
        if not key:
            kf = os.environ.get('MAAS_API_KEY_FILE', '.')
            key = Path(kf).read_text(encoding='utf-8').strip()
        url = os.environ.get('MAAS_CHAT_URL', 'https://api.example.com/v1')
        payload = {
            'model': 'qwen3.8-max',
            'stream': False,
            'enable_thinking': False,
            'messages': messages,
            'temperature': 0.0,
            'max_tokens': 4096,
        }
        if tools:
            payload['tools'] = tools
            payload['tool_choice'] = 'auto'
            payload['parallel_tool_calls'] = False
        elif json_mode:
            payload['response_format'] = {'type': 'json_object'}
        req = Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'Accept': 'application/json'},
            method='POST',
        )
        try:
            with urlopen(req, timeout=240) as resp:
                data = json.loads(resp.read().decode('utf-8'))
        except HTTPError as err:
            error = RuntimeError(f'MaaS HTTP {err.code}: {err.reason}')
            error.http_status = err.code
            raise error from None
        choice = (data.get('choices') or [{}])[0]
        msg = dict(choice.get('message') or {})
        return {'message': msg, 'finish_reason': choice.get('finish_reason'), 'request_id': data.get('id')}

    def _primary(self, messages, tools, json_mode):
        if os.environ.get('E2E_MULTI_USE_MAAS') == '1' or (not os.environ.get('QWEN_API_KEY') and (os.environ.get('MAAS_API_KEY_FILE') or os.environ.get('CHRONICLE_API_KEY'))):
            return self._maas_call(messages, tools, json_mode)
        import dashscope
        dashscope.api_key = os.environ['QWEN_API_KEY']
        dashscope.base_http_api_url = os.environ['QWEN_BASE_HTTP_API_URL']
        kw = dict(model='qwen3.8-max', messages=messages, result_format='message',
                  temperature=0.0, top_p=0.01, top_k=0, max_tokens=8000,
                  enable_thinking=False, enable_search=False, request_timeout=240)
        if tools:
            kw['tools'] = tools
        if json_mode:
            kw['response_format'] = {'type': 'json_object'}
        # aliyun.py uses MultiModalConversation for qwen3.8, even for text inputs.
        result = dashscope.MultiModalConversation.call(**kw)
        if int(result.status_code) != 200:
            error = RuntimeError('Primary Qwen HTTP ' + str(result.status_code))
            error.http_status = int(result.status_code)
            error.reason_code = str(getattr(result, 'code', '') or 'primary_http_error')
            raise error
        choice = result.output.choices[0]
        message = dict(choice.message)
        if isinstance(message.get('content'), list):
            message['content'] = ''.join(p.get('text', '') for p in message['content'])
        return {'message': message, 'finish_reason': choice.finish_reason,
                'request_id': result.request_id}

    def _fallback(self, messages, tools, json_mode):
        if os.environ.get('E2E_MULTI_USE_MAAS') == '1' or (not os.environ.get('QWEN_API_KEY') and (os.environ.get('MAAS_API_KEY_FILE') or os.environ.get('CHRONICLE_API_KEY'))):
            return self._maas_call(messages, tools, json_mode)
        from openai import OpenAI
        if self.secondary is None:
            self.secondary = OpenAI(**secondary_settings(), timeout=240, max_retries=0)
        kw = dict(model='qwen3.8-max', messages=messages, max_tokens=8000, temperature=0,
                  extra_body={'enable_thinking': False})
        if tools:
            kw['tools'] = tools
        if json_mode:
            kw['response_format'] = {'type': 'json_object'}
        result = self.secondary.chat.completions.create(**kw)
        return {'message': result.choices[0].message.model_dump(exclude_none=True),
                'finish_reason': result.choices[0].finish_reason, 'request_id': result.id}

    async def call(self, messages, tools=None, json_mode=True, *, route='primary'):
        from gander_benchmark.runtime import technical_retry as retry
        ident = uuid.uuid4().hex
        append(self.directory / 'model_requests.jsonl', {'id': ident, 'role': self.role,
               'messages': messages, 'tools': tools, 'model': 'qwen3.8-max'})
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

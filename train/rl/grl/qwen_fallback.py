"""Three backed-off primary attempts, then one request-scoped Qwen fallback.

Only credentials are parsed from the user's Python example; its code is never
executed. A ContextVar supplies branch identity and cached credentials, but
every request starts on the primary endpoint. Audit events never select routing.
Primary Responses requests retain reasoning history and structured-output
constraints through the RL protocol adapter; instructions are never augmented.
"""
from __future__ import annotations

import ast
import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
import ssl
import threading
import time
import uuid
from email.utils import parsedate_to_datetime
from functools import lru_cache
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_SCRIPT = "/cpfs_intern/users/user.lyz/scripts/qwen.py"
_scope = ContextVar("grl_qwen_fallback_scope", default=None)
_patch_lock = threading.RLock()
_patched_httpx = False
_patched_dashscope = False


class FallbackAPIError(RuntimeError):
    """Sanitized transport error; upstream text and credentials never escape."""
    def __init__(self, code, status_code=None):
        self.code = code
        self.status_code = status_code
        super().__init__(f"Qwen fallback {code}" + (f" (HTTP {status_code})" if status_code else ""))


def load_settings(path=DEFAULT_SCRIPT):
    """Extract literal OpenAI constructor/example kwargs without executing code."""
    try:
        tree = ast.parse(Path(path).read_text())
        constructors = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and getattr(node.func, "id", getattr(node.func, "attr", None)) == "OpenAI"]
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and getattr(node.func, "attr", None) == "create"]
        if len(constructors) != 1 or len(calls) != 1:
            raise ValueError("ambiguous example")
        fields = {k.arg: ast.literal_eval(k.value) for k in constructors[0].keywords
                  if k.arg in {"api_key", "base_url"}}
        example = {k.arg: ast.literal_eval(k.value) for k in calls[0].keywords
                   if k.arg in {"model", "stream", "extra_body"}}
        if not all(isinstance(fields.get(k), str) and fields[k] for k in ("api_key", "base_url")):
            raise ValueError("missing credential fields")
        url = urlsplit(fields["base_url"])
        if url.scheme != "https" or not url.netloc or url.username or url.password or url.query or url.fragment:
            raise ValueError("invalid endpoint")
        if example.get("model") != "qwen3.8-max" or example.get("stream") is not True:
            raise ValueError("unexpected model or stream flag")
        if example.get("extra_body", {}).get("enable_thinking") is not False:
            raise ValueError("thinking must be disabled")
        return {**fields, **example}
    except Exception:
        raise ValueError("Invalid fallback credential example; expected literal OpenAI settings and streamed qwen3.8-max") from None


def is_rate_limit(value):
    """Recognize HTTP statuses, SDK response codes and nested SDK exceptions."""
    def field(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    if str(field(value, "status_code")) == "429" or str(field(value, "status")) == "429":
        return True
    for name in ("code", "type", "message"):
        part = field(value, name)
        if isinstance(part, str) and re.search(r"rate[ _.-]?limit|too[ _.-]?many[ _.-]?requests|throttl", part, re.I):
            return True
    for name in ("response", "error", "body"):
        part = field(value, name)
        if part is not None and part is not value and not isinstance(part, (str, bytes)) and is_rate_limit(part):
            return True
    return False


def _status_code(value):
    for name in ('status_code', 'status'):
        part = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
        try:
            return int(part)
        except (TypeError, ValueError):
            pass
    response = getattr(value, 'response', None)
    return _status_code(response) if response is not None and response is not value else None


def _primary_failure(value):
    if is_rate_limit(value) or (_status_code(value) or 0) >= 400:
        return True
    if isinstance(value, (URLError, OSError, TimeoutError)):
        return True
    try:
        import httpx
        return isinstance(value, httpx.TransportError)
    except ImportError:
        return False


def _error_fields(error):
    # Keep diagnostics useful without recording credentials or upstream bodies.
    return {'error_type': type(error).__name__, 'status_code': _status_code(error),
            'error_code': error.code if isinstance(error, FallbackAPIError) else None}


@lru_cache(maxsize=1)
def _fallback_ssl_context():
    import certifi
    context = ssl.create_default_context()
    # Use the OpenAI/httpx trust bundle as well as local system trust roots.
    context.load_verify_locations(cafile=certifi.where())
    return context


class Scope:
    def __init__(self, config, logical_branch, state_path):
        self.options = dict(config.get("qwen_fallback", config))
        self.enabled = self.options.get("enabled", False) is True
        if self.options.get('mode', 'one_request') != 'one_request':
            raise ValueError('Qwen fallback must return to primary on every new request')
        if not isinstance(logical_branch, str) or not logical_branch:
            raise ValueError("Fallback scope requires a logical branch identity")
        self.logical_branch = logical_branch
        self.state_path = Path(state_path)
        self._lock = threading.RLock()
        self._settings = None
        self._settings_stamp = None
        self.primary_attempts = int(self.options.get('primary_attempts', 3))
        self.backoff_base = float(self.options.get('primary_backoff_seconds', 20))
        self.backoff_cap = float(self.options.get('primary_backoff_max_seconds', 120))
        if (not 1 <= self.primary_attempts <= 3 or not math.isfinite(self.backoff_base)
                or not math.isfinite(self.backoff_cap) or not 0 <= self.backoff_base <= self.backoff_cap):
            raise ValueError('Invalid bounded primary retry configuration')
        # Old trajectory-switch files are retained but never consulted for routing.
        self.audit_path = self.state_path.with_suffix('.events.jsonl')
        self.request_audit_path = self.state_path.with_suffix('.requests.jsonl')

    def record_request(self, event, request_id, transport, route, *, status_code=None, error_type=None,
                       error_code=None, primary_attempt=None, backoff_seconds=None):
        """Count transport attempts separately from completions; never log credentials/body."""
        from .io import append
        append(self.request_audit_path, {
            'schema_version': 2, 'logical_branch': self.logical_branch,
            'request_id': request_id, 'event': event, 'transport': transport,
            'route': route, 'status_code': int(status_code) if status_code is not None else None,
            'error_type': error_type, 'error_code': error_code,
            'primary_attempt': primary_attempt, 'primary_max_attempts': self.primary_attempts,
            'backoff_seconds': backoff_seconds, 'at': time.time()})

    def record_fallback(self):
        if not self.enabled:
            return
        from .io import append
        append(self.audit_path, {'schema_version': 2, 'logical_branch': self.logical_branch,
                                'trigger': 'primary_attempts_exhausted', 'policy': 'one_request',
                                'primary_max_attempts': self.primary_attempts,
                                'next_request': 'primary', 'at': time.time()})

    def settings(self):
        with self._lock:
            path = Path(self.options.get('credential_script', DEFAULT_SCRIPT))
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if self._settings is None or self._settings_stamp != stamp:
                self._settings = load_settings(path)
                self._settings_stamp = stamp
            return self._settings

    def retry_delay(self, attempt, value=None):
        delay = self.backoff_base * (2 ** (attempt - 1))
        headers = value.get('headers', {}) if isinstance(value, dict) else getattr(value, 'headers', None)
        if headers is None:
            headers = getattr(getattr(value, 'response', None), 'headers', {})
        hint = (headers or {}).get('retry-after', (headers or {}).get('Retry-After'))
        if hint is not None:
            try:
                seconds = float(hint)
            except (TypeError, ValueError):
                try:
                    seconds = parsedate_to_datetime(str(hint)).timestamp() - time.time()
                except (TypeError, ValueError, OverflowError):
                    seconds = 0
            if math.isfinite(seconds):
                delay = max(delay, seconds)
        return min(self.backoff_cap, max(0.0, delay))

    def complete(self, kwargs):
        return streamed_completion(self.settings(), kwargs, timeout=self.options.get("timeout", 300))


def _text_messages(messages):
    result = []
    for source in messages:
        message = dict(source)
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                # DashScope text-only lists and standard OpenAI text lists.
                if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                    raise ValueError("Fallback text transport received unsupported media")
                parts.append(part["text"])
            message["content"] = "\n".join(parts)
        result.append(message)
    return result


def streamed_completion(settings, kwargs, *, timeout=300, include_model=False):
    """One HTTP attempt, streamed upstream, assembled before any tool delivery."""
    body = {"model": settings["model"], "messages": _text_messages(kwargs["messages"]),
            "stream": True, "enable_thinking": False}
    for key in ("tools", "tool_choice", "temperature", "top_p", "max_tokens", "response_format",
                "parallel_tool_calls", "seed", "stop", "preserve_thinking"):
        if key in kwargs:
            body[key] = kwargs[key]
    # Match model-catalog.local.json: qwen3.8-max declares supports_parallel_tool_calls=false.
    if settings.get("model") == "qwen3.8-max" and (body.get("tools") or "parallel_tool_calls" in body):
        body["parallel_tool_calls"] = False
    # Qwen must actually read supplied historical reasoning, including when
    # this particular request disables generation of new reasoning.
    if any(message.get("reasoning_content") for message in body["messages"]):
        body["preserve_thinking"] = True
    # top_k is a vendor extension; the user's compatible endpoint supports
    # OpenAI sampling fields. Keep it when primary supplied a nonzero cutoff.
    if kwargs.get("top_k"):
        body["top_k"] = kwargs["top_k"]
    request = Request(settings["base_url"].rstrip("/") + "/chat/completions",
                      data=json.dumps(body, ensure_ascii=False, allow_nan=False).encode(),
                      headers={"Authorization": "Bearer " + settings["api_key"],
                               "Content-Type": "application/json", "Accept": "text/event-stream"},
                      method="POST")
    content, reasoning, calls, finish, usage = [], [], {}, None, {}
    reported_model = None
    try:
        with urlopen(request, timeout=timeout, context=_fallback_ssl_context()) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if include_model and chunk.get("model"):
                    reported_model = chunk["model"]
                if chunk.get("error"):
                    raise FallbackAPIError("stream_error", 429 if is_rate_limit(chunk) else None)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices", [])
                if not choices:
                    continue
                if len(choices) != 1 or choices[0].get("index", 0) != 0:
                    raise FallbackAPIError("unexpected_choice_count")
                choice = choices[0]
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content") is not None:
                    if not isinstance(delta["reasoning_content"], str):
                        raise FallbackAPIError("nontext_reasoning")
                    reasoning.append(delta["reasoning_content"])
                if delta.get("content") is not None:
                    if not isinstance(delta["content"], str):
                        raise FallbackAPIError("nontext_completion")
                    content.append(delta["content"])
                for part in delta.get("tool_calls") or []:
                    index = part.get("index")
                    if type(index) is not int or index < 0:
                        raise FallbackAPIError("invalid_tool_index")
                    target = calls.setdefault(index, {"id": "", "type": "function",
                                                      "function": {"name": "", "arguments": ""}})
                    if part.get("id"):
                        target["id"] += part["id"]
                    if part.get("type") and part["type"] != "function":
                        raise FallbackAPIError("unsupported_tool_type")
                    for field in ("name", "arguments"):
                        value = (part.get("function") or {}).get(field)
                        if value is not None:
                            target["function"][field] += value
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
    except FallbackAPIError:
        raise
    except HTTPError as error:
        raise FallbackAPIError("http_error", error.code) from None
    except URLError as error:
        code = 'certificate_verify_failed' if isinstance(error.reason, ssl.SSLCertVerificationError) else 'transport_error'
        raise FallbackAPIError(code) from None
    except (TimeoutError, OSError):
        raise FallbackAPIError("transport_error") from None
    except Exception:
        raise FallbackAPIError("invalid_stream") from None
    if finish not in {"stop", "tool_calls", "length"}:
        raise FallbackAPIError("incomplete_stream")
    message = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        if sorted(calls) != list(range(len(calls))) or any(not c["id"] or not c["function"]["name"] for c in calls.values()):
            raise FallbackAPIError("incomplete_tool_calls")
        message["tool_calls"] = [calls[k] for k in sorted(calls)]
    if not content and not calls:
        raise FallbackAPIError("empty_completion")
    return {**({"model": reported_model} if include_model else {}),
            "status_code": 200, "code": "", "output": {"choices": [{"finish_reason": finish, "message": message}]},
            "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0),
                      "total_tokens": usage.get("total_tokens", 0),
                      "output_tokens_details": {"reasoning_tokens":
                          (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)}}}


class AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


def _attributes(value):
    if isinstance(value, dict):
        return AttrDict({k: _attributes(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_attributes(v) for v in value]
    return value


def route_dashscope(original, *args, **kwargs):
    scope = _scope.get()
    if scope is None or not scope.enabled or kwargs.get("model") != "qwen3.8-max":
        return original(*args, **kwargs)
    request_id = uuid.uuid4().hex
    def audit(event, route='primary', **fields):
        scope.record_request(event, request_id, 'dashscope', route, **fields)
    for attempt in range(1, scope.primary_attempts + 1):
        audit('started', primary_attempt=attempt)
        try:
            response = original(*args, **kwargs)
        except Exception as error:
            audit('rate_limited' if is_rate_limit(error) else 'failed',
                  primary_attempt=attempt, **_error_fields(error))
            if not _primary_failure(error):
                raise
            delay = scope.retry_delay(attempt, error)
        except BaseException as error:
            audit('cancelled', primary_attempt=attempt, error_type=type(error).__name__)
            raise
        else:
            failed = _primary_failure(response)
            audit('rate_limited' if is_rate_limit(response) else 'failed' if failed else 'completed',
                  status_code=_status_code(response), primary_attempt=attempt)
            if not failed:
                return response
            delay = scope.retry_delay(attempt, response)
        if attempt < scope.primary_attempts:
            audit('backoff', primary_attempt=attempt, backoff_seconds=delay)
            time.sleep(delay)
    scope.record_fallback()
    # Exactly one fallback attempt for this failed primary invocation. Even if
    # it fails, the next invocation (including an outer retry) starts primary.
    audit('started', 'fallback')
    try:
        result = _attributes(scope.complete(kwargs))
    except BaseException as error:
        audit('failed', 'fallback', **_error_fields(error))
        raise
    audit('completed', 'fallback', status_code=result.get('status_code'))
    return result


def _responses_bridge():
    try:
        return importlib.import_module("qwen_responses_bridge")
    except ModuleNotFoundError:
        path = (Path(__file__).resolve().parents[2] / "gander_training_30k" /
                "trajectory_collection_e2e_resume_20261102/vendor/gander_e2e/vendor/service/qwen_responses_bridge.py")
        spec = importlib.util.spec_from_file_location("grl_frozen_responses_bridge", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def responses_fallback(scope, body):
    bridge = _responses_bridge()
    from . import qwen_context_bridge as context_bridge
    kwargs, specs = context_bridge.convert_request(body, bridge)
    for field in ("top_p", "parallel_tool_calls", "seed"):
        if field in body:
            kwargs[field] = body[field]
    raw = scope.complete(kwargs)
    response = context_bridge.convert_response(raw, specs, bridge, request_body=body)
    if not body.get("stream", False):
        return "application/json", json.dumps(response, ensure_ascii=False).encode()
    data = "".join("event: " + event["type"] + "\ndata: " + json.dumps(event, ensure_ascii=False) + "\n\n"
                   for event in context_bridge.response_events(response, bridge))
    return "text/event-stream", data.encode()


def _primary_responses(url, kwargs):
    parts = urlsplit(str(url))
    if parts.scheme != "https" or not (parts.hostname or "").endswith(".aliyuncs.com") or not parts.path.endswith("/responses"):
        return None
    try:
        body = kwargs.get("json")
        if body is None:
            body = json.loads(kwargs.get("content", b""))
        return body if isinstance(body, dict) and body.get("model") == "qwen3.8-max" else None
    except (ValueError, TypeError):
        return None


def wrap_httpx_stream(original):
    @asynccontextmanager
    async def stream(client, method, url, **kwargs):
        scope = _scope.get()
        body = _primary_responses(url, kwargs) if scope and scope.enabled and method.upper() == "POST" else None
        if body is None:
            async with original(client, method, url, **kwargs) as response:
                yield response
            return
        request_id = uuid.uuid4().hex
        def audit(event, route='primary', **fields):
            scope.record_request(event, request_id, 'responses', route, **fields)
        for attempt in range(1, scope.primary_attempts + 1):
            audit('started', primary_attempt=attempt)
            handed_to_caller = False
            primary_outcome_recorded = False
            try:
                async with original(client, method, url, **kwargs) as response:
                    rate_limit = response.status_code == 429
                    if response.status_code >= 400 and not rate_limit:
                        try:
                            rate_limit = is_rate_limit(json.loads(await response.aread()))
                        except (ValueError, TypeError):
                            pass
                    if not rate_limit and response.status_code < 400:
                        handed_to_caller = True
                        yield response
                        audit('completed', status_code=response.status_code, primary_attempt=attempt)
                        primary_outcome_recorded = True
                        return
                    audit('rate_limited' if rate_limit else 'failed',
                          status_code=response.status_code, primary_attempt=attempt)
                    primary_outcome_recorded = True
                    delay = scope.retry_delay(attempt, response)
            except Exception as error:
                if not primary_outcome_recorded:
                    audit('rate_limited' if not handed_to_caller and is_rate_limit(error) else 'failed',
                          primary_attempt=attempt, **_error_fields(error))
                # Once headers/output reached the caller, a replay could repeat
                # an emitted tool. The original outer stream handler owns it.
                if handed_to_caller or not _primary_failure(error):
                    raise
                delay = scope.retry_delay(attempt, error)
            except BaseException as error:
                if not primary_outcome_recorded:
                    audit('cancelled', primary_attempt=attempt, error_type=type(error).__name__)
                raise
            if attempt < scope.primary_attempts:
                audit('backoff', primary_attempt=attempt, backoff_seconds=delay)
                await asyncio.sleep(delay)
        scope.record_fallback()
        # Fully assemble a successful result before handing headers to the
        # existing relay. No partial primary output can be silently replayed.
        import httpx
        audit('started', 'fallback')
        try:
            media_type, payload = await asyncio.to_thread(responses_fallback, scope, body)
        except BaseException as error:
            audit('failed', 'fallback', **_error_fields(error))
            raise
        audit('completed', 'fallback', status_code=200)
        response = httpx.Response(200, content=payload, headers={"content-type": media_type},
                                  request=httpx.Request(method, str(url)))
        try:
            yield response
        finally:
            await response.aclose()
    return stream


def install_transport_hooks():
    global _patched_httpx, _patched_dashscope
    with _patch_lock:
        if not _patched_httpx:
            try:
                import httpx
            except ImportError:
                pass
            else:
                httpx.AsyncClient.stream = wrap_httpx_stream(httpx.AsyncClient.stream)
                _patched_httpx = True
        if not _patched_dashscope:
            try:
                import dashscope
            except ImportError:
                pass
            else:
                original = dashscope.MultiModalConversation.call
                dashscope.MultiModalConversation.call = staticmethod(lambda *a, **k: route_dashscope(original, *a, **k))
                _patched_dashscope = True


@contextmanager
def install_scope(config, logical_branch, state_path):
    """Bind audit/credential context only; each call independently tries primary."""
    scope = Scope(config, logical_branch, state_path)
    if scope.enabled:
        install_transport_hooks()
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)
